#pragma once
// Generic Single-Launch Persistent Block-per-Chain CUDA NUTS Megakernel.
//
// Execution model:
//   - Each CUDA thread block owns one active MCMC chain (`FlatNutsMachine` in `__shared__` memory).
//   - All `BLOCK_THREADS` threads in the block cooperate to evaluate `prepare_step(...)` and
//     sum `(ll_i, grad_u_i)` over the `n_data` observations via warp + shared-memory reductions.
//   - Thread 0 adds `log_prior`, pulls the gradient back into whitened `z`-space, and advances
//     the NUTS finite-state machine by one leapfrog step — zero host synchronization!
//   - When `d_next_chain != nullptr`, finished blocks atomically claim remaining chains from a
//     global work queue (`atomicAdd`), eliminating straggler tails across variable tree depths.

#include "macros.cuh"
#include "nuts_fsm.cuh"
#include "reductions.cuh"
#include "whitening.cuh"

#ifdef __CUDACC__
#include <cuda_runtime.h>

namespace meganuts {

template <typename Model>
struct MegakernelShared {
    static_assert(Model::DIM >= 1, "Model::DIM must be >= 1.");
    static_assert(
        Model::BLOCK_THREADS >= 32 && (Model::BLOCK_THREADS % 32) == 0,
        "Model::BLOCK_THREADS must be a multiple of 32."
    );

    static constexpr int DIM = Model::DIM;
    static constexpr int NUM_WARPS = Model::BLOCK_THREADS / 32;

    FlatNutsMachine<DIM, Model::MAX_TREE_DEPTH> fsm;
    double u_cur[DIM];
    double warp_reductions[NUM_WARPS][DIM + 1];
    double out_lp;
    double out_gz[DIM];
    double u_map[DIM];
    double L_chol[DIM * DIM];
    int active_chain_id;
    typename Model::Shared model_sh;
};

// Evaluate `(logp, grad_z)` cooperatively across all threads in one CUDA block.
// Marked `__forceinline__` so worker threads `1 .. BLOCK_THREADS-1` never execute a CUDA ABI
// `CAL` instruction (eliminating callee-saved `STL`/`LDL` local stack spills across the warp),
// while thread 0's NUTS tree-building FSM is isolated in `__noinline__ thread0_fsm_advance`.
template <typename Model>
static __device__ __forceinline__ void block_eval_model(
    int tid,
    int warp_id,
    int lane_id,
    const Model& model,
    const double* __restrict__ z_in,
    typename Model::Scratch* block_scratch,
    MegakernelShared<Model>& sh
) {
    constexpr int DIM = Model::DIM;
    constexpr int BLOCK_THREADS = Model::BLOCK_THREADS;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    // Step 1: Thread 0 maps whitened `z_in` -> unconstrained `u_cur`
    if (tid == 0) {
        whiten_z_to_u<DIM>(z_in, sh.u_map, sh.L_chol, sh.u_cur);
    }
    __syncthreads();

    // Step 2: Optional per-leapfrog setup (e.g., active-tile bitmap + sparse table pre-contraction)
    model.prepare_step(tid, BLOCK_THREADS, sh.u_cur, sh.model_sh, block_scratch);
    __syncthreads();

    // Step 3: Data-parallel log-likelihood + gradient accumulation across observations
    double ll_thread = 0.0;
    double grad_u_thread[DIM];
    #pragma unroll
    for (int j = 0; j < DIM; ++j) {
        grad_u_thread[j] = 0.0;
    }

    for (int i = tid; i < model.n_data; i += BLOCK_THREADS) {
        model.eval_datum(i, sh.u_cur, sh.model_sh, block_scratch, ll_thread, grad_u_thread);
    }

    // Step 4: Two-stage exact FP64 reduction (intra-warp shuffle -> cross-warp shared memory)
    block_reduce_ll_grad<DIM, NUM_WARPS>(warp_id, lane_id, ll_thread, grad_u_thread, sh.warp_reductions);
    __syncthreads();

    // Step 5: Thread 0 adds prior in `u`-space and pulls total gradient back to whitened `z`-space
    if (tid == 0) {
        double ll_total = 0.0;
        double grad_u_total[DIM];
        #pragma unroll
        for (int j = 0; j < DIM; ++j) {
            grad_u_total[j] = 0.0;
        }
        for (int w = 0; w < NUM_WARPS; ++w) {
            ll_total += sh.warp_reductions[w][0];
            #pragma unroll
            for (int j = 0; j < DIM; ++j) {
                grad_u_total[j] += sh.warp_reductions[w][j + 1];
            }
        }

        double lp_prior = 0.0;
        double grad_u_prior[DIM];
        #pragma unroll
        for (int j = 0; j < DIM; ++j) {
            grad_u_prior[j] = 0.0;
        }
        model.log_prior(sh.u_cur, lp_prior, grad_u_prior);

        #pragma unroll
        for (int j = 0; j < DIM; ++j) {
            grad_u_total[j] += grad_u_prior[j];
        }
        whiten_grad_u_to_z<DIM>(grad_u_total, sh.L_chol, sh.out_gz);
        sh.out_lp = ll_total + lp_prior;
    }
    __syncthreads();
}

template <typename Model>
static __device__ __noinline__ void thread0_fsm_advance(
    const Model& model,
    MegakernelShared<Model>& sh,
    double* __restrict__ out_samples
) {
    constexpr int DIM = Model::DIM;
    sh.fsm.on_eval_done(
        sh.out_lp, sh.out_gz, sh.u_map, sh.L_chol,
        out_samples, sh.active_chain_id,
        [&](const double u[DIM], double dst[DIM]) { model.write_sample(u, dst); }
    );
}

// Pointwise batch evaluation kernel for Gate 1 bitwise/numerical parity checks (`1 block = 1 point`).
template <typename Model>
__global__ __launch_bounds__(Model::BLOCK_THREADS, 1)
void eval_batch_kernel(
    Model model,
    int n_pts,
    const double* __restrict__ z_batch,
    const double* __restrict__ u_map_g,
    const double* __restrict__ L_chol_g,
    typename Model::Scratch* scratch_pool,
    double* __restrict__ out_lp,
    double* __restrict__ out_gz
) {
    constexpr int DIM = Model::DIM;
    __shared__ MegakernelShared<Model> sh;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int pt_id = blockIdx.x;
    if (pt_id >= n_pts) return;

    for (int j = tid; j < DIM; j += Model::BLOCK_THREADS) sh.u_map[j] = u_map_g[j];
    for (int j = tid; j < DIM * DIM; j += Model::BLOCK_THREADS) sh.L_chol[j] = L_chol_g[j];
    __syncthreads();

    typename Model::Scratch* block_sc = scratch_pool ? (scratch_pool + pt_id) : nullptr;
    block_eval_model<Model>(tid, warp_id, lane_id, model, z_batch + pt_id * DIM, block_sc, sh);

    if (tid == 0) {
        out_lp[pt_id] = sh.out_lp;
        for (int j = 0; j < DIM; ++j) {
            out_gz[pt_id * DIM + j] = sh.out_gz[j];
        }
    }
}

// Persistent single-launch NUTS megakernel (`1 block = 1 chain`, or persistent work-stealing pool).
template <typename Model>
__global__ __launch_bounds__(Model::BLOCK_THREADS, 1)
void nuts_megakernel(
    Model model,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    uint64_t seed,
    const double* __restrict__ u_map_g,
    const double* __restrict__ L_chol_g,
    typename Model::Scratch* scratch_pool,
    int32_t* __restrict__ d_next_chain,
    double* __restrict__ out_samples,
    int32_t* __restrict__ out_n_div,
    int32_t* __restrict__ out_n_leapfrogs,
    uint64_t* __restrict__ out_block_cycles,
    double init_scale = 0.25,
    double da_mu_mult = 10.0
) {
    constexpr int DIM = Model::DIM;
    __shared__ MegakernelShared<Model> sh;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const uint64_t cycle_start = (tid == 0) ? clock64() : 0ULL;

    for (int j = tid; j < DIM; j += Model::BLOCK_THREADS) sh.u_map[j] = u_map_g[j];
    for (int j = tid; j < DIM * DIM; j += Model::BLOCK_THREADS) sh.L_chol[j] = L_chol_g[j];
    __syncthreads();

    typename Model::Scratch* block_sc = scratch_pool ? (scratch_pool + blockIdx.x) : nullptr;

    while (true) {
        if (tid == 0) {
            sh.active_chain_id = d_next_chain ? atomicAdd(d_next_chain, 1) : static_cast<int>(blockIdx.x);
            if (sh.active_chain_id < n_chains) {
                sh.fsm.init(seed, sh.active_chain_id, eps0, n_warmup, n_samples, target_accept, init_scale);
                sh.fsm.chain.dual_avg.mu = log(da_mu_mult * eps0);
            }
        }
        __syncthreads();
        if (sh.active_chain_id >= n_chains) break;

        while (!sh.fsm.finished) {
            block_eval_model<Model>(tid, warp_id, lane_id, model, sh.fsm.z_eval, block_sc, sh);
            if (tid == 0) {
                thread0_fsm_advance<Model>(model, sh, out_samples);
            }
            __syncthreads();
        }

        if (tid == 0) {
            out_n_div[sh.active_chain_id] = sh.fsm.chain.n_divergences;
            out_n_leapfrogs[sh.active_chain_id] = sh.fsm.chain.total_leapfrogs;
        }
        if (!d_next_chain) break;
        __syncthreads();
    }

    if (tid == 0 && out_block_cycles) {
        out_block_cycles[blockIdx.x] = clock64() - cycle_start;
    }
}

// Configure unified L1/Shared-Memory carveout percentage (`0..100`, or `-1` for driver default)
// for `nuts_megakernel<Model>`. On Ampere A100 (192 KB unified L1/SMEM), default `CachePreferNone`
// reserves only 32 KB SMEM (`Block Limit Shared Mem = 1` whenever static SMEM > 16 KB); passing
// `carveout_pct = 35` (64 KB SMEM / 128 KB L1) or `55` (100 KB SMEM / 92 KB L1) unlocks 2-4 blocks/SM.
template <typename Model>
inline cudaError_t configure_megakernel_smem_carveout(int carveout_pct) {
    const int attr = (carveout_pct >= 0) ? carveout_pct : cudaSharedmemCarveoutDefault;
    return cudaFuncSetAttribute(
        nuts_megakernel<Model>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        attr
    );
}

}  // namespace meganuts
#endif  // __CUDACC__
