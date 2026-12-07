#pragma once
// Bit-Exact Multi-Threaded C++17 CPU Mirror (`eval_batch_cpu`, `run_nuts_cpu`).
//
// Compiles any `meganuts` Model unchanged with `g++` or `clang++` on macOS/Linux — enabling
// $0 local Gate 1 gradient/likelihood verification, rapid debugging, and multi-core CPU sampling
// before touching a GPU.

#include "macros.cuh"
#include "nuts_fsm.cuh"
#include "whitening.cuh"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

namespace meganuts {

// Evaluate `(logp, grad_z)` at a single whitened coordinate `z` on CPU.
template <typename Model>
inline void eval_point_cpu(
    const Model& model,
    const double z[Model::DIM],
    const double u_map[Model::DIM],
    const double L_chol[Model::DIM * Model::DIM],
    double& out_lp,
    double out_gz[Model::DIM],
    typename Model::Shared& sh,
    typename Model::Scratch* sc
) {
    constexpr int DIM = Model::DIM;
    double u[DIM];
    whiten_z_to_u<DIM>(z, u_map, L_chol, u);

    model.prepare_step(0, 1, u, sh, sc);

    double ll_total = 0.0;
    double grad_u[DIM];
    for (int j = 0; j < DIM; ++j) {
        grad_u[j] = 0.0;
    }

    for (int i = 0; i < model.n_data; ++i) {
        model.eval_datum(i, u, sh, sc, ll_total, grad_u);
    }

    double lp_prior = 0.0;
    double grad_u_prior[DIM];
    for (int j = 0; j < DIM; ++j) {
        grad_u_prior[j] = 0.0;
    }
    model.log_prior(u, lp_prior, grad_u_prior);
    for (int j = 0; j < DIM; ++j) {
        grad_u[j] += grad_u_prior[j];
    }

    whiten_grad_u_to_z<DIM>(grad_u, L_chol, out_gz);
    out_lp = ll_total + lp_prior;
}

// Evaluate a batch of `n_pts` whitened points `z_batch [n_pts, DIM]` on CPU (for Gate 1 checks).
template <typename Model>
inline void eval_batch_cpu(
    const Model& model,
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    double* out_lp,
    double* out_gz
) {
    constexpr int DIM = Model::DIM;
    auto sh = std::make_unique<typename Model::Shared>();
    auto sc = std::make_unique<typename Model::Scratch>();
    for (int pt = 0; pt < n_pts; ++pt) {
        eval_point_cpu<Model>(
            model, z_batch + pt * DIM, u_map, L_chol,
            out_lp[pt], out_gz + pt * DIM, *sh, sc.get()
        );
    }
}

// Run `n_chains` independent NUTS chains across a work-stealing `std::thread` CPU pool.
// Uses the exact same `FlatNutsMachine` and `PhiloxRNG` streams as `nuts_megakernel` on CUDA.
template <typename Model>
inline void run_nuts_cpu(
    const Model& model,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    uint64_t seed,
    const double* u_map,
    const double* L_chol,
    double* out_samples,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs,
    int n_threads = 0,
    double init_scale = 0.25,
    double da_mu_mult = 10.0
) {
    constexpr int DIM = Model::DIM;
    const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    const int pool_size = (n_threads > 0)
        ? n_threads
        : std::max(1, std::min(n_chains, (hw_threads > 0) ? hw_threads : 4));

    std::atomic<int> next_chain{0};

    auto worker_fn = [&]() {
        auto sh = std::make_unique<typename Model::Shared>();
        auto sc = std::make_unique<typename Model::Scratch>();
        auto fsm = std::make_unique<FlatNutsMachine<DIM, Model::MAX_TREE_DEPTH>>();

        while (true) {
            const int chain_id = next_chain.fetch_add(1);
            if (chain_id >= n_chains) break;

            fsm->init(seed, chain_id, eps0, n_warmup, n_samples, target_accept, init_scale);
            fsm->chain.dual_avg.mu = log(da_mu_mult * eps0);
            while (!fsm->finished) {
                double lp = 0.0;
                double gz[DIM];
                eval_point_cpu<Model>(model, fsm->z_eval, u_map, L_chol, lp, gz, *sh, sc.get());
                fsm->on_eval_done(
                    lp, gz, u_map, L_chol, out_samples, chain_id,
                    [&](const double u[DIM], double dst[DIM]) { model.write_sample(u, dst); }
                );
            }
            out_n_div[chain_id] = fsm->chain.n_divergences;
            out_n_leapfrogs[chain_id] = fsm->chain.total_leapfrogs;
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(pool_size);
    for (int t = 0; t < pool_size; ++t) {
        pool.emplace_back(worker_fn);
    }
    for (auto& th : pool) {
        th.join();
    }
}

}  // namespace meganuts
