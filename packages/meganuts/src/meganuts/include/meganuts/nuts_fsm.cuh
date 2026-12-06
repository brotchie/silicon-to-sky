#pragma once
// Iterative, Zero-Recursion NUTS Finite-State Machine (`FlatNutsMachine`).
//
// Standard NUTS implementations build binary trajectory trees recursively on the call stack.
// On a GPU, recursion allocates per-thread local-memory stacks and prevents cooperative
// block-wide likelihood evaluation.
//
// `FlatNutsMachine` turns NUTS into a flat coroutine driven one leapfrog evaluation at a time:
//
//   1. `fsm.init(...)` sets the initial evaluation coordinate `fsm.z_eval`.
//   2. Loop until `fsm.finished`:
//        a. All threads in the CUDA block (or CPU worker) evaluate `(logp, grad_z)` at `fsm.z_eval`.
//        b. Thread 0 calls `fsm.on_eval_done(logp, grad_z, ...)` which:
//             - completes the velocity Verlet half-step,
//             - updates multinomial subtree proposal weights,
//             - runs an iterative dyadic-stack generalized U-turn check (zero recursion!),
//             - either advances `fsm.z_eval` to the next leaf OR merges the completed subtree
//               into the main trajectory and starts the next tree doubling / next MCMC draw.
//
// Algorithmic fidelity:
//   - Generalized U-turn criterion for Riemannian/Euclidean HMC (Betancourt 2017, Appendix A.4.2)
//   - Intra-subtree multinomial sampling + biased progressive main-tree merging (Betancourt A.3.2)
//   - Nesterov primal-dual step-size adaptation (`DualAvgState`, Hoffman & Gelman 2014)

#include "macros.cuh"
#include "rng.cuh"
#include "whitening.cuh"

namespace meganuts {

// Generalized Euclidean U-turn check on a trajectory segment [left .. right] with cumulative
// momentum sum `rho = sum_{k=left}^{right} p_k` (adjusted to midpoint trapezoidal rule).
template <int DIM>
MEGANUTS_HD bool is_uturn_identity(
    const double p_left[DIM],
    const double p_right[DIM],
    const double rho[DIM]
) {
    double dot_left = 0.0;
    double dot_right = 0.0;
    for (int j = 0; j < DIM; ++j) {
        double rho_mid = rho[j] - 0.5 * (p_left[j] + p_right[j]);
        dot_left  += p_left[j]  * rho_mid;
        dot_right += p_right[j] * rho_mid;
    }
    return (dot_left <= 0.0) || (dot_right <= 0.0);
}

// Hoffman & Gelman (2014) Algorithm 5 dual-averaging step-size controller.
// Uses standard Stan/NumPyro constants: gamma = 0.05, t0 = 10.0, kappa = 0.75.
struct DualAvgState {
    double mu;
    double log_eps;
    double log_eps_bar;
    double h_bar;
    int step_count;
    double target_accept;

    MEGANUTS_HD void init(double eps0, double target = 0.85) {
        mu = log(10.0 * eps0);
        log_eps = log(eps0);
        log_eps_bar = log(eps0);
        h_bar = 0.0;
        step_count = 0;
        target_accept = target;
    }

    MEGANUTS_HD double update(double mean_tree_accept) {
        step_count += 1;
        double m = static_cast<double>(step_count);
        double eta = 1.0 / (m + 10.0);
        h_bar = (1.0 - eta) * h_bar + eta * (target_accept - mean_tree_accept);

        log_eps = mu - (sqrt(m) / 0.05) * h_bar;
        if (log_eps < -7.0) log_eps = -7.0;
        if (log_eps >  2.0) log_eps =  2.0;

        double smooth_weight = pow(m, -0.75);
        log_eps_bar = smooth_weight * log_eps + (1.0 - smooth_weight) * log_eps_bar;
        return exp(log_eps);
    }

    MEGANUTS_HD double final_eps() const {
        return exp(log_eps_bar);
    }
};

template <int DIM>
struct NutsChainState {
    double z[DIM];
    double logp;
    double grad_z[DIM];
    double eps;
    DualAvgState dual_avg;
    PhiloxRNG rng;
    int n_divergences;
    int total_leapfrogs;
};

template <int DIM, int MAX_TREE_DEPTH = 8>
struct FlatNutsMachine {
    static constexpr int STACK_FRAMES = MAX_TREE_DEPTH + 1;
    static constexpr double MAX_ENERGY_ERROR = 1000.0;

    NutsChainState<DIM> chain;
    int n_warmup;
    int n_samples;
    int draw_idx;
    bool initialized;
    bool finished;

    // Main trajectory endpoints (left = minus, right = plus) and current accepted proposal
    double H0;
    double z_minus[DIM], p_minus[DIM], g_minus[DIM];
    double z_plus[DIM],  p_plus[DIM],  g_plus[DIM];
    double z_prop[DIM],  g_prop[DIM],  rho_tot[DIM];
    double lp_prop;
    double log_w_tot;
    double sum_alpha;
    int n_alpha;
    bool diverging;

    // Active subtree state (`2^depth` leaves integrated sequentially in direction `dir` in {-1, +1})
    int depth;
    int dir;
    int leaf_idx;
    int n_leaves;
    double signed_step;
    double z_cur[DIM], p_cur[DIM], g_cur[DIM];
    double z_sub[DIM], g_sub[DIM], rho_sub[DIM];
    double lp_sub;
    double log_w_sub;

    // Dyadic subtree U-turn stack: frame `level` stores the start momentum & momentum sum of the
    // most recently completed `2^level`-leaf left half waiting for its matching right half.
    double stack_p_start[STACK_FRAMES][DIM];
    double stack_rho_sum[STACK_FRAMES][DIM];

    // Next whitened coordinate to be evaluated by all threads in the block
    double z_eval[DIM];

    // Kick momentum by half-step, drift position by full step, and publish `z_eval` for evaluation.
    // The second momentum half-step completes inside `on_eval_done` once `grad_z(z_eval)` arrives.
    MEGANUTS_HD void advance_first_half_leapfrog() {
        for (int j = 0; j < DIM; ++j) {
            p_cur[j] += 0.5 * signed_step * g_cur[j];
            z_cur[j] += signed_step * p_cur[j];
            z_eval[j] = z_cur[j];
        }
    }

    MEGANUTS_HD void start_new_subtree() {
        dir = (chain.rng.uniform01() < 0.5) ? -1 : 1;
        signed_step = static_cast<double>(dir) * chain.eps;

        if (dir < 0) {
            copy_vec<DIM>(z_minus, z_cur);
            copy_vec<DIM>(p_minus, p_cur);
            copy_vec<DIM>(g_minus, g_cur);
        } else {
            copy_vec<DIM>(z_plus, z_cur);
            copy_vec<DIM>(p_plus, p_cur);
            copy_vec<DIM>(g_plus, g_cur);
        }

        lp_sub = -INFINITY;
        log_w_sub = -INFINITY;
        leaf_idx = 0;
        n_leaves = 1 << depth;
        advance_first_half_leapfrog();
    }

    MEGANUTS_HD void start_new_tree() {
        double p0[DIM];
        chain.rng.template fill_normal<DIM>(p0, 1.0);

        double kinetic0 = 0.0;
        for (int j = 0; j < DIM; ++j) {
            kinetic0 += 0.5 * p0[j] * p0[j];
        }
        H0 = -chain.logp + kinetic0;
        lp_prop = chain.logp;
        log_w_tot = 0.0;  // Initial state has weight exp(H0 - H0) = 1 -> log_w = 0

        for (int j = 0; j < DIM; ++j) {
            z_minus[j] = chain.z[j];
            z_plus[j]  = chain.z[j];
            z_prop[j]  = chain.z[j];

            p_minus[j] = p0[j];
            p_plus[j]  = p0[j];
            rho_tot[j] = p0[j];

            g_minus[j] = chain.grad_z[j];
            g_plus[j]  = chain.grad_z[j];
            g_prop[j]  = chain.grad_z[j];
        }

        sum_alpha = 0.0;
        n_alpha = 0;
        diverging = false;
        depth = 0;
        start_new_subtree();
    }

    MEGANUTS_HD void init(
        uint64_t seed,
        int chain_id,
        double eps0,
        int n_warm,
        int n_samp,
        double target_accept = 0.85,
        double init_scale = 0.25
    ) {
        chain.rng.init(seed, static_cast<uint64_t>(chain_id + 1));
        chain.rng.template fill_normal<DIM>(chain.z, init_scale);
        chain.eps = eps0;
        chain.dual_avg.init(eps0, target_accept);
        chain.n_divergences = 0;
        chain.total_leapfrogs = 0;

        n_warmup = n_warm;
        n_samples = n_samp;
        draw_idx = 0;
        initialized = false;
        finished = false;
        copy_vec<DIM>(chain.z, z_eval);
    }

    template <typename SampleTransformFn>
    MEGANUTS_HD void finish_tree(
        const double u_map[DIM],
        const double L_chol[DIM * DIM],
        double* out_samples,
        int chain_id,
        SampleTransformFn&& write_sample
    ) {
        const bool in_warmup = (draw_idx < n_warmup);
        copy_vec<DIM>(z_prop, chain.z);
        copy_vec<DIM>(g_prop, chain.grad_z);
        chain.logp = lp_prop;

        if (diverging && !in_warmup) {
            chain.n_divergences += 1;
        }

        if (in_warmup) {
            double mean_alpha = (n_alpha > 0) ? (sum_alpha / static_cast<double>(n_alpha)) : 0.0;
            chain.eps = chain.dual_avg.update(mean_alpha);
            draw_idx += 1;
            if (draw_idx == n_warmup) {
                chain.eps = chain.dual_avg.final_eps();
                chain.total_leapfrogs = 0;  // Report post-warmup sampling leapfrogs cleanly
            }
        } else {
            int sample_idx = draw_idx - n_warmup;
            double u[DIM];
            whiten_z_to_u<DIM>(chain.z, u_map, L_chol, u);
            double* dst = out_samples + (static_cast<size_t>(chain_id) * n_samples + sample_idx) * DIM;
            write_sample(u, dst);
            draw_idx += 1;
        }

        if (draw_idx >= n_warmup + n_samples) {
            finished = true;
        } else {
            start_new_tree();
        }
    }

    template <typename SampleTransformFn>
    MEGANUTS_HD void on_eval_done(
        double lp_cur,
        const double grad_in[DIM],
        const double u_map[DIM],
        const double L_chol[DIM * DIM],
        double* out_samples,
        int chain_id,
        SampleTransformFn&& write_sample
    ) {
        // Very first evaluation initializes logp & grad_z at the starting point `chain.z`
        if (!initialized) {
            chain.logp = lp_cur;
            copy_vec<DIM>(grad_in, chain.grad_z);
            initialized = true;
            start_new_tree();
            return;
        }

        // 1. Complete second half-step of velocity Verlet and check Hamiltonian energy conservation
        chain.total_leapfrogs += 1;
        double kinetic_cur = 0.0;
        for (int j = 0; j < DIM; ++j) {
            g_cur[j] = grad_in[j];
            p_cur[j] += 0.5 * signed_step * g_cur[j];
            kinetic_cur += 0.5 * p_cur[j] * p_cur[j];
        }
        double H_cur = -lp_cur + kinetic_cur;
        double dH = H_cur - H0;
        if (!is_finite_d(H_cur) || dH > MAX_ENERGY_ERROR) {
            diverging = true;
            finish_tree(u_map, L_chol, out_samples, chain_id, write_sample);
            return;
        }

        // 2. Accumulate dual-averaging acceptance statistic & update multinomial subtree proposal
        double alpha_leaf = (dH <= 0.0) ? 1.0 : exp(-dH);
        sum_alpha += alpha_leaf;
        n_alpha += 1;

        double log_w_leaf = -dH;
        double new_log_w_sub = logaddexp_d(log_w_sub, log_w_leaf);
        if (leaf_idx == 0 || log(chain.rng.uniform01()) < (log_w_leaf - new_log_w_sub)) {
            copy_vec<DIM>(z_cur, z_sub);
            copy_vec<DIM>(g_cur, g_sub);
            lp_sub = lp_cur;
        }
        log_w_sub = new_log_w_sub;

        // 3. Iterative dyadic-stack internal subtree U-turn check:
        //    Whenever bit `level` of `leaf_idx` is 1, this leaf completes the right half of a
        //    `2^(level+1)` dyadic sub-block whose left half was saved in `stack_*[level]`.
        //    We pop and merge bottom-up, checking the generalized U-turn condition at every merge.
        double p_block_start[DIM];
        double rho_merged[DIM];
        copy_vec<DIM>(p_cur, p_block_start);
        copy_vec<DIM>(p_cur, rho_merged);

        int level = 0;
        int trailing_bits = leaf_idx;
        while (trailing_bits & 1) {
            for (int j = 0; j < DIM; ++j) {
                rho_merged[j] += stack_rho_sum[level][j];
                p_block_start[j] = stack_p_start[level][j];
            }
            bool uturn = (dir < 0)
                ? is_uturn_identity<DIM>(p_cur, p_block_start, rho_merged)
                : is_uturn_identity<DIM>(p_block_start, p_cur, rho_merged);
            if (uturn) {
                // Reject invalid subtree immediately without corrupting `z_prop`
                finish_tree(u_map, L_chol, out_samples, chain_id, write_sample);
                return;
            }
            trailing_bits >>= 1;
            level += 1;
        }
        copy_vec<DIM>(p_block_start, stack_p_start[level]);
        copy_vec<DIM>(rho_merged, stack_rho_sum[level]);

        // 4. If more leaves remain in this `2^depth` subtree, take the next leapfrog step
        leaf_idx += 1;
        if (leaf_idx < n_leaves) {
            advance_first_half_leapfrog();
            return;
        }

        // 5. Entire `2^depth` subtree completed without divergence or internal U-turn!
        //    Merge into the main tree via Betancourt's biased progressive acceptance `min(1, W_sub / W_tot)`.
        copy_vec<DIM>(rho_merged, rho_sub);
        double log_accept_subtree = log_w_sub - log_w_tot;
        if (log_accept_subtree >= 0.0 || log(chain.rng.uniform01()) < log_accept_subtree) {
            copy_vec<DIM>(z_sub, z_prop);
            copy_vec<DIM>(g_sub, g_prop);
            lp_prop = lp_sub;
        }
        log_w_tot = logaddexp_d(log_w_tot, log_w_sub);

        if (dir < 0) {
            copy_vec<DIM>(z_cur, z_minus);
            copy_vec<DIM>(p_cur, p_minus);
            copy_vec<DIM>(g_cur, g_minus);
        } else {
            copy_vec<DIM>(z_cur, z_plus);
            copy_vec<DIM>(p_cur, p_plus);
            copy_vec<DIM>(g_cur, g_plus);
        }
        for (int j = 0; j < DIM; ++j) {
            rho_tot[j] += rho_sub[j];
        }

        // 6. Check global main-tree U-turn or max depth; otherwise double the tree again
        depth += 1;
        if (is_uturn_identity<DIM>(p_minus, p_plus, rho_tot) || depth >= MAX_TREE_DEPTH) {
            finish_tree(u_map, L_chol, out_samples, chain_id, write_sample);
        } else {
            start_new_subtree();
        }
    }
};

}  // namespace meganuts
