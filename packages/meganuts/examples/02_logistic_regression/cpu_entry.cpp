// C++17 CPU mirror entrypoint for Example 02 (Bayesian Logistic Regression, DIM=5).
#include "model.cuh"

extern "C" {

void logistic_eval_cpu(
    int n_data,
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* X,
    const double* y,
    double prior_inv_var,
    double* out_lp,
    double* out_gz
) {
    LogisticModel model{};
    model.n_data = n_data;
    model.X = X;
    model.y = y;
    model.prior_inv_var = prior_inv_var;
    meganuts::eval_batch_cpu<LogisticModel>(model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz);
}

void logistic_nuts_cpu(
    int n_data,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    uint64_t seed,
    const double* u_map,
    const double* L_chol,
    const double* X,
    const double* y,
    double prior_inv_var,
    double* out_samples,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs
) {
    LogisticModel model{};
    model.n_data = n_data;
    model.X = X;
    model.y = y;
    model.prior_inv_var = prior_inv_var;
    meganuts::run_nuts_cpu<LogisticModel>(
        model, n_chains, n_warmup, n_samples, eps0, 0.85, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs
    );
}

}  // extern "C"
