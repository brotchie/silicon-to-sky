// CUDA megakernel entrypoint for Example 02 (Bayesian Logistic Regression, DIM=5).
#include "model.cuh"

extern "C" {

int logistic_nuts_cuda(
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
    int32_t* out_n_leapfrogs,
    double* out_ms
) {
    meganuts::DeviceBuffer<double> d_X, d_y;
    if (!d_X.upload(X, static_cast<size_t>(n_data) * LogisticModel::DIM)) return -1;
    if (!d_y.upload(y, static_cast<size_t>(n_data))) return -1;

    LogisticModel dev_model{};
    dev_model.n_data = n_data;
    dev_model.X = d_X.data();
    dev_model.y = d_y.data();
    dev_model.prior_inv_var = prior_inv_var;

    return meganuts::run_nuts_cuda(
        dev_model, n_chains, n_warmup, n_samples, eps0, 0.85, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs, out_ms
    );
}

}  // extern "C"
