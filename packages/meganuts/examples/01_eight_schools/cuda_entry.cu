// CUDA megakernel entrypoint for Example 01 (Eight Schools) using `cuda_runner.cuh`.
#include "model.cuh"

extern "C" {

int eight_schools_eval_cuda(
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* y,
    const double* sigma,
    double* out_lp,
    double* out_gz
) {
    meganuts::DeviceBuffer<double> d_y, d_sigma;
    if (!d_y.upload(y, 8) || !d_sigma.upload(sigma, 8)) return -1;

    EightSchoolsModel dev_model{};
    dev_model.n_data = 8;
    dev_model.y = d_y.data();
    dev_model.sigma = d_sigma.data();
    return meganuts::eval_batch_cuda(dev_model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz);
}

int eight_schools_nuts_cuda(
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    uint64_t seed,
    const double* u_map,
    const double* L_chol,
    const double* y,
    const double* sigma,
    double* out_samples,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs,
    double* out_ms
) {
    meganuts::DeviceBuffer<double> d_y, d_sigma;
    if (!d_y.upload(y, 8) || !d_sigma.upload(sigma, 8)) return -1;

    EightSchoolsModel dev_model{};
    dev_model.n_data = 8;
    dev_model.y = d_y.data();
    dev_model.sigma = d_sigma.data();
    return meganuts::run_nuts_cuda(
        dev_model, n_chains, n_warmup, n_samples, eps0, 0.85, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs, out_ms
    );
}

}  // extern "C"
