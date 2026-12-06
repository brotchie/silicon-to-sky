// C++17 CPU mirror entrypoint for Example 01 (Eight Schools).
#include "model.cuh"

extern "C" {

void eight_schools_eval_cpu(
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* y,
    const double* sigma,
    double* out_lp,
    double* out_gz
) {
    EightSchoolsModel model{};
    model.n_data = 8;
    model.y = y;
    model.sigma = sigma;
    meganuts::eval_batch_cpu<EightSchoolsModel>(model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz);
}

void eight_schools_nuts_cpu(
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
    int32_t* out_n_leapfrogs
) {
    EightSchoolsModel model{};
    model.n_data = 8;
    model.y = y;
    model.sigma = sigma;
    meganuts::run_nuts_cpu<EightSchoolsModel>(
        model, n_chains, n_warmup, n_samples, eps0, 0.85, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs
    );
}

}  // extern "C"
