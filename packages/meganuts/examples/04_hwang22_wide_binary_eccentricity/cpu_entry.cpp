// C++17 CPU mirror entrypoints for Example 04 (Hwang+22 Gaia Wide-Binary Eccentricity & Twins).
#include "model.cuh"

extern "C" {

void hwang22_binned_eval_cpu(
    int n_data,
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* C_svd_soa,
    const int32_t* bin_id,
    const double* V_coeffs_rk,
    double* out_lp,
    double* out_gz
) {
    hwang22::Hwang22BinnedModel model{};
    model.n_data = n_data;
    model.C_svd_soa = C_svd_soa;
    model.bin_id = bin_id;
    model.V_coeffs = V_coeffs_rk;
    meganuts::eval_batch_cpu<hwang22::Hwang22BinnedModel>(
        model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz
    );
}

void hwang22_binned_nuts_cpu(
    int n_data,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    uint64_t seed,
    const double* u_map,
    const double* L_chol,
    const double* C_svd_soa,
    const int32_t* bin_id,
    const double* V_coeffs_rk,
    double* out_samples,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs
) {
    hwang22::Hwang22BinnedModel model{};
    model.n_data = n_data;
    model.C_svd_soa = C_svd_soa;
    model.bin_id = bin_id;
    model.V_coeffs = V_coeffs_rk;
    meganuts::run_nuts_cpu<hwang22::Hwang22BinnedModel>(
        model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs
    );
}

void hwang22_cont_eval_cpu(
    int n_data,
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* C_svd_soa,
    const double* log_s,
    const double* V_coeffs_kr,
    double* out_lp,
    double* out_gz
) {
    hwang22::Hwang22ContinuousModel model{};
    model.n_data = n_data;
    model.C_svd_soa = C_svd_soa;
    model.log_s = log_s;
    model.V_coeffs = V_coeffs_kr;
    meganuts::eval_batch_cpu<hwang22::Hwang22ContinuousModel>(
        model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz
    );
}

void hwang22_cont_nuts_cpu(
    int n_data,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    uint64_t seed,
    const double* u_map,
    const double* L_chol,
    const double* C_svd_soa,
    const double* log_s,
    const double* V_coeffs_kr,
    double* out_samples,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs
) {
    hwang22::Hwang22ContinuousModel model{};
    model.n_data = n_data;
    model.C_svd_soa = C_svd_soa;
    model.log_s = log_s;
    model.V_coeffs = V_coeffs_kr;
    meganuts::run_nuts_cpu<hwang22::Hwang22ContinuousModel>(
        model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs
    );
}

void hwang22_twin_eval_cpu(
    int n_data,
    int n_pts,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* C_coeffs_soa,
    const double* K_normal,
    double* out_lp,
    double* out_gz
) {
    hwang22::Hwang22TwinMixtureModel model{};
    model.n_data = n_data;
    model.C_coeffs_soa = C_coeffs_soa;
    model.K_normal = K_normal;
    meganuts::eval_batch_cpu<hwang22::Hwang22TwinMixtureModel>(
        model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz
    );
}

void hwang22_twin_nuts_cpu(
    int n_data,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    uint64_t seed,
    const double* u_map,
    const double* L_chol,
    const double* C_coeffs_soa,
    const double* K_normal,
    double* out_samples,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs
) {
    hwang22::Hwang22TwinMixtureModel model{};
    model.n_data = n_data;
    model.C_coeffs_soa = C_coeffs_soa;
    model.K_normal = K_normal;
    meganuts::run_nuts_cpu<hwang22::Hwang22TwinMixtureModel>(
        model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs
    );
}

}  // extern "C"
