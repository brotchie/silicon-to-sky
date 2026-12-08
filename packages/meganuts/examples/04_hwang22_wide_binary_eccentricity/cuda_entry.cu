// CUDA megakernel entrypoints for Example 04 (Hwang+22 Gaia Wide-Binary Eccentricity & Twins).
#include "model.cuh"

extern "C" {

int hwang22_binned_nuts_cuda(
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
    int32_t* out_n_leapfrogs,
    double* out_ms
) {
    meganuts::DeviceBuffer<double> d_C, d_V;
    meganuts::DeviceBuffer<int32_t> d_bin;
    if (!d_C.upload(C_svd_soa, static_cast<size_t>(hwang22::N_RANK) * static_cast<size_t>(n_data))) return -1;
    if (!d_bin.upload(bin_id, static_cast<size_t>(n_data))) return -1;
    if (!d_V.upload(V_coeffs_rk, hwang22::N_RANK * hwang22::N_ALPHA_COEFFS)) return -1;

    hwang22::Hwang22BinnedModel dev_model{};
    dev_model.n_data = n_data;
    dev_model.C_svd_soa = d_C.data();
    dev_model.bin_id = d_bin.data();
    dev_model.V_coeffs = d_V.data();

    return meganuts::run_nuts_cuda(
        dev_model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs, out_ms
    );
}

int hwang22_cont_nuts_cuda(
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
    int32_t* out_n_leapfrogs,
    double* out_ms
) {
    meganuts::DeviceBuffer<double> d_C, d_ls;
    if (!d_C.upload(C_svd_soa, static_cast<size_t>(hwang22::N_RANK) * static_cast<size_t>(n_data))) return -1;
    if (!d_ls.upload(log_s, static_cast<size_t>(n_data))) return -1;
    MEGANUTS_CUDA_CHECK(cudaMemcpyToSymbol(
        hwang22::c_hwang22_V_kr,
        V_coeffs_kr,
        static_cast<size_t>(hwang22::N_ALPHA_COEFFS) * hwang22::N_RANK * sizeof(double)
    ));

    hwang22::Hwang22ContinuousModel dev_model{};
    dev_model.n_data = n_data;
    dev_model.C_svd_soa = d_C.data();
    dev_model.log_s = d_ls.data();
    dev_model.V_coeffs = nullptr;

    return meganuts::run_nuts_cuda(
        dev_model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs, out_ms
    );
}

int hwang22_twin_nuts_cuda(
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
    int32_t* out_n_leapfrogs,
    double* out_ms
) {
    meganuts::DeviceBuffer<double> d_C, d_Kn;
    if (!d_C.upload(C_coeffs_soa, static_cast<size_t>(hwang22::N_TWIN_COEFFS) * static_cast<size_t>(n_data))) return -1;
    if (!d_Kn.upload(K_normal, static_cast<size_t>(n_data))) return -1;

    hwang22::Hwang22TwinMixtureModel dev_model{};
    dev_model.n_data = n_data;
    dev_model.C_coeffs_soa = d_C.data();
    dev_model.K_normal = d_Kn.data();

    return meganuts::run_nuts_cuda(
        dev_model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        u_map, L_chol, out_samples, out_n_div, out_n_leapfrogs, out_ms
    );
}

}  // extern "C"
