// Multi-threaded C++17 CPU entrypoint for `GaiaWbV3Model` powered by `<meganuts/meganuts.cuh>`.
// Compiles locally on macOS/Linux via `meganuts.compile_cpu(...)` for $0 Gate 1 parity & CPU fan-out.

#include <vector>
#include "wb_model.cuh"

using namespace gaia_dr4_wb;

extern "C" {

void wb_v3_eval_batch_cpu(
    int n_real,
    int n_pts,
    double total_prior_log_norm,
    double sfrac_mean,
    const double* z_batch,
    const double* u_map,
    const double* L_chol,
    const double* vp,
    const double* vt,
    const double* si,
    const double* log10_065_an,
    const double* log_s_k,
    const double* pb,
    const int32_t* cid,
    const float* pp6_pad12,
    const double* zp5_T,
    const double* pt_sym,
    const double* zt_sym,
    const double* surv_frac,
    const double* g_lut,
    double* out_lp,
    double* out_gz
) {
    const size_t n = static_cast<size_t>(n_real);
    const size_t trip_cells = P_AG_T * P_AE_T;
    std::vector<PairD2> tz_soa(n * trip_cells);
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < trip_cells; ++k) {
            const size_t src = i * trip_cells + k;
            tz_soa[k * n + i] = PairD2{pt_sym[src], zt_sym[src]};
        }
    }

    GaiaWbV3Model model{};
    model.n_data = n_real;
    model.total_prior_log_norm = total_prior_log_norm;
    model.sfrac_mean = sfrac_mean;
    model.vp_arr = vp;
    model.vt_arr = vt;
    model.si_arr = si;
    model.log10_065_an_arr = log10_065_an;
    model.log_s_k_arr = log_s_k;
    model.pb_arr = pb;
    model.cid_arr = cid;
    model.pp6_pad12_f4 = reinterpret_cast<const Vec4f*>(pp6_pad12);
    model.pp6_tiled = nullptr;
    model.zp5_T = zp5_T;
    model.pt_sym = pt_sym;
    model.zt_sym = zt_sym;
    model.pt_zt_interleaved = nullptr;
    model.pt_zt_soa_d2 = tz_soa.data();
    model.surv_frac = surv_frac;
    model.g_lut = g_lut;

    meganuts::eval_batch_cpu<GaiaWbV3Model>(model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz);
}

void wb_v3_run_nuts_cpu(
    int n_real,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    uint64_t seed,
    int n_threads,
    double total_prior_log_norm,
    double sfrac_mean,
    const double* u_map,
    const double* L_chol,
    const double* vp,
    const double* vt,
    const double* si,
    const double* log10_065_an,
    const double* log_s_k,
    const double* pb,
    const int32_t* cid,
    const float* pp6_pad12,
    const double* zp5_T,
    const double* pt_sym,
    const double* zt_sym,
    const double* surv_frac,
    const double* g_lut,
    double* out_samples_phys,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs
) {
    const size_t n = static_cast<size_t>(n_real);
    const size_t trip_cells = P_AG_T * P_AE_T;
    std::vector<PairD2> tz_soa(n * trip_cells);
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < trip_cells; ++k) {
            const size_t src = i * trip_cells + k;
            tz_soa[k * n + i] = PairD2{pt_sym[src], zt_sym[src]};
        }
    }

    GaiaWbV3Model model{};
    model.n_data = n_real;
    model.total_prior_log_norm = total_prior_log_norm;
    model.sfrac_mean = sfrac_mean;
    model.vp_arr = vp;
    model.vt_arr = vt;
    model.si_arr = si;
    model.log10_065_an_arr = log10_065_an;
    model.log_s_k_arr = log_s_k;
    model.pb_arr = pb;
    model.cid_arr = cid;
    model.pp6_pad12_f4 = reinterpret_cast<const Vec4f*>(pp6_pad12);
    model.pp6_tiled = nullptr;
    model.zp5_T = zp5_T;
    model.pt_sym = pt_sym;
    model.zt_sym = zt_sym;
    model.pt_zt_interleaved = nullptr;
    model.pt_zt_soa_d2 = tz_soa.data();
    model.surv_frac = surv_frac;
    model.g_lut = g_lut;

    meganuts::run_nuts_cpu<GaiaWbV3Model>(
        model, n_chains, n_warmup, n_samples, eps0, 0.85, seed,
        u_map, L_chol, out_samples_phys, out_n_div, out_n_leapfrogs, n_threads
    );
}

}  // extern "C"
