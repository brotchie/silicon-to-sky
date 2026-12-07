// Multi-threaded C++17 CPU entrypoint for 7D MOND `GaiaWbMond3DModel<false|true>` powered by `<meganuts/meganuts.cuh>`.
// Compiles locally on macOS/Linux via `meganuts.compile_cpu(...)` for $0 Gate 0/1 parity & CPU fan-out.

#include <vector>
#include "wb_mond3d_model.cuh"

using namespace gaia_dr4_wb;

namespace {
std::vector<PairD2> build_triples_1d_soa(
    int n_real, double ag_fixed, const double* pt_sym, const double* zt_sym
) {
    int ig;
    double w_ag[4], dw_ag[4];
    meganuts::bspline_weights_derivs(ag_fixed, AG0_TRIP, DAG_TRIP, N_AG_TRIP, ig, w_ag, dw_ag);
    const size_t n = static_cast<size_t>(n_real);
    std::vector<PairD2> out(P_AE_T * n);
    for (size_t i = 0; i < n; ++i) {
        const size_t base = i * (P_AG_T * P_AE_T);
        for (int ae = 0; ae < P_AE_T; ++ae) {
            double pt = 0.0, zt = 0.0;
            for (int og = 0; og < 4; ++og) {
                const size_t src = base + static_cast<size_t>(ig - 1 + og) * P_AE_T + ae;
                pt += pt_sym[src] * w_ag[og];
                zt += zt_sym[src] * w_ag[og];
            }
            out[static_cast<size_t>(ae) * n + i] = PairD2{pt, zt};
        }
    }
    return out;
}

std::vector<PairD2> build_triples_2d_soa(int n_real, const double* pt_sym, const double* zt_sym) {
    const size_t n = static_cast<size_t>(n_real);
    const size_t cells = P_AG_T * P_AE_T;
    std::vector<PairD2> out(cells * n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < cells; ++k) {
            const size_t src = i * cells + k;
            out[k * n + i] = PairD2{pt_sym[src], zt_sym[src]};
        }
    }
    return out;
}
}  // namespace

extern "C" {

void wb_mond3d_eval_batch_cpu(
    int free_a0,
    double ag_trip_fixed,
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
    const double* log10_065_an_over_a0,
    const double* log_s_k,
    const double* pb,
    const int32_t* cid,
    const float* p7_raw_T,
    const double* z6_T,
    const double* pt_sym,
    const double* zt_sym,
    const double* surv_frac,
    double* out_lp,
    double* out_gz
) {
    if (!free_a0) {
        auto t1d = build_triples_1d_soa(n_real, ag_trip_fixed, pt_sym, zt_sym);
        GaiaWbMond3DModel<false> model{};
        model.n_data = n_real;
        model.total_prior_log_norm = total_prior_log_norm;
        model.sfrac_mean = sfrac_mean;
        model.vp_arr = vp;
        model.vt_arr = vt;
        model.si_arr = si;
        model.log10_065_an_over_a0_arr = log10_065_an_over_a0;
        model.log_s_k_arr = log_s_k;
        model.pb_arr = pb;
        model.cid_arr = cid;
        model.p7_raw_T = p7_raw_T;
        model.p7_tiled = nullptr;
        model.z6_T = z6_T;
        model.pt_zt_1d_soa = t1d.data();
        model.pt_zt_2d_soa = nullptr;
        model.surv_frac = surv_frac;
        meganuts::eval_batch_cpu<GaiaWbMond3DModel<false>>(model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz);
    } else {
        auto t2d = build_triples_2d_soa(n_real, pt_sym, zt_sym);
        GaiaWbMond3DModel<true> model{};
        model.n_data = n_real;
        model.total_prior_log_norm = total_prior_log_norm;
        model.sfrac_mean = sfrac_mean;
        model.vp_arr = vp;
        model.vt_arr = vt;
        model.si_arr = si;
        model.log10_065_an_over_a0_arr = log10_065_an_over_a0;
        model.log_s_k_arr = log_s_k;
        model.pb_arr = pb;
        model.cid_arr = cid;
        model.p7_raw_T = p7_raw_T;
        model.p7_tiled = nullptr;
        model.z6_T = z6_T;
        model.pt_zt_1d_soa = nullptr;
        model.pt_zt_2d_soa = t2d.data();
        model.surv_frac = surv_frac;
        meganuts::eval_batch_cpu<GaiaWbMond3DModel<true>>(model, n_pts, z_batch, u_map, L_chol, out_lp, out_gz);
    }
}

void wb_mond3d_run_nuts_cpu(
    int free_a0,
    double ag_trip_fixed,
    int n_real,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    double init_scale,
    uint64_t seed,
    int n_threads,
    double total_prior_log_norm,
    double sfrac_mean,
    const double* u_map,
    const double* L_chol,
    const double* vp,
    const double* vt,
    const double* si,
    const double* log10_065_an_over_a0,
    const double* log_s_k,
    const double* pb,
    const int32_t* cid,
    const float* p7_raw_T,
    const double* z6_T,
    const double* pt_sym,
    const double* zt_sym,
    const double* surv_frac,
    double* out_samples_phys,
    int32_t* out_n_div,
    int32_t* out_n_leapfrogs
) {
    if (!free_a0) {
        auto t1d = build_triples_1d_soa(n_real, ag_trip_fixed, pt_sym, zt_sym);
        GaiaWbMond3DModel<false> model{};
        model.n_data = n_real;
        model.total_prior_log_norm = total_prior_log_norm;
        model.sfrac_mean = sfrac_mean;
        model.vp_arr = vp;
        model.vt_arr = vt;
        model.si_arr = si;
        model.log10_065_an_over_a0_arr = log10_065_an_over_a0;
        model.log_s_k_arr = log_s_k;
        model.pb_arr = pb;
        model.cid_arr = cid;
        model.p7_raw_T = p7_raw_T;
        model.p7_tiled = nullptr;
        model.z6_T = z6_T;
        model.pt_zt_1d_soa = t1d.data();
        model.pt_zt_2d_soa = nullptr;
        model.surv_frac = surv_frac;
        meganuts::run_nuts_cpu<GaiaWbMond3DModel<false>>(
            model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
            u_map, L_chol, out_samples_phys, out_n_div, out_n_leapfrogs, n_threads, init_scale
        );
    } else {
        auto t2d = build_triples_2d_soa(n_real, pt_sym, zt_sym);
        GaiaWbMond3DModel<true> model{};
        model.n_data = n_real;
        model.total_prior_log_norm = total_prior_log_norm;
        model.sfrac_mean = sfrac_mean;
        model.vp_arr = vp;
        model.vt_arr = vt;
        model.si_arr = si;
        model.log10_065_an_over_a0_arr = log10_065_an_over_a0;
        model.log_s_k_arr = log_s_k;
        model.pb_arr = pb;
        model.cid_arr = cid;
        model.p7_raw_T = p7_raw_T;
        model.p7_tiled = nullptr;
        model.z6_T = z6_T;
        model.pt_zt_1d_soa = nullptr;
        model.pt_zt_2d_soa = t2d.data();
        model.surv_frac = surv_frac;
        meganuts::run_nuts_cpu<GaiaWbMond3DModel<true>>(
            model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
            u_map, L_chol, out_samples_phys, out_n_div, out_n_leapfrogs, n_threads, init_scale
        );
    }
}

}  // extern "C"
