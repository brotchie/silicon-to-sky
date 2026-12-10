#pragma once
// Full 3D Non-Keplerian MOND/AQUAL/MI 7D C^2 Cubic B-Spline + All-SMEM 6D Z_pure Megakernel Model
// built directly on top of `<meganuts/meganuts.cuh>`.
//
// Template parameter `FREE_A0`:
//   - `false`: 7D fixed-theory model (`ae0, aes, be, dm, ftr, fbg, ba`), 1D host-precontracted `[9, N]` triples
//   - `true`:  8D continuous `log10(a_0 / a_0_fid)` model (`la0, ae0, aes, be, dm, ftr, fbg, ba`), 2D `[11, 9, N]` triples
//
// Key silicon properties:
//   - `BlockThreads = 384` (`12` warps/SM = `3.0` warps/scheduler on A100 @ `<= 168` regs).
//   - `ActiveTileBitmap<200655>` = `25.1 KB` SMEM (`7 * 13 * 5 * 21 * 21` active 4x4 `(vp, vt)` tiles).
//   - Pass 1b (`Z_pure`) contracts all `7 * 13 * 5 = 455` cells over global `(u_max, be, ba)` directly into
//     `sh.z_smem[7][13][5]` (`7.1 KB` SMEM, `0 B` VRAM -> total block SMEM `~33.7 KB < 35 KB` carveout!).
//   - Pass 1a (`P_pure`) reuses V5.5's 2-tile software-pipelined pure-register IEEE FP64 Tensor Cores
//     (`mma.sync.aligned.m8n8k4.row.col.f64`) over GPU-transposed `p7_tiled[200655, 9, 7, 16]` (`809 MiB`,
//     exact `128 B` coalesced warp loads; `+1` edge-replicated `(be, ba)` makes every 4-tap stencil contiguous!).
//   - Pass 2 (`eval_datum`) runs 5D Cell-Morton sorted 1-thread-per-binary stencil with `C^2`-smooth `tanh`
//     boundary clamping matching `gaia_dr4_wb.likelihood.grid_bspline_3d` bit-for-bit.

#include <meganuts/meganuts.cuh>
#include "wb_model.cuh"

namespace gaia_dr4_wb {

// Exact 7D MOND grid constants matching `gaia_dr4_wb.likelihood.grid_bspline_3d`
static constexpr int N_AN_3D = 9;
static constexpr double AN0_3D = -1.5;
static constexpr double DAN_3D = 0.5;

static constexpr int N_AE_3D = 13;
static constexpr double AE0_3D = -0.7;
static constexpr double DAE_3D = 0.30;

static constexpr int N_SIG_3D = 5;
static constexpr double LSIG0_3D = -5.521460917862246;      // log(0.004)
static constexpr double DLSIG_3D = 0.9222198635785399;      // log(40.0) / 4.0

static constexpr int NV_3D = 80;
static constexpr double V_MAX_3D = 3.2;
static constexpr double DV_3D = V_MAX_3D / NV_3D;         // 0.04
static constexpr int P_V3D = NV_3D + 4;                   // 84 (reflective +2/+2)
static constexpr int NT_V3D = P_V3D / 4;                  // 21

static constexpr int N_BE_3D = 7;
static constexpr double BE0_3D = -0.60;
static constexpr double DBE_3D = 0.20;
static constexpr int P_BE3D = N_BE_3D + 2;                // 9 (+1/+1 edge-replicated)

static constexpr int N_BA_3D = 5;
static constexpr double BA0_3D = 0.70;
static constexpr double DBA_3D = 0.45;
static constexpr int P_BA3D = N_BA_3D + 2;                // 7 (+1/+1 edge-replicated)

static constexpr int N_UMAX_3D = 64;
static constexpr double UMAX0_3D = 0.15;
static constexpr double DUMAX_3D = 0.05;

static constexpr int N_Z_SMEM_3D = N_AN_3D * N_AE_3D * N_SIG_3D;                                   // 455
static constexpr int TOTAL_TILES_3D = N_AN_3D * N_AE_3D * N_SIG_3D * NT_V3D * NT_V3D;              // 200,655
static constexpr size_t SCRATCH_Q_CELLS_3D = static_cast<size_t>(N_Z_SMEM_3D) * P_V3D * P_V3D;     // 3,210,480

static constexpr double LN10_3D = 2.3025850929940459;

// Compact scalar-only B-spline state `(i, t, scale)` (4 regs vs 16 regs for full w[4]+dw[4]!)
MEGANUTS_HD void bspline_smooth_clamped_state_3d(
    double x, double x0, double dx, int n_knots,
    int& i_out, double& t_out, double& scale_out
) {
    const double raw = (x - x0) / dx;
    const double hi = static_cast<double>(n_knots - 1) - 1e-7;
    constexpr double wc = 0.25;
    const double hi_c = hi - wc;
    double f, df_draw;
    if (raw > hi_c) {
        const double th = tanh((raw - hi_c) / wc);
        f = hi_c + wc * th;
        df_draw = 1.0 - th * th;
    } else if (raw < wc) {
        const double th = tanh((wc - raw) / wc);
        f = wc * (1.0 - th);
        df_draw = 1.0 - th * th;
    } else {
        f = raw;
        df_draw = 1.0;
    }
    if (f < 0.0) f = 0.0;
    if (f > hi) f = hi;
    const int i = static_cast<int>(floor(f));
    i_out = i;
    t_out = f - static_cast<double>(i);
    scale_out = df_draw / dx;
}

MEGANUTS_HD void bspline_v_state_3d(
    double x, double x0, double dx, int n_knots,
    int& i_pad_out, double& t_out, double& scale_out
) {
    const double raw = (x - x0) / dx;
    const double hi = static_cast<double>(n_knots - 1) - 1e-7;
    constexpr double wc = 0.5;
    const double hi_c = hi - wc;
    double f, df_draw;
    if (raw > hi_c) {
        const double th = tanh((raw - hi_c) / wc);
        f = hi_c + wc * th;
        df_draw = 1.0 - th * th;
    } else if (raw > 0.0) {
        f = raw;
        df_draw = 1.0;
    } else {
        f = 0.0;
        df_draw = 0.0;
    }
    if (f < 0.0) f = 0.0;
    if (f > hi) f = hi;
    const double fl = floor(f);
    i_pad_out = static_cast<int>(fl) + 2;
    t_out = f - fl;
    scale_out = df_draw / dx;
}

MEGANUTS_HD void bspline_tap_w_dw(int o, double t, double scale, double& w, double& dw) {
    const double t2 = t * t;
    if (o == 0) {
        const double om = 1.0 - t;
        w = (om * om * om) / 6.0;
        dw = -0.5 * om * om * scale;
    } else if (o == 1) {
        w = ((3.0 * t - 6.0) * t2 + 4.0) / 6.0;
        dw = (1.5 * t2 - 2.0 * t) * scale;
    } else if (o == 2) {
        w = ((-3.0 * t + 3.0) * t2 + 3.0 * t + 1.0) / 6.0;
        dw = (-1.5 * t2 + t + 0.5) * scale;
    } else {
        w = (t2 * t) / 6.0;
        dw = 0.5 * t2 * scale;
    }
}

MEGANUTS_HD int clamp_knot(int k, int n_knots) {
    return k < 0 ? 0 : (k >= n_knots ? (n_knots - 1) : k);
}

// Exact C^2-smooth clamped B-spline matching `_bspline_clamped_idx_w_dw` in `grid_bspline_3d.py`
MEGANUTS_HD void bspline_smooth_clamped_3d(
    double x, double x0, double dx, int n_knots,
    int& i_out, int idx4[4], double w[4], double dw[4]
) {
    double t, scale;
    bspline_smooth_clamped_state_3d(x, x0, dx, n_knots, i_out, t, scale);
    const double om = 1.0 - t;
    const double t2 = t * t;
    const double t3 = t2 * t;
    w[0] = (om * om * om) / 6.0;
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    w[3] = t3 / 6.0;
    dw[0] = -0.5 * om * om * scale;
    dw[1] = (1.5 * t2 - 2.0 * t) * scale;
    dw[2] = (-1.5 * t2 + t + 0.5) * scale;
    dw[3] = 0.5 * t2 * scale;
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        idx4[o] = clamp_knot(i_out + o - 1, n_knots);
    }
}

// Fast index-only helper for Pass 0 tile marking (exact match to `bspline_smooth_clamped_3d`)
MEGANUTS_HD int bspline_smooth_clamped_i_3d(double x, double x0, double dx, int n_knots) {
    const double raw = (x - x0) / dx;
    const double hi = static_cast<double>(n_knots - 1) - 1e-7;
    constexpr double wc = 0.25;
    const double hi_c = hi - wc;
    double f;
    if (raw > hi_c) {
        f = hi_c + wc * tanh((raw - hi_c) / wc);
    } else if (raw < wc) {
        f = wc * (1.0 - tanh((wc - raw) / wc));
    } else {
        f = raw;
    }
    if (f < 0.0) f = 0.0;
    if (f > hi) f = hi;
    return static_cast<int>(floor(f));
}

// Exact C^2-smooth upper-clamped velocity B-spline matching `_bspline_v_idx_w_dw` in `grid_bspline_3d.py`
MEGANUTS_HD void bspline_v_3d(
    double x, double x0, double dx, int n_knots,
    int& i_pad_out, double w[4], double dw[4]
) {
    const double raw = (x - x0) / dx;
    const double hi = static_cast<double>(n_knots - 1) - 1e-7;
    constexpr double wc = 0.5;
    const double hi_c = hi - wc;
    double f, df_draw;
    if (raw > hi_c) {
        const double th = tanh((raw - hi_c) / wc);
        f = hi_c + wc * th;
        df_draw = 1.0 - th * th;
    } else if (raw > 0.0) {
        f = raw;
        df_draw = 1.0;
    } else {
        f = 0.0;
        df_draw = 0.0;
    }
    if (f < 0.0) f = 0.0;
    if (f > hi) f = hi;
    const double fl = floor(f);
    const double t = f - fl;
    const double om = 1.0 - t;
    const double t2 = t * t;
    const double t3 = t2 * t;
    w[0] = (om * om * om) / 6.0;
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    w[3] = t3 / 6.0;
    const double scale = df_draw / dx;
    dw[0] = -0.5 * om * om * scale;
    dw[1] = (1.5 * t2 - 2.0 * t) * scale;
    dw[2] = (-1.5 * t2 + t + 0.5) * scale;
    dw[3] = 0.5 * t2 * scale;
    i_pad_out = static_cast<int>(fl) + 2;
}

MEGANUTS_HD int bspline_v_i_3d(double x, double x0, double dx, int n_knots) {
    const double raw = (x - x0) / dx;
    const double hi = static_cast<double>(n_knots - 1) - 1e-7;
    constexpr double wc = 0.5;
    const double hi_c = hi - wc;
    double f;
    if (raw > hi_c) {
        f = hi_c + wc * tanh((raw - hi_c) / wc);
    } else if (raw > 0.0) {
        f = raw;
    } else {
        f = 0.0;
    }
    if (f < 0.0) f = 0.0;
    if (f > hi) f = hi;
    return static_cast<int>(floor(f)) + 2;
}

template <bool FREE_A0>
struct Mond3DGlobalWeights {
    static constexpr int DIM_V = FREE_A0 ? 8 : 7;
    int be0, ba0;               // contiguous start indices in edge-replicated `[0..8]` and `[0..6]`
    int ibe4[4], iba4[4];       // clamped indices in raw `[0..6]` and `[0..4]` (for z6_T & CPU raw p7_T)
    int iu4[4];                 // clamped u_max indices in `[0..63]`
    double W16x3[16][3];        // [oe*4 + ob] -> (w_be*w_ba, w_be*dw_ba, dw_be*w_ba)
    double wu[4], dwu[4];
    int ig;
    double w_ag[4], dw_ag[4];
    double dag_dla0;
    double v_scale, inv_vs, inv_vs2, dvsc_ddm, u_max, sfrac_mean;
    double la0, ae0, aes, be, dm, ftr, fbg, ba;
    double th[DIM_V];
};

template <bool FREE_A0>
struct GaiaWbMond3DModel : meganuts::ModelDefaults<(FREE_A0 ? 8 : 7), /*BlockThreads=*/384, /*MaxTreeDepth=*/8> {
    static constexpr int DIM = FREE_A0 ? 8 : 7;
    static constexpr int OFF = FREE_A0 ? 1 : 0;  // offset of astrophysical nuisances `(ae0, aes, be, dm, ftr, fbg, ba)`

    struct Shared {
        Mond3DGlobalWeights<FREE_A0> gw;
        double dth_du[DIM];
        double dlj_du[DIM];
        double log_det_j;
        Vec4f z_smem[N_Z_SMEM_3D];                       // 7.11 KB SMEM: (z0, dz_du, dz_dba, dz_dbe)
        meganuts::ActiveTileBitmap<TOTAL_TILES_3D> tile_bits;  // 25.08 KB SMEM
    };

    struct Scratch {
        Vec4f scratch_q4[SCRATCH_Q_CELLS_3D];            // 51.37 MB (only active tiles touched; Z_pure is in SMEM!)
    };

    int n_data;
    double total_prior_log_norm;
    double sfrac_mean;

    // 5D Cell-Morton sorted SoA per-binary inputs [n_data]
    const double* vp_arr;
    const double* vt_arr;
    const double* si_arr;
    const double* log10_065_an_over_a0_arr;  // Host-precomputed log10(max(0.65 * a_N / A0_MOND, 1e-30))
    const double* log_s_k_arr;               // Host-precomputed log10(max(s_AU, 10.0)) - 3.0
    const double* pb_arr;
    const int32_t* cid_arr;

    // Lookup tables
    const float* p7_raw_T;        // [7, 13, 5, 84, 84, 7, 5] float32 (CPU fallback when p7_tiled == nullptr)
    const float* p7_tiled;        // [200655, 9, 7, 16] float32 (GPU coalesced 128B warp loads, 809 MiB!)
    const double* z6_T;           // [7, 13, 5, 64, 7, 5] FP64 (8.15 MB)
    const PairD2* pt_zt_1d_soa;   // [P_AE_T, n_data] double2 (used when FREE_A0 == false)
    const PairD2* pt_zt_2d_soa;   // [P_AG_T, P_AE_T, n_data] double2 (used when FREE_A0 == true)
    const double* surv_frac;      // [16] FP64

    static MEGANUTS_HD void unconstrained_to_physical(
        const double u[DIM],
        double th[DIM],
        double dth_du[DIM],
        double dlj_du[DIM],
        double& log_det_j
    ) {
        log_det_j = 0.0;
        if constexpr (FREE_A0) {
            th[0] = u[0]; dth_du[0] = 1.0; dlj_du[0] = 0.0;
        }
        meganuts::biject_box(u[OFF + 0], -0.65, 2.85, th[OFF + 0], dth_du[OFF + 0], dlj_du[OFF + 0], log_det_j);
        th[OFF + 1] = u[OFF + 1]; dth_du[OFF + 1] = 1.0; dlj_du[OFF + 1] = 0.0;
        meganuts::biject_box(u[OFF + 2], -0.58, 0.58, th[OFF + 2], dth_du[OFF + 2], dlj_du[OFF + 2], log_det_j);
        th[OFF + 3] = u[OFF + 3]; dth_du[OFF + 3] = 1.0; dlj_du[OFF + 3] = 0.0;
        meganuts::biject_box(u[OFF + 4],  0.00, 1.00, th[OFF + 4], dth_du[OFF + 4], dlj_du[OFF + 4], log_det_j);
        meganuts::biject_box(u[OFF + 5],  0.10, 6.00, th[OFF + 5], dth_du[OFF + 5], dlj_du[OFF + 5], log_det_j);
        meganuts::biject_box(u[OFF + 6],  0.75, 2.45, th[OFF + 6], dth_du[OFF + 6], dlj_du[OFF + 6], log_det_j);
    }

    static MEGANUTS_HD void compute_global_weights(
        const double th[DIM], double sfrac_mean, Mond3DGlobalWeights<FREE_A0>& gw
    ) {
        meganuts::copy_vec<DIM>(th, gw.th);
        gw.sfrac_mean = sfrac_mean;
        gw.la0 = FREE_A0 ? th[0] : 0.0;
        gw.ae0 = th[OFF + 0];
        gw.aes = th[OFF + 1];
        gw.be  = th[OFF + 2];
        gw.dm  = th[OFF + 3];
        gw.ftr = th[OFF + 4];
        gw.fbg = th[OFF + 5];
        gw.ba  = th[OFF + 6];

        const double v_raw = sqrt(pow(10.0, gw.dm));
        gw.v_scale = v_raw > 0.25 ? v_raw : 0.25;
        gw.inv_vs = 1.0 / gw.v_scale;
        gw.inv_vs2 = gw.inv_vs * gw.inv_vs;
        gw.dvsc_ddm = (v_raw > 0.25) ? (0.5 * LN10_3D * v_raw) : 0.0;
        gw.u_max = VT_MAX * gw.inv_vs;

        double w_be[4], dw_be[4], w_ba[4], dw_ba[4];
        bspline_smooth_clamped_3d(gw.be, BE0_3D, DBE_3D, N_BE_3D, gw.be0, gw.ibe4, w_be, dw_be);
        bspline_smooth_clamped_3d(gw.ba, BA0_3D, DBA_3D, N_BA_3D, gw.ba0, gw.iba4, w_ba, dw_ba);
        int iu_dummy;
        bspline_smooth_clamped_3d(gw.u_max, UMAX0_3D, DUMAX_3D, N_UMAX_3D, iu_dummy, gw.iu4, gw.wu, gw.dwu);

        for (int oe = 0; oe < 4; ++oe) {
            for (int ob = 0; ob < 4; ++ob) {
                const int k = oe * 4 + ob;
                gw.W16x3[k][0] = w_be[oe] * w_ba[ob];
                gw.W16x3[k][1] = w_be[oe] * dw_ba[ob];
                gw.W16x3[k][2] = dw_be[oe] * w_ba[ob];
            }
        }

        if constexpr (FREE_A0) {
            const double ag_raw = pow(10.0, gw.la0);
            const bool ag_in = (ag_raw > 0.0 && ag_raw < 2.0);
            const double ag_c = ag_raw < 0.0 ? 0.0 : (ag_raw > 2.0 ? 2.0 : ag_raw);
            gw.dag_dla0 = ag_in ? (LN10_3D * ag_raw) : 0.0;
            meganuts::bspline_weights_derivs(ag_c, AG0_TRIP, DAG_TRIP, N_AG_TRIP, gw.ig, gw.w_ag, gw.dw_ag);
        } else {
            gw.ig = 0;
            gw.dag_dla0 = 0.0;
        }
    }

#ifdef __CUDACC__
    static __device__ __forceinline__ void load_tiled_4x4_3d(
        int tile_id, int be0, int ba0, int lane_id,
        const float* __restrict__ p7_tiled_ptr,
        float v01[4], float v23[4]
    ) {
        const float* p = p7_tiled_ptr
            + (static_cast<size_t>(tile_id) * P_BE3D + be0) * (P_BA3D * 16)
            + ba0 * 16 + lane_id;
        v01[0] = __ldg(p + 0 * (P_BA3D * 16));
        v23[0] = __ldg(p + 0 * (P_BA3D * 16) + 32);
        v01[1] = __ldg(p + 1 * (P_BA3D * 16));
        v23[1] = __ldg(p + 1 * (P_BA3D * 16) + 32);
        v01[2] = __ldg(p + 2 * (P_BA3D * 16));
        v23[2] = __ldg(p + 2 * (P_BA3D * 16) + 32);
        v01[3] = __ldg(p + 3 * (P_BA3D * 16));
        v23[3] = __ldg(p + 3 * (P_BA3D * 16) + 32);
    }

    static __device__ __forceinline__ void compute_store_tiled_4x4_3d(
        int tile_id, int grp, int sub,
        const float v01[4], const float v23[4],
        double b_frag0, double b_frag1, double b_frag2, double b_frag3,
        Scratch* sc
    ) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
        const int src0 = ((sub & 1) << 4) | grp;
        const int src1 = src0 | 8;
        const bool hi_ba = (sub >= 2);

        double d0_0 = 0.0, d0_1 = 0.0;
        {
            float s0 = __shfl_sync(0xffffffffU, v01[0], src0);
            float s2 = __shfl_sync(0xffffffffU, v23[0], src0);
            double a0 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag0));

            s0 = __shfl_sync(0xffffffffU, v01[1], src0);
            s2 = __shfl_sync(0xffffffffU, v23[1], src0);
            a0 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag1));

            s0 = __shfl_sync(0xffffffffU, v01[2], src0);
            s2 = __shfl_sync(0xffffffffU, v23[2], src0);
            a0 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag2));

            s0 = __shfl_sync(0xffffffffU, v01[3], src0);
            s2 = __shfl_sync(0xffffffffU, v23[3], src0);
            a0 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag3));
        }

        double d1_0 = 0.0, d1_1 = 0.0;
        {
            float s0 = __shfl_sync(0xffffffffU, v01[0], src1);
            float s2 = __shfl_sync(0xffffffffU, v23[0], src1);
            double a1 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag0));

            s0 = __shfl_sync(0xffffffffU, v01[1], src1);
            s2 = __shfl_sync(0xffffffffU, v23[1], src1);
            a1 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag1));

            s0 = __shfl_sync(0xffffffffU, v01[2], src1);
            s2 = __shfl_sync(0xffffffffU, v23[2], src1);
            a1 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag2));

            s0 = __shfl_sync(0xffffffffU, v01[3], src1);
            s2 = __shfl_sync(0xffffffffU, v23[3], src1);
            a1 = static_cast<double>(hi_ba ? s2 : s0);
            asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag3));
        }

        float qbe0 = __shfl_sync(0xffffffffU, static_cast<float>(d0_0), (grp << 2) | 1);
        float qbe1 = __shfl_sync(0xffffffffU, static_cast<float>(d1_0), (grp << 2) | 1);
        if (sub == 0) {
            const int tt = tile_id % NT_V3D;
            const int tmp = tile_id / NT_V3D;
            const int tp = tmp % NT_V3D;
            const int kas = tmp / NT_V3D;
            const size_t kas_base = static_cast<size_t>(kas) * P_V3D;
            const int dp0 = grp >> 2, dt0 = grp & 3;
            const int dp1 = (8 + grp) >> 2, dt1 = (8 + grp) & 3;
            const size_t cid0 = (kas_base + (tp << 2) + dp0) * P_V3D + (tt << 2) + dt0;
            const size_t cid1 = (kas_base + (tp << 2) + dp1) * P_V3D + (tt << 2) + dt1;
            sc->scratch_q4[cid0] = make_vec4f(static_cast<float>(d0_0), static_cast<float>(d0_1), qbe0, 0.0f);
            sc->scratch_q4[cid1] = make_vec4f(static_cast<float>(d1_0), static_cast<float>(d1_1), qbe1, 0.0f);
        }
#endif
    }
#endif

    // Pass 0 + Pass 1b (SMEM Z_pure) + Pass 1a (Active-Tile FP64 Tensor Cores)
    MEGANUTS_HD void prepare_step(
        int tid, int nthreads, const double u[DIM], Shared& sh, Scratch* sc
    ) const {
        if (tid == 0) {
            double th[DIM];
            unconstrained_to_physical(u, th, sh.dth_du, sh.dlj_du, sh.log_det_j);
            compute_global_weights(th, sfrac_mean, sh.gw);
        }
        sh.tile_bits.clear_block(tid, nthreads);
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif

        const Mond3DGlobalWeights<FREE_A0>& gw = sh.gw;
        const double inv_vs = gw.inv_vs;
        const double dm = gw.dm;
        const double la0 = gw.la0;
        const double ae0 = gw.ae0;
        const double aes = gw.aes;
        const int be0 = gw.be0;
        const int ba0 = gw.ba0;

        // Pass 1b (runs BEFORE or alongside Pass 0 — zero dependency on stars!):
        // Cooperatively contract all 455 (an, ae, sig) cells of `z6_T` over global `(u_max, be, ba)` into `sh.z_smem`!
        for (int kas = tid; kas < N_Z_SMEM_3D; kas += nthreads) {
            const double* z_kas = z6_T + static_cast<size_t>(kas) * (N_UMAX_3D * N_BE_3D * N_BA_3D);
            double z0 = 0.0, z_du = 0.0, z_dba = 0.0, z_dbe = 0.0;
            #pragma unroll
            for (int ou = 0; ou < 4; ++ou) {
                const double* z_u = z_kas + static_cast<size_t>(gw.iu4[ou]) * (N_BE_3D * N_BA_3D);
                double u0 = 0.0, u_ba = 0.0, u_be = 0.0;
                #pragma unroll
                for (int oe = 0; oe < 4; ++oe) {
                    const double* z_row = z_u + gw.ibe4[oe] * N_BA_3D;
                    const int k0 = oe * 4;
                    const double v0 = MEGANUTS_LDG(z_row + gw.iba4[0]);
                    const double v1 = MEGANUTS_LDG(z_row + gw.iba4[1]);
                    const double v2 = MEGANUTS_LDG(z_row + gw.iba4[2]);
                    const double v3 = MEGANUTS_LDG(z_row + gw.iba4[3]);
                    u0   += v0 * gw.W16x3[k0][0] + v1 * gw.W16x3[k0 + 1][0] + v2 * gw.W16x3[k0 + 2][0] + v3 * gw.W16x3[k0 + 3][0];
                    u_ba += v0 * gw.W16x3[k0][1] + v1 * gw.W16x3[k0 + 1][1] + v2 * gw.W16x3[k0 + 2][1] + v3 * gw.W16x3[k0 + 3][1];
                    u_be += v0 * gw.W16x3[k0][2] + v1 * gw.W16x3[k0 + 1][2] + v2 * gw.W16x3[k0 + 2][2] + v3 * gw.W16x3[k0 + 3][2];
                }
                const double w_u = gw.wu[ou];
                z0    += u0   * w_u;
                z_du  += u0   * gw.dwu[ou];
                z_dba += u_ba * w_u;
                z_dbe += u_be * w_u;
            }
            sh.z_smem[kas] = make_vec4f(
                static_cast<float>(z0), static_cast<float>(z_du),
                static_cast<float>(z_dba), static_cast<float>(z_dbe)
            );
        }

        // Pass 0: Mark ONLY touched 4x4 `(vp, vt)` tiles across `(an, ae, sig)`
        for (int i = tid; i < n_data; i += nthreads) {
            const double lan_raw = MEGANUTS_LDG(log10_065_an_over_a0_arr + i) + dm;
            const double lan = (lan_raw > -12.0 ? lan_raw : -12.0) - la0;
            const double u_par = MEGANUTS_LDG(vp_arr + i) * inv_vs;
            const double u_perp = MEGANUTS_LDG(vt_arr + i) * inv_vs;
            const double sig_r = MEGANUTS_LDG(si_arr + i) * inv_vs;
            const double lsig = log(sig_r > 1e-4 ? sig_r : 1e-4);
            const double ae_i = ae0 + aes * MEGANUTS_LDG(log_s_k_arr + i);

            const int ian = bspline_smooth_clamped_i_3d(lan, AN0_3D, DAN_3D, N_AN_3D);
            const int ia  = bspline_smooth_clamped_i_3d(ae_i, AE0_3D, DAE_3D, N_AE_3D);
            const int isg = bspline_smooth_clamped_i_3d(lsig, LSIG0_3D, DLSIG_3D, N_SIG_3D);
            const int ip  = bspline_v_i_3d(u_par, 0.5 * DV_3D, DV_3D, NV_3D);
            const int it  = bspline_v_i_3d(u_perp, 0.5 * DV_3D, DV_3D, NV_3D);

            const int k_lo = ian > 0 ? (ian - 1) : 0;
            const int k_hi = (ian + 2) < N_AN_3D ? (ian + 2) : (N_AN_3D - 1);
            const int a_lo = ia > 0 ? (ia - 1) : 0;
            const int a_hi = (ia + 2) < N_AE_3D ? (ia + 2) : (N_AE_3D - 1);
            const int s_lo = isg > 0 ? (isg - 1) : 0;
            const int s_hi = (isg + 2) < N_SIG_3D ? (isg + 2) : (N_SIG_3D - 1);
            const int tp0 = (ip - 1) >> 2, tp1 = (ip + 2) >> 2;
            const int tt0 = (it - 1) >> 2, tt1 = (it + 2) >> 2;

            for (int k = k_lo; k <= k_hi; ++k) {
                const int k_base = k * N_AE_3D;
                for (int a = a_lo; a <= a_hi; ++a) {
                    const int ka_base = (k_base + a) * N_SIG_3D;
                    for (int s = s_lo; s <= s_hi; ++s) {
                        const int kas_base = (ka_base + s) * NT_V3D;
                        for (int tp = tp0; tp <= tp1; ++tp) {
                            const int kasp_base = (kas_base + tp) * NT_V3D;
                            for (int tt = tt0; tt <= tt1; ++tt) {
                                sh.tile_bits.mark(kasp_base + tt);
                            }
                        }
                    }
                }
            }
        }
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif

        // Pass 1a: Pre-contract ONLY marked 4x4 tiles into `sc->scratch_q4`.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
        if (p7_tiled != nullptr) {
            const int warp_id = tid >> 5;
            const int num_warps = nthreads >> 5;
            const int lane_id = tid & 31;
            const int grp = lane_id >> 2;
            const int sub = lane_id & 3;

            const double b_frag0 = (grp < 3) ? gw.W16x3[0 * 4 + sub][grp] : 0.0;
            const double b_frag1 = (grp < 3) ? gw.W16x3[1 * 4 + sub][grp] : 0.0;
            const double b_frag2 = (grp < 3) ? gw.W16x3[2 * 4 + sub][grp] : 0.0;
            const double b_frag3 = (grp < 3) ? gw.W16x3[3 * 4 + sub][grp] : 0.0;

            int prev_tile = -1;
            float cur01[4], cur23[4];
            sh.tile_bits.for_each_active_tile(warp_id, num_warps, [&](int tile_id) {
                if (prev_tile < 0) {
                    load_tiled_4x4_3d(tile_id, be0, ba0, lane_id, p7_tiled, cur01, cur23);
                    prev_tile = tile_id;
                } else {
                    float nxt01[4], nxt23[4];
                    load_tiled_4x4_3d(tile_id, be0, ba0, lane_id, p7_tiled, nxt01, nxt23);
                    compute_store_tiled_4x4_3d(prev_tile, grp, sub, cur01, cur23, b_frag0, b_frag1, b_frag2, b_frag3, sc);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) { cur01[k] = nxt01[k]; cur23[k] = nxt23[k]; }
                    prev_tile = tile_id;
                }
            });
            if (prev_tile >= 0) {
                compute_store_tiled_4x4_3d(prev_tile, grp, sub, cur01, cur23, b_frag0, b_frag1, b_frag2, b_frag3, sc);
            }
            return;
        }
#endif

        auto contract_cell_tiled = [&](int tile_id, int kas, int tp, int tt, int c16) {
            const int dp = c16 >> 2, dt = c16 & 3;
            const size_t cell_id = (static_cast<size_t>(kas) * P_V3D + ((tp << 2) + dp)) * P_V3D + ((tt << 2) + dt);
            const float* base_t = p7_tiled + (static_cast<size_t>(tile_id) * P_BE3D + be0) * (P_BA3D * 16) + ba0 * 16 + c16;
            double q0 = 0.0, q_ba = 0.0, q_be = 0.0;
            #pragma unroll
            for (int oe = 0; oe < 4; ++oe) {
                const int k0 = oe * 4;
                const double v0 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA3D * 16) + 0 * 16));
                const double v1 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA3D * 16) + 1 * 16));
                const double v2 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA3D * 16) + 2 * 16));
                const double v3 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA3D * 16) + 3 * 16));
                q0   += v0 * gw.W16x3[k0][0] + v1 * gw.W16x3[k0 + 1][0] + v2 * gw.W16x3[k0 + 2][0] + v3 * gw.W16x3[k0 + 3][0];
                q_ba += v0 * gw.W16x3[k0][1] + v1 * gw.W16x3[k0 + 1][1] + v2 * gw.W16x3[k0 + 2][1] + v3 * gw.W16x3[k0 + 3][1];
                q_be += v0 * gw.W16x3[k0][2] + v1 * gw.W16x3[k0 + 1][2] + v2 * gw.W16x3[k0 + 2][2] + v3 * gw.W16x3[k0 + 3][2];
            }
            sc->scratch_q4[cell_id] = make_vec4f(static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f);
        };

        auto contract_cell_raw = [&](int kas, int p_idx, int t_idx) {
            const size_t cell_id = (static_cast<size_t>(kas) * P_V3D + p_idx) * P_V3D + t_idx;
            const float* cell = p7_raw_T + cell_id * (N_BE_3D * N_BA_3D);
            double q0 = 0.0, q_ba = 0.0, q_be = 0.0;
            #pragma unroll
            for (int oe = 0; oe < 4; ++oe) {
                const float* row = cell + gw.ibe4[oe] * N_BA_3D;
                const int k0 = oe * 4;
                const double v0 = static_cast<double>(row[gw.iba4[0]]);
                const double v1 = static_cast<double>(row[gw.iba4[1]]);
                const double v2 = static_cast<double>(row[gw.iba4[2]]);
                const double v3 = static_cast<double>(row[gw.iba4[3]]);
                q0   += v0 * gw.W16x3[k0][0] + v1 * gw.W16x3[k0 + 1][0] + v2 * gw.W16x3[k0 + 2][0] + v3 * gw.W16x3[k0 + 3][0];
                q_ba += v0 * gw.W16x3[k0][1] + v1 * gw.W16x3[k0 + 1][1] + v2 * gw.W16x3[k0 + 2][1] + v3 * gw.W16x3[k0 + 3][1];
                q_be += v0 * gw.W16x3[k0][2] + v1 * gw.W16x3[k0 + 1][2] + v2 * gw.W16x3[k0 + 2][2] + v3 * gw.W16x3[k0 + 3][2];
            }
            sc->scratch_q4[cell_id] = make_vec4f(static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f);
        };

#ifdef __CUDA_ARCH__
        const int sub_id = tid >> 4;
        const int num_subs = nthreads >> 4;
        const int c16 = tid & 15;
        const int dp = c16 >> 2, dt = c16 & 3;
        sh.tile_bits.for_each_active_tile(sub_id, num_subs, [&](int tile_id) {
            const int tt = tile_id % NT_V3D;
            const int tmp = tile_id / NT_V3D;
            const int tp = tmp % NT_V3D;
            const int kas = tmp / NT_V3D;
            if (p7_tiled != nullptr) {
                contract_cell_tiled(tile_id, kas, tp, tt, c16);
            } else {
                contract_cell_raw(kas, (tp << 2) + dp, (tt << 2) + dt);
            }
        });
#else
        sh.tile_bits.for_each_active_tile(0, 1, [&](int tile_id) {
            const int tt = tile_id % NT_V3D;
            const int tmp = tile_id / NT_V3D;
            const int tp = tmp % NT_V3D;
            const int kas = tmp / NT_V3D;
            for (int c16 = 0; c16 < 16; ++c16) {
                if (p7_tiled != nullptr) {
                    contract_cell_tiled(tile_id, kas, tp, tt, c16);
                } else {
                    contract_cell_raw(kas, (tp << 2) + (c16 >> 2), (tt << 2) + (c16 & 3));
                }
            }
        });
#endif
    }

    // Pass 2: Zero-spill (`0 B` spill stores/loads!) 5D Cell-Morton sorted 1-Thread-Per-Binary likelihood + gradient
    MEGANUTS_HD void eval_datum(
        int i, const double /*u*/[DIM], const Shared& sh, const Scratch* sc,
        double& ll_acc, double g_u_acc[DIM]
    ) const {
        const Mond3DGlobalWeights<FREE_A0>& gw = sh.gw;
        const double inv_vs = gw.inv_vs;
        const double u_par = MEGANUTS_LDG(vp_arr + i) * inv_vs;
        const double u_perp = MEGANUTS_LDG(vt_arr + i) * inv_vs;
        const double sig_ratio = MEGANUTS_LDG(si_arr + i) * inv_vs;
        const bool sig_gt_floor = (sig_ratio > 1e-4);
        const double log_sig_u = log(sig_gt_floor ? sig_ratio : 1e-4);
        const double log_s_k = MEGANUTS_LDG(log_s_k_arr + i);
        const double ae_i = gw.ae0 + gw.aes * log_s_k;
        const double lan_raw = MEGANUTS_LDG(log10_065_an_over_a0_arr + i) + gw.dm;
        const bool an_gt_floor = (lan_raw > -12.0);
        const double lan = (an_gt_floor ? lan_raw : -12.0) - gw.la0;

        // Compact scalar B-spline states: 3 axes * (1 int + 2 doubles) = 15 regs instead of 60+ regs!
        int ian_base, ia_base, isg_base;
        double t_an, s_an, t_ae, s_ae, t_sg, s_sg;
        bspline_smooth_clamped_state_3d(lan, AN0_3D, DAN_3D, N_AN_3D, ian_base, t_an, s_an);
        bspline_smooth_clamped_state_3d(ae_i, AE0_3D, DAE_3D, N_AE_3D, ia_base, t_ae, s_ae);
        bspline_smooth_clamped_state_3d(log_sig_u, LSIG0_3D, DLSIG_3D, N_SIG_3D, isg_base, t_sg, s_sg);

        // 1. Scoped zero-spill 5D Pure lookup from L1/L2 scratch_q4
        double p_u_raw = 0.0, gp_lan = 0.0, gp_ae = 0.0, gp_sig = 0.0, gp_vsc_uv = 0.0, gp_ba = 0.0, gp_be = 0.0;
        {
            int ip, it;
            double t_p, s_p, wt[4], dwt[4];
            bspline_v_state_3d(u_par, 0.5 * DV_3D, DV_3D, NV_3D, ip, t_p, s_p);
            bspline_v_3d(u_perp, 0.5 * DV_3D, DV_3D, NV_3D, it, wt, dwt);

            double gp_up = 0.0, gp_ut = 0.0;
            for (int ok = 0; ok < 4; ++ok) {
                const int ik = clamp_knot(ian_base + ok - 1, N_AN_3D);
                double wk_v, dwk_v;
                bspline_tap_w_dw(ok, t_an, s_an, wk_v, dwk_v);
                const int k_base = ik * N_AE_3D;
                for (int oa = 0; oa < 4; ++oa) {
                    const int ia = clamp_knot(ia_base + oa - 1, N_AE_3D);
                    double wa_v, dwa_v;
                    bspline_tap_w_dw(oa, t_ae, s_ae, wa_v, dwa_v);
                    const double w_ka = wk_v * wa_v;
                    const double dwk_a = dwk_v * wa_v;
                    const double wk_da = wk_v * dwa_v;
                    const int ka_base = (k_base + ia) * N_SIG_3D;
                    for (int os = 0; os < 4; ++os) {
                        const int isg = clamp_knot(isg_base + os - 1, N_SIG_3D);
                        double ws_v, dws_v;
                        bspline_tap_w_dw(os, t_sg, s_sg, ws_v, dws_v);

                        double s_val = 0.0, s_up = 0.0, s_ut = 0.0, s_ba = 0.0, s_be = 0.0;
                        const size_t base_kas = static_cast<size_t>(ka_base + isg) * P_V3D;
                        #pragma unroll
                        for (int op = 0; op < 4; ++op) {
                            const Vec4f* row_q = sc->scratch_q4 + (base_kas + (ip - 1 + op)) * P_V3D + (it - 1);
                            const Vec4f q0 = row_q[0];
                            const Vec4f q1 = row_q[1];
                            const Vec4f q2 = row_q[2];
                            const Vec4f q3 = row_q[3];

                            const double t_val = static_cast<double>(q0.x) * wt[0]  + static_cast<double>(q1.x) * wt[1]  + static_cast<double>(q2.x) * wt[2]  + static_cast<double>(q3.x) * wt[3];
                            const double t_ut  = static_cast<double>(q0.x) * dwt[0] + static_cast<double>(q1.x) * dwt[1] + static_cast<double>(q2.x) * dwt[2] + static_cast<double>(q3.x) * dwt[3];
                            const double t_ba  = static_cast<double>(q0.y) * wt[0]  + static_cast<double>(q1.y) * wt[1]  + static_cast<double>(q2.y) * wt[2]  + static_cast<double>(q3.y) * wt[3];
                            const double t_be  = static_cast<double>(q0.z) * wt[0]  + static_cast<double>(q1.z) * wt[1]  + static_cast<double>(q2.z) * wt[2]  + static_cast<double>(q3.z) * wt[3];

                            double wp_v, dwp_v;
                            bspline_tap_w_dw(op, t_p, s_p, wp_v, dwp_v);
                            s_val += t_val * wp_v;
                            s_up  += t_val * dwp_v;
                            s_ut  += t_ut  * wp_v;
                            s_ba  += t_ba  * wp_v;
                            s_be  += t_be  * wp_v;
                        }
                        const double w_kas = w_ka * ws_v;
                        p_u_raw += s_val * w_kas;
                        gp_lan  += s_val * (dwk_a * ws_v);
                        gp_ae   += s_val * (wk_da * ws_v);
                        gp_sig  += s_val * (w_ka * dws_v);
                        gp_up   += s_up  * w_kas;
                        gp_ut   += s_ut  * w_kas;
                        gp_ba   += s_ba  * w_kas;
                        gp_be   += s_be  * w_kas;
                    }
                }
            }
            gp_vsc_uv = (gp_up * u_par + gp_ut * u_perp) * inv_vs;
        }

        // 2. All-SMEM zero-spill 3D Z_pure lookup (`64` SMEM taps, ZERO global/L2 traffic!)
        double z_raw = 0.0, gz_lan = 0.0, gz_ae = 0.0, gz_sig = 0.0, gz_um_vsc = 0.0, gz_ba = 0.0, gz_be = 0.0;
        {
            double gz_um = 0.0;
            for (int ok = 0; ok < 4; ++ok) {
                const int ik = clamp_knot(ian_base + ok - 1, N_AN_3D);
                double wk_v, dwk_v;
                bspline_tap_w_dw(ok, t_an, s_an, wk_v, dwk_v);
                const int k_base = ik * N_AE_3D;
                for (int oa = 0; oa < 4; ++oa) {
                    const int ia = clamp_knot(ia_base + oa - 1, N_AE_3D);
                    double wa_v, dwa_v;
                    bspline_tap_w_dw(oa, t_ae, s_ae, wa_v, dwa_v);
                    const double w_ka = wk_v * wa_v;
                    const double dwk_a = dwk_v * wa_v;
                    const double wk_da = wk_v * dwa_v;
                    const int ka_base = (k_base + ia) * N_SIG_3D;
                    #pragma unroll
                    for (int os = 0; os < 4; ++os) {
                        const Vec4f zv = sh.z_smem[ka_base + clamp_knot(isg_base + os - 1, N_SIG_3D)];
                        double ws_v, dws_v;
                        bspline_tap_w_dw(os, t_sg, s_sg, ws_v, dws_v);
                        const double w_kas = w_ka * ws_v;
                        const double z0 = static_cast<double>(zv.x);
                        z_raw  += z0 * w_kas;
                        gz_lan += z0 * (dwk_a * ws_v);
                        gz_ae  += z0 * (wk_da * ws_v);
                        gz_sig += z0 * (w_ka * dws_v);
                        gz_um  += static_cast<double>(zv.y) * w_kas;
                        gz_ba  += static_cast<double>(zv.z) * w_kas;
                        gz_be  += static_cast<double>(zv.w) * w_kas;
                    }
                }
            }
            gz_um_vsc = gz_um * (gw.u_max * inv_vs);
        }

        // 3. Coalesced SoA Symmetric Triple lookup (4 loads for fixed theory, 16 loads for free a0)
        double pt_raw = 0.0, gpt_ag = 0.0, gpt_ae = 0.0;
        double zt_raw = 0.0, gzt_ag = 0.0, gzt_ae = 0.0;
        {
            int ia_t;
            double wat[4], dwat[4];
            meganuts::bspline_weights_derivs(ae_i, AE0_TRIP, DAE_TRIP, N_AE_TRIP, ia_t, wat, dwat);
            const size_t stride_n = static_cast<size_t>(n_data);
            if constexpr (!FREE_A0) {
                #pragma unroll
                for (int oat = 0; oat < 4; ++oat) {
                    const PairD2 pz = load_pair_d2(pt_zt_1d_soa + static_cast<size_t>(ia_t - 1 + oat) * stride_n + i);
                    pt_raw += pz.x * wat[oat];
                    gpt_ae += pz.x * dwat[oat];
                    zt_raw += pz.y * wat[oat];
                    gzt_ae += pz.y * dwat[oat];
                }
            } else {
                #pragma unroll
                for (int og = 0; og < 4; ++og) {
                    const size_t g_off = static_cast<size_t>(gw.ig - 1 + og) * P_AE_T + (ia_t - 1);
                    double tp = 0.0, tpa = 0.0, tz = 0.0, tza = 0.0;
                    #pragma unroll
                    for (int oat = 0; oat < 4; ++oat) {
                        const PairD2 pz = load_pair_d2(pt_zt_2d_soa + (g_off + oat) * stride_n + i);
                        tp  += pz.x * wat[oat];
                        tpa += pz.x * dwat[oat];
                        tz  += pz.y * wat[oat];
                        tza += pz.y * dwat[oat];
                    }
                    pt_raw += tp  * gw.w_ag[og];
                    gpt_ag += tp  * gw.dw_ag[og];
                    gpt_ae += tpa * gw.w_ag[og];
                    zt_raw += tz  * gw.w_ag[og];
                    gzt_ag += tz  * gw.dw_ag[og];
                    gzt_ae += tza * gw.w_ag[og];
                }
            }
        }

        // 4. Exact FP64 Mixture Chain Rule matching `models.py` lines 292-305
        const double pb = MEGANUTS_LDG(pb_arr + i);
        const int cid = MEGANUTS_LDG(cid_arr + i);
        const double sf_ratio = MEGANUTS_LDG(surv_frac + cid) / gw.sfrac_mean;

        const bool pu_ok = (p_u_raw > 1e-12);
        const double p_u = pu_ok ? p_u_raw : 1e-12;
        const double p_pure_raw = p_u * gw.inv_vs2;
        const bool pp_ok = (p_pure_raw > 1e-12);
        const double p_pure = pp_ok ? p_pure_raw : 1e-12;

        const bool zp_ok = (z_raw > 1e-4 && z_raw < 1.0);
        const double z_pure = z_raw < 1e-4 ? 1e-4 : (z_raw > 1.0 ? 1.0 : z_raw);
        const bool pt_ok = (pt_raw > 1e-12);
        const double p_trip = pt_ok ? pt_raw : 1e-12;
        const bool zt_ok = (zt_raw > 0.05 && zt_raw < 1.0);
        const double z_trip = zt_raw < 0.05 ? 0.05 : (zt_raw > 1.0 ? 1.0 : zt_raw);

        const double ftr_raw_i = gw.ftr * sf_ratio;
        const bool ftr_ok = (ftr_raw_i > 1e-6 && ftr_raw_i < 0.85);
        const double f_tr_i = ftr_raw_i < 1e-6 ? 1e-6 : (ftr_raw_i > 0.85 ? 0.85 : ftr_raw_i);
        const double pbg_raw_i = pb * gw.fbg;
        const bool pbg_ok = (pbg_raw_i > 0.0 && pbg_raw_i < 0.60);
        const double p_bg_i = pbg_raw_i < 0.0 ? 0.0 : (pbg_raw_i > 0.60 ? 0.60 : pbg_raw_i);

        const double p_wb_unnorm = (1.0 - f_tr_i) * p_pure + f_tr_i * p_trip;
        const double z_wb_raw = (1.0 - f_tr_i) * z_pure + f_tr_i * z_trip;
        const bool zwb_ok = (z_wb_raw > 1e-6);
        const double z_wb = zwb_ok ? z_wb_raw : 1e-6;
        const double p_wb = p_wb_unnorm / z_wb;
        const double p_tot_raw = (1.0 - p_bg_i) * p_wb + p_bg_i * P_BG_CONST;
        const bool ptot_ok = (p_tot_raw > 1e-30);
        const double p_tot = ptot_ok ? p_tot_raw : 1e-30;
        ll_acc += log(p_tot);

        const double d_ptot = ptot_ok ? (1.0 / p_tot) : 0.0;
        const double d_pwb = d_ptot * (1.0 - p_bg_i);
        const double d_pbgi = d_ptot * (P_BG_CONST - p_wb);
        const double d_pwb_un = d_pwb / z_wb;
        const double d_zwb = zwb_ok ? (-d_pwb * p_wb / z_wb) : 0.0;

        const double d_ppure = d_pwb_un * (1.0 - f_tr_i);
        const double d_ptrip = d_pwb_un * f_tr_i;
        const double d_zpure = d_zwb * (1.0 - f_tr_i);
        const double d_ztrip = d_zwb * f_tr_i;
        const double d_ftri  = d_pwb_un * (p_trip - p_pure) + d_zwb * (z_trip - z_pure);

        const double d_pu = (pp_ok && pu_ok) ? (d_ppure * gw.inv_vs2) : 0.0;
        const double d_vsc_jac = pp_ok ? (-2.0 * d_ppure * p_pure_raw * inv_vs) : 0.0;
        const double d_zraw = zp_ok ? d_zpure : 0.0;
        const double d_ptraw = pt_ok ? d_ptrip : 0.0;
        const double d_ztraw = zt_ok ? d_ztrip : 0.0;

        const double d_lsig = d_pu * gp_sig + d_zraw * gz_sig;
        const double d_vsc = d_vsc_jac
                           - d_pu * gp_vsc_uv
                           - (sig_gt_floor ? (d_lsig * inv_vs) : 0.0)
                           - d_zraw * gz_um_vsc;
        const double d_lan = d_pu * gp_lan + d_zraw * gz_lan;
        const double d_ae = d_pu * gp_ae + d_zraw * gz_ae + d_ptraw * gpt_ae + d_ztraw * gzt_ae;

        if constexpr (FREE_A0) {
            g_u_acc[0] += (-d_lan + (d_ptraw * gpt_ag + d_ztraw * gzt_ag) * gw.dag_dla0) * sh.dth_du[0];
        }
        g_u_acc[OFF + 0] += d_ae * sh.dth_du[OFF + 0];
        g_u_acc[OFF + 1] += (d_ae * log_s_k) * sh.dth_du[OFF + 1];
        g_u_acc[OFF + 2] += (d_pu * gp_be + d_zraw * gz_be) * sh.dth_du[OFF + 2];
        g_u_acc[OFF + 3] += (d_vsc * gw.dvsc_ddm + (an_gt_floor ? d_lan : 0.0)) * sh.dth_du[OFF + 3];
        g_u_acc[OFF + 4] += (ftr_ok ? (d_ftri * sf_ratio) : 0.0) * sh.dth_du[OFF + 4];
        g_u_acc[OFF + 5] += (pbg_ok ? (d_pbgi * pb) : 0.0) * sh.dth_du[OFF + 5];
        g_u_acc[OFF + 6] += (d_pu * gp_ba + d_zraw * gz_ba) * sh.dth_du[OFF + 6];
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        double th[DIM], dth_du[DIM], dlj_du[DIM], log_det_j = 0.0;
        unconstrained_to_physical(u, th, dth_du, dlj_du, log_det_j);

        const double ae0 = th[OFF + 0], aes = th[OFF + 1], be = th[OFF + 2], dm = th[OFF + 3];
        const double ftr = th[OFF + 4], fbg = th[OFF + 5], ba = th[OFF + 6];
        const double ftr_c = ftr < 1e-12 ? 1e-12 : (ftr > 1.0 - 1e-12 ? 1.0 - 1e-12 : ftr);

        lp = total_prior_log_norm + log_det_j;
        if constexpr (FREE_A0) {
            const double la0 = th[0];
            lp -= 0.5 * (la0 + 0.3) * (la0 + 0.3);
        }
        lp -= 0.5 * ((ae0 - 1.2) / 0.7) * ((ae0 - 1.2) / 0.7);
        lp -= 0.5 * aes * aes;
        lp -= 0.5 * (be / 0.35) * (be / 0.35);
        lp -= 0.5 * (dm / 0.04) * (dm / 0.04);
        lp += 0.2 * log(ftr_c) + 5.0 * log(1.0 - ftr_c);
        lp -= 0.5 * ((fbg - 1.5) / 1.2) * ((fbg - 1.5) / 1.2);
        lp -= 0.5 * ((ba - 1.55) / 0.20) * ((ba - 1.55) / 0.20);

        double g_th[DIM];
        if constexpr (FREE_A0) {
            g_th[0] = -(th[0] + 0.3);
        }
        g_th[OFF + 0] = -(ae0 - 1.2) / 0.49;
        g_th[OFF + 1] = -aes;
        g_th[OFF + 2] = -be / 0.1225;
        g_th[OFF + 3] = -dm / 0.0016;
        g_th[OFF + 4] = (ftr > 1e-12 && ftr < 1.0 - 1e-12) ? (0.2 / ftr_c - 5.0 / (1.0 - ftr_c)) : 0.0;
        g_th[OFF + 5] = -(fbg - 1.5) / 1.44;
        g_th[OFF + 6] = -(ba - 1.55) / 0.04;

        for (int j = 0; j < DIM; ++j) {
            g_u[j] = g_th[j] * dth_du[j] + dlj_du[j];
        }
    }

    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        double d1[DIM], d2[DIM], lj = 0.0;
        unconstrained_to_physical(u, dst, d1, d2, lj);
    }
};

}  // namespace gaia_dr4_wb
