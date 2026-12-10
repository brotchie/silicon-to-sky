#pragma once
// Gaia DR4 Wide-Binary v1.1 Exact 6D B-Spline + 5D Z_pure + 2D Symmetric Triple Model
// built directly on top of `<meganuts/meganuts.cuh>`.
//
// Implements the silicon-proven V5.5 NCU-Guided Tile-Major Pipelined FP64 Tensor-Core architecture:
//   - Host sorts pairs in 4D Cell-Morton order via `meganuts.cell_morton_perm` (< 1 ms CPU),
//     precomputes `log10(0.65 * a_N)` and `log10(s_AU) - 3` in pure SoA (`0` runtime `log10`),
//     transposes `pp6` into tile-major `pp6_tiled[TOTAL_TILES, 11, 9, 16]` (`625 MiB` vs `874 MiB`,
//     exact `128 B` coalesced warp loads -> `3.0x` fewer Pass-1a global sectors!), and transposes
//     `(pt_sym, zt_sym)` into `[11, 9, n_data]` `double2` SoA (`100%` `32/32 B` warp coalescing).
//   - `BlockThreads = 384` (`12` warps/SM = `3.0` warps/scheduler, `+50%` occupancy at `168` regs).
//   - `prepare_step` (Pass 0 + Pass 1):
//       * Clears `meganuts::ActiveTileBitmap<103428>` (12.9 KB SMEM).
//       * Pass 0: marks only the ~3.5-5.5% active 4x4 (vp, vt) tiles AND tracks exact `[a_min..a_max]
//         x [s_min..s_max]` bounding box via warp shuffle.
//       * Pass 1b: 4-lane 32B full-sector coalesced FP64 contraction of ONLY active `(a, s)` rows of
//         5D `Z_pure` (~2,200 vs 10,404 cells = `4.7x` less work, `4 MB` L2 footprint).
//       * Pass 1a: on Ampere/Hopper (`sm_80` / `sm_90`), 2-tile software-pipelined pure-register IEEE
//         FP64 Tensor Cores (`mma.sync.aligned.m8n8k4.row.col.f64`, `MLP = 16`) with pure-register
//         `__shfl_sync` transpose from coalesced `128 B` `pp6_tiled` loads (`0 B` extra SMEM),
//         falling back cleanly to coalesced scalar FP64 on `sm_89` (L4) and C++17 CPU.
//   - `eval_datum` (Pass 2):
//       * 1-thread-per-binary stencil using `meganuts::bspline_pick4` scalar-register predication
//         (`SEL`), non-overlapping lexical live ranges, and `MLP = 16` unrolled `64 B` row loads.

#include <meganuts/meganuts.cuh>

namespace gaia_dr4_wb {

// Portable 16-byte-aligned 4-element and 2-element vectors (uses CUDA native float4/double4/double2 on GPU)
#ifdef __CUDACC__
using Vec4f = float4;
using Vec4d = double4;
using PairD2 = double2;
MEGANUTS_HD Vec4f make_vec4f(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
MEGANUTS_HD Vec4d make_vec4d(double x, double y, double z, double w) { return make_double4(x, y, z, w); }
MEGANUTS_HD PairD2 load_pair_d2(const PairD2* p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}
#else
struct alignas(16) Vec4f { float x, y, z, w; };
struct alignas(16) Vec4d { double x, y, z, w; };
struct alignas(16) PairD2 { double x, y; };
inline Vec4f make_vec4f(float x, float y, float z, float w) { return Vec4f{x, y, z, w}; }
inline Vec4d make_vec4d(double x, double y, double z, double w) { return Vec4d{x, y, z, w}; }
inline PairD2 load_pair_d2(const PairD2* p) { return *p; }
#endif

// Exact v1.1 grid constants matching `gaia_dr4_wb.likelihood.grid_bspline`
static constexpr int WB_DIM = 8;
static constexpr double V_MAX_GRID = 3.2;
static constexpr int NV_PURE = 100;
static constexpr double DV_PURE = V_MAX_GRID / NV_PURE;  // 0.032

static constexpr int N_AE_PURE = 13;
static constexpr double AE0_PURE = -0.7;
static constexpr double DAE_PURE = 0.30;

static constexpr int N_BA_PURE = 5;
static constexpr double BA0_PURE = 0.7;
static constexpr double DBA_PURE = 0.45;

static constexpr int N_BE_PURE = 7;
static constexpr double BE0_PURE = -0.60;
static constexpr double DBE_PURE = 0.20;

static constexpr int N_SIG_PURE = 5;
static constexpr double LSIG0_PURE = -5.521460917862246;    // log(0.004)
static constexpr double DLSIG_PURE = 0.9222198635785399;    // log(40.0) / 4.0

static constexpr int N_UMAX_Z = 64;
static constexpr double UMAX0_Z = 0.15;
static constexpr double DUMAX_Z = 0.05;

static constexpr int N_AG_TRIP = 7;
static constexpr double AG0_TRIP = -0.5;
static constexpr double DAG_TRIP = 0.5;

static constexpr int N_AE_TRIP = 5;
static constexpr double AE0_TRIP = -0.4;
static constexpr double DAE_TRIP = 0.8;

// Padded strides for B-spline tables (+2 boundary knots per side)
static constexpr int P_AE = N_AE_PURE + 4;      // 17
static constexpr int P_SIG = N_SIG_PURE + 4;    // 9
static constexpr int P_V = NV_PURE + 4;         // 104
static constexpr int P_BE = N_BE_PURE + 4;      // 11
static constexpr int P_BA = N_BA_PURE + 4;      // 9
static constexpr int P_BA_PAD = 12;             // padded 9 -> 12 (3 x float4)
static constexpr int P_UMAX = N_UMAX_Z + 4;     // 68
static constexpr int P_AG_T = N_AG_TRIP + 4;    // 11
static constexpr int P_AE_T = N_AE_TRIP + 4;    // 9

// Active 4x4 (ip, it) tile geometry for runtime sparse pre-contraction
static constexpr int NT_V = P_V / 4;                                          // 26
static constexpr int TOTAL_TILES = P_AE * P_SIG * NT_V * NT_V;                // 103,428
static constexpr size_t SCRATCH_Q_CELLS = static_cast<size_t>(P_AE) * P_SIG * P_V * P_V;  // 1,654,848
static constexpr int SCRATCH_Z_CELLS = P_AE * P_SIG * P_UMAX;                 // 10,404

// QUMOND 4096-point log10(a_N) LUT constants
static constexpr int QLUT_N = 4096;
static constexpr double QLUT_LO = -15.0;
static constexpr double QLUT_HI = -4.0;
static constexpr double QLUT_DX = (QLUT_HI - QLUT_LO) / (QLUT_N - 1);

static constexpr double VT_MAX = 2.5;
static constexpr double P_BG_CONST = 4.0 / (meganuts::PI * VT_MAX * VT_MAX);

// Global scalar weights precomputed once per leapfrog step by thread 0
struct GlobalScalarWeights {
    int ibe, iba, ig;
    double W16x3[16][3];  // [oe*4 + ob] -> (w_be*w_ba, w_be*dw_ba, dw_be*w_ba)
    double w_ag[4], dw_ag[4];
    double m_fac, v_m_fac, sfrac_mean;
    double th[WB_DIM];
};

MEGANUTS_HD void qumond_lut_eval(
    double log_an, const double* __restrict__ g_lut, double& g_q, double& dg_dlogan
) {
    if (log_an <= QLUT_LO) {
        g_q = MEGANUTS_LDG(g_lut);
        dg_dlogan = 0.0;
        return;
    }
    if (log_an >= QLUT_HI) {
        g_q = MEGANUTS_LDG(g_lut + (QLUT_N - 1));
        dg_dlogan = 0.0;
        return;
    }
    double f = (log_an - QLUT_LO) / QLUT_DX;
    int idx = static_cast<int>(floor(f));
    if (idx >= QLUT_N - 1) idx = QLUT_N - 2;
    double t = f - static_cast<double>(idx);
    double g0 = MEGANUTS_LDG(g_lut + idx);
    double g1 = MEGANUTS_LDG(g_lut + idx + 1);
    g_q = g0 + t * (g1 - g0);
    dg_dlogan = (g1 - g0) / QLUT_DX;
}

MEGANUTS_HD void unconstrained_to_physical(
    const double u[WB_DIM],
    double th[WB_DIM],
    double dth_du[WB_DIM],
    double dlj_du[WB_DIM],
    double& log_det_j
) {
    log_det_j = 0.0;
    meganuts::biject_box(u[0], -0.45, 2.40, th[0], dth_du[0], dlj_du[0], log_det_j);
    meganuts::biject_box(u[1], -0.65, 2.85, th[1], dth_du[1], dlj_du[1], log_det_j);
    th[2] = u[2]; dth_du[2] = 1.0; dlj_du[2] = 0.0;
    meganuts::biject_box(u[3], -0.58, 0.58, th[3], dth_du[3], dlj_du[3], log_det_j);
    th[4] = u[4]; dth_du[4] = 1.0; dlj_du[4] = 0.0;
    meganuts::biject_box(u[5],  0.00, 1.00, th[5], dth_du[5], dlj_du[5], log_det_j);
    meganuts::biject_box(u[6],  0.10, 6.00, th[6], dth_du[6], dlj_du[6], log_det_j);
    meganuts::biject_box(u[7],  0.75, 2.45, th[7], dth_du[7], dlj_du[7], log_det_j);
}

MEGANUTS_HD void compute_global_scalar_weights(
    const double th[WB_DIM], double sfrac_mean, GlobalScalarWeights& gw
) {
    meganuts::copy_vec<WB_DIM>(th, gw.th);
    gw.sfrac_mean = sfrac_mean;
    gw.m_fac = pow(10.0, th[4]);
    gw.v_m_fac = sqrt(gw.m_fac);

    double w_be[4], dw_be[4], w_ba[4], dw_ba[4];
    meganuts::bspline_weights_derivs(th[3], BE0_PURE, DBE_PURE, N_BE_PURE, gw.ibe, w_be, dw_be);
    meganuts::bspline_weights_derivs(th[7], BA0_PURE, DBA_PURE, N_BA_PURE, gw.iba, w_ba, dw_ba);
    meganuts::bspline_weights_derivs(th[0], AG0_TRIP, DAG_TRIP, N_AG_TRIP, gw.ig, gw.w_ag, gw.dw_ag);

    for (int oe = 0; oe < 4; ++oe) {
        for (int ob = 0; ob < 4; ++ob) {
            int k = oe * 4 + ob;
            gw.W16x3[k][0] = w_be[oe] * w_ba[ob];
            gw.W16x3[k][1] = w_be[oe] * dw_ba[ob];
            gw.W16x3[k][2] = dw_be[oe] * w_ba[ob];
        }
    }
}

MEGANUTS_HD void load_ba4(
    const Vec4f* __restrict__ row4, int ba0, float& v0, float& v1, float& v2, float& v3
) {
#ifdef __CUDA_ARCH__
    meganuts::load_4_aligned_ro(row4, ba0, v0, v1, v2, v3);
#else
    const float* raw = reinterpret_cast<const float*>(row4) + ba0;
    v0 = raw[0]; v1 = raw[1]; v2 = raw[2]; v3 = raw[3];
#endif
}

// ---------------------------------------------------------------------------
// GaiaWbV3Model: Plug-In `meganuts` Model Implementing V5.5 Tile-Major Pipelined Pre-Contraction
// ---------------------------------------------------------------------------
struct GaiaWbV3Model : meganuts::ModelDefaults<WB_DIM, /*BlockThreads=*/384, /*MaxTreeDepth=*/8> {
    struct Shared {
        GlobalScalarWeights gw;
        double dth_du[WB_DIM];
        double dlj_du[WB_DIM];
        double log_det_j;
        int a_min_step, a_max_step, s_min_step, s_max_step;
        meganuts::ActiveTileBitmap<TOTAL_TILES> tile_bits;
    };

    struct Scratch {
        Vec4f scratch_q4[SCRATCH_Q_CELLS];  // 26.48 MB (only ~0.93 MB active tiles touched)
        Vec4f scratch_z4[SCRATCH_Z_CELLS];  // 166.5 KB compact float4 Z_pure (active-row contracted)
    };

    int n_data;
    double total_prior_log_norm;
    double sfrac_mean;

    // Morton-sorted Structure-of-Arrays per-binary inputs [n_data]
    const double* vp_arr;
    const double* vt_arr;
    const double* si_arr;
    const double* log10_065_an_arr;  // Host-precomputed log10(max(0.65 * a_N, 1e-30))
    const double* log_s_k_arr;       // Host-precomputed log10(max(s_AU, 10.0)) - 3.0
    const double* pb_arr;
    const int32_t* cid_arr;

    // Lookup tables
    const Vec4f* pp6_pad12_f4;          // [17, 9, 104, 104, 11, 3] Vec4f (CPU/legacy fallback when pp6_tiled == nullptr)
    const float* pp6_tiled;             // [TOTAL_TILES, 11, 9, 16] float (`128 B` coalesced warp loads, 625 MiB!)
    const double* zp5_T;                // [17, 9, 68, 11, 9] FP64
    const double* pt_sym;               // [n_data, 11, 9] FP64 (fallback)
    const double* zt_sym;               // [n_data, 11, 9] FP64 (fallback)
    const PairD2* pt_zt_interleaved;    // [n_data, 11, 9] double2 (fallback when pt_zt_soa_d2 == nullptr)
    const PairD2* pt_zt_soa_d2;         // [11, 9, n_data] 16B double2 SoA (`100%` `32/32 B` coalesced!)
    const double* surv_frac;            // [16] FP64
    const double* g_lut;                // [4096] FP64

#ifdef __CUDACC__
    static __device__ __forceinline__ void load_tiled_4x4(
        int tile_id, int be0, int ba0, int lane_id,
        const float* __restrict__ pp6_tiled_ptr,
        float v01[4], float v23[4]
    ) {
        const float* p = pp6_tiled_ptr
            + (static_cast<size_t>(tile_id) * P_BE + be0) * (P_BA * 16)
            + ba0 * 16 + lane_id;
        v01[0] = __ldg(p + 0 * (P_BA * 16));
        v23[0] = __ldg(p + 0 * (P_BA * 16) + 32);
        v01[1] = __ldg(p + 1 * (P_BA * 16));
        v23[1] = __ldg(p + 1 * (P_BA * 16) + 32);
        v01[2] = __ldg(p + 2 * (P_BA * 16));
        v23[2] = __ldg(p + 2 * (P_BA * 16) + 32);
        v01[3] = __ldg(p + 3 * (P_BA * 16));
        v23[3] = __ldg(p + 3 * (P_BA * 16) + 32);
    }

    static __device__ __forceinline__ void compute_store_tiled_4x4(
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
            int tt = tile_id % NT_V;
            int tmp = tile_id / NT_V;
            int tp = tmp % NT_V;
            tmp /= NT_V;
            int s_idx = tmp % P_SIG;
            int a_idx = tmp / P_SIG;
            const size_t as_base = (static_cast<size_t>(a_idx) * P_SIG + s_idx) * P_V;
            const int dp0 = grp >> 2, dt0 = grp & 3;
            const int dp1 = (8 + grp) >> 2, dt1 = (8 + grp) & 3;
            const size_t cid0 = (as_base + (tp << 2) + dp0) * P_V + (tt << 2) + dt0;
            const size_t cid1 = (as_base + (tp << 2) + dp1) * P_V + (tt << 2) + dt1;
            sc->scratch_q4[cid0] = make_vec4f(static_cast<float>(d0_0), static_cast<float>(d0_1), qbe0, 0.0f);
            sc->scratch_q4[cid1] = make_vec4f(static_cast<float>(d1_0), static_cast<float>(d1_1), qbe1, 0.0f);
        }
#endif
    }
#endif

    // Pass 0 + Pass 1: Executed once per leapfrog step before `eval_datum`
    MEGANUTS_HD void prepare_step(
        int tid, int nthreads, const double u[DIM], Shared& sh, Scratch* sc
    ) const {
        if (tid == 0) {
            double th[DIM];
            unconstrained_to_physical(u, th, sh.dth_du, sh.dlj_du, sh.log_det_j);
            compute_global_scalar_weights(th, sfrac_mean, sh.gw);
            sh.a_min_step = 99;
            sh.a_max_step = 0;
            sh.s_min_step = 99;
            sh.s_max_step = 0;
        }
        sh.tile_bits.clear_block(tid, nthreads);
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif

        const GlobalScalarWeights& gw = sh.gw;
        const double ag = gw.th[0], ae0 = gw.th[1], aes = gw.th[2], dm = gw.th[4];
        const double v_m_fac = gw.v_m_fac;
        const int be0 = gw.ibe - 1;
        const int ba0 = gw.iba - 1;

        // Pass 0: Mark active 4x4 (ip, it) tiles + track exact active (a, s) bounding box for Z_pure
        auto idx_p2 = [](double x, double x0, double dx, int nk) -> int {
            double raw = (x - x0) / dx;
            double hi = static_cast<double>(nk - 1) - 1e-7;
            double f = raw < 0.0 ? 0.0 : (raw > hi ? hi : raw);
            return static_cast<int>(floor(f)) + 2;
        };

        int amin_t = 99, amax_t = 0, smin_t = 99, smax_t = 0;
        for (int i = tid; i < n_data; i += nthreads) {
            double log_an_raw = MEGANUTS_LDG(log10_065_an_arr + i) + dm;
            double g_q, dg;
            qumond_lut_eval(log_an_raw > -15.0 ? log_an_raw : -15.0, g_lut, g_q, dg);
            double g_eff = 1.0 + ag * (g_q - 1.0);
            double v_sc = sqrt(g_eff > 0.25 ? g_eff : 0.25) * v_m_fac;
            double inv_vs = 1.0 / (v_sc > 0.25 ? v_sc : 0.25);

            double u_par = MEGANUTS_LDG(vp_arr + i) * inv_vs;
            double u_perp = MEGANUTS_LDG(vt_arr + i) * inv_vs;
            double sig_r = MEGANUTS_LDG(si_arr + i) * inv_vs;
            double lsig = log(sig_r > 1e-4 ? sig_r : 1e-4);
            double ae_i = ae0 + aes * MEGANUTS_LDG(log_s_k_arr + i);

            int ia  = idx_p2(ae_i, AE0_PURE, DAE_PURE, N_AE_PURE);
            int isg = idx_p2(lsig, LSIG0_PURE, DLSIG_PURE, N_SIG_PURE);
            int ip  = idx_p2(u_par, 0.5 * DV_PURE, DV_PURE, NV_PURE);
            int it  = idx_p2(u_perp, 0.5 * DV_PURE, DV_PURE, NV_PURE);

            if (ia  < amin_t) amin_t = ia;
            if (ia  > amax_t) amax_t = ia;
            if (isg < smin_t) smin_t = isg;
            if (isg > smax_t) smax_t = isg;

            int tp0 = (ip - 1) >> 2, tp1 = (ip + 2) >> 2;
            int tt0 = (it - 1) >> 2, tt1 = (it + 2) >> 2;
            for (int oa = -1; oa <= 2; ++oa) {
                int a_base = (ia + oa) * P_SIG;
                for (int os = -1; os <= 2; ++os) {
                    int as_base = (a_base + (isg + os)) * NT_V;
                    for (int tp = tp0; tp <= tp1; ++tp) {
                        int asp_base = (as_base + tp) * NT_V;
                        for (int tt = tt0; tt <= tt1; ++tt) {
                            sh.tile_bits.mark(asp_base + tt);
                        }
                    }
                }
            }
        }
#ifdef __CUDA_ARCH__
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int o_amin = __shfl_xor_sync(0xffffffffU, amin_t, off);
            int o_amax = __shfl_xor_sync(0xffffffffU, amax_t, off);
            int o_smin = __shfl_xor_sync(0xffffffffU, smin_t, off);
            int o_smax = __shfl_xor_sync(0xffffffffU, smax_t, off);
            if (o_amin < amin_t) amin_t = o_amin;
            if (o_amax > amax_t) amax_t = o_amax;
            if (o_smin < smin_t) smin_t = o_smin;
            if (o_smax > smax_t) smax_t = o_smax;
        }
        if ((tid & 31) == 0 && amin_t <= amax_t) {
            atomicMin(&sh.a_min_step, amin_t);
            atomicMax(&sh.a_max_step, amax_t);
            atomicMin(&sh.s_min_step, smin_t);
            atomicMax(&sh.s_max_step, smax_t);
        }
        __syncthreads();
#else
        sh.a_min_step = amin_t; sh.a_max_step = amax_t;
        sh.s_min_step = smin_t; sh.s_max_step = smax_t;
#endif

        // Pass 1b: Active-row-only 5D Z_pure FP64 contraction (`~2,200` vs `10,404` cells, 4-lane 32B coalesced!)
        // No barrier needed between Pass 1b and Pass 1a since Pass 1a reads `tile_bits` (already synced above).
#ifdef __CUDA_ARCH__
        if (sh.a_min_step <= sh.a_max_step) {
            const int za_lo = sh.a_min_step - 1;
            const int n_za  = (sh.a_max_step + 2) - za_lo + 1;
            const int zs_lo = sh.s_min_step - 1;
            const int n_zs  = (sh.s_max_step + 2) - zs_lo + 1;
            const int n_z_active = n_za * n_zs * P_UMAX;

            const int grp_z = tid >> 2;
            const int sub_z = tid & 3;
            const int num_grps_z = nthreads >> 2;
            const uint32_t grp4_mask = 0xfU << (tid & 28);
            const double w0_s = gw.W16x3[0 * 4 + sub_z][0], w1_s = gw.W16x3[1 * 4 + sub_z][0], w2_s = gw.W16x3[2 * 4 + sub_z][0], w3_s = gw.W16x3[3 * 4 + sub_z][0];
            const double b0_s = gw.W16x3[0 * 4 + sub_z][1], b1_s = gw.W16x3[1 * 4 + sub_z][1], b2_s = gw.W16x3[2 * 4 + sub_z][1], b3_s = gw.W16x3[3 * 4 + sub_z][1];
            const double e0_s = gw.W16x3[0 * 4 + sub_z][2], e1_s = gw.W16x3[1 * 4 + sub_z][2], e2_s = gw.W16x3[2 * 4 + sub_z][2], e3_s = gw.W16x3[3 * 4 + sub_z][2];

            for (int z_act = grp_z; z_act < n_z_active; z_act += num_grps_z) {
                int zu = z_act % P_UMAX;
                int rem = z_act / P_UMAX;
                int zs = zs_lo + (rem % n_zs);
                int za = za_lo + (rem / n_zs);
                int zc = (za * P_SIG + zs) * P_UMAX + zu;

                const double* base_r = zp5_T + static_cast<size_t>(zc) * (P_BE * P_BA) + be0 * P_BA + ba0 + sub_z;
                double r0 = __ldg(base_r + 0 * P_BA);
                double r1 = __ldg(base_r + 1 * P_BA);
                double r2 = __ldg(base_r + 2 * P_BA);
                double r3 = __ldg(base_r + 3 * P_BA);

                double q0   = r0 * w0_s + r1 * w1_s + r2 * w2_s + r3 * w3_s;
                double q_ba = r0 * b0_s + r1 * b1_s + r2 * b2_s + r3 * b3_s;
                double q_be = r0 * e0_s + r1 * e1_s + r2 * e2_s + r3 * e3_s;

                q0   += __shfl_xor_sync(grp4_mask, q0, 2);
                q0   += __shfl_xor_sync(grp4_mask, q0, 1);
                q_ba += __shfl_xor_sync(grp4_mask, q_ba, 2);
                q_ba += __shfl_xor_sync(grp4_mask, q_ba, 1);
                q_be += __shfl_xor_sync(grp4_mask, q_be, 2);
                q_be += __shfl_xor_sync(grp4_mask, q_be, 1);

                if (sub_z == 0) {
                    sc->scratch_z4[zc] = make_vec4f(
                        static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f
                    );
                }
            }
        }
#else
        if (sh.a_min_step <= sh.a_max_step) {
            for (int za = sh.a_min_step - 1; za <= sh.a_max_step + 2; ++za) {
                for (int zs = sh.s_min_step - 1; zs <= sh.s_max_step + 2; ++zs) {
                    for (int zu = 0; zu < P_UMAX; ++zu) {
                        int zc = (za * P_SIG + zs) * P_UMAX + zu;
                        const double* cell = zp5_T + static_cast<size_t>(zc) * (P_BE * P_BA);
                        double q0 = 0.0, q_ba = 0.0, q_be = 0.0;
                        #pragma unroll
                        for (int oe = 0; oe < 4; ++oe) {
                            const double* row = cell + (be0 + oe) * P_BA + ba0;
                            const int k0 = oe * 4;
                            double v0 = MEGANUTS_LDG(row + 0), v1 = MEGANUTS_LDG(row + 1);
                            double v2 = MEGANUTS_LDG(row + 2), v3 = MEGANUTS_LDG(row + 3);
                            q0   += v0 * gw.W16x3[k0][0] + v1 * gw.W16x3[k0 + 1][0] + v2 * gw.W16x3[k0 + 2][0] + v3 * gw.W16x3[k0 + 3][0];
                            q_ba += v0 * gw.W16x3[k0][1] + v1 * gw.W16x3[k0 + 1][1] + v2 * gw.W16x3[k0 + 2][1] + v3 * gw.W16x3[k0 + 3][1];
                            q_be += v0 * gw.W16x3[k0][2] + v1 * gw.W16x3[k0 + 1][2] + v2 * gw.W16x3[k0 + 2][2] + v3 * gw.W16x3[k0 + 3][2];
                        }
                        sc->scratch_z4[zc] = make_vec4f(
                            static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f
                        );
                    }
                }
            }
        }
#endif

        // Pass 1a: Pre-contract ONLY marked 4x4 tiles into `sc->scratch_q4`.
        // On Ampere A100 (`sm_80`) and Hopper H100 (`sm_90`), execute 2-tile software-pipelined
        // pure-register IEEE FP64 Tensor-Core `mma.sync.aligned.m8n8k4.row.col.f64` fed by `128 B`
        // coalesced `pp6_tiled` warp loads (`3.0x` fewer sectors, `0 B` extra SMEM, bit-identical!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
        {
            const int warp_id = tid >> 5;
            const int num_warps = nthreads >> 5;
            const int lane_id = tid & 31;
            const int grp = lane_id >> 2;
            const int sub = lane_id & 3;

            const double b_frag0 = (grp < 3) ? gw.W16x3[0 * 4 + sub][grp] : 0.0;
            const double b_frag1 = (grp < 3) ? gw.W16x3[1 * 4 + sub][grp] : 0.0;
            const double b_frag2 = (grp < 3) ? gw.W16x3[2 * 4 + sub][grp] : 0.0;
            const double b_frag3 = (grp < 3) ? gw.W16x3[3 * 4 + sub][grp] : 0.0;

            if (pp6_tiled != nullptr) {
                int prev_tile = -1;
                float cur01[4], cur23[4];
                sh.tile_bits.for_each_active_tile(warp_id, num_warps, [&](int tile_id) {
                    if (prev_tile < 0) {
                        load_tiled_4x4(tile_id, be0, ba0, lane_id, pp6_tiled, cur01, cur23);
                        prev_tile = tile_id;
                    } else {
                        float nxt01[4], nxt23[4];
                        load_tiled_4x4(tile_id, be0, ba0, lane_id, pp6_tiled, nxt01, nxt23);
                        compute_store_tiled_4x4(prev_tile, grp, sub, cur01, cur23, b_frag0, b_frag1, b_frag2, b_frag3, sc);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) { cur01[k] = nxt01[k]; cur23[k] = nxt23[k]; }
                        prev_tile = tile_id;
                    }
                });
                if (prev_tile >= 0) {
                    compute_store_tiled_4x4(prev_tile, grp, sub, cur01, cur23, b_frag0, b_frag1, b_frag2, b_frag3, sc);
                }
                return;
            }

            // Legacy `pp6_pad12_f4` fallback if caller did not supply `pp6_tiled`
            sh.tile_bits.for_each_active_tile(warp_id, num_warps, [&](int tile_id) {
                int tt = tile_id % NT_V;
                int tmp = tile_id / NT_V;
                int tp = tmp % NT_V;
                tmp /= NT_V;
                int s_idx = tmp % P_SIG;
                int a_idx = tmp / P_SIG;

                const size_t as_base = (static_cast<size_t>(a_idx) * P_SIG + s_idx) * P_V;
                const int dp0 = grp >> 2, dt0 = grp & 3;
                const int dp1 = (8 + grp) >> 2, dt1 = (8 + grp) & 3;
                const size_t cid0 = (as_base + (tp << 2) + dp0) * P_V + (tt << 2) + dt0;
                const size_t cid1 = (as_base + (tp << 2) + dp1) * P_V + (tt << 2) + dt1;

                const float* f_ptr0 = reinterpret_cast<const float*>(pp6_pad12_f4 + cid0 * (P_BE * 3)) + be0 * 12 + ba0 + sub;
                const float* f_ptr1 = reinterpret_cast<const float*>(pp6_pad12_f4 + cid1 * (P_BE * 3)) + be0 * 12 + ba0 + sub;

                float h0_k0 = __ldg(f_ptr0 + 0 * 12), h0_k1 = __ldg(f_ptr0 + 1 * 12), h0_k2 = __ldg(f_ptr0 + 2 * 12), h0_k3 = __ldg(f_ptr0 + 3 * 12);
                float h1_k0 = __ldg(f_ptr1 + 0 * 12), h1_k1 = __ldg(f_ptr1 + 1 * 12), h1_k2 = __ldg(f_ptr1 + 2 * 12), h1_k3 = __ldg(f_ptr1 + 3 * 12);

                double d0_0 = 0.0, d0_1 = 0.0;
                double a0 = static_cast<double>(h0_k0);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag0));
                a0 = static_cast<double>(h0_k1);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag1));
                a0 = static_cast<double>(h0_k2);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag2));
                a0 = static_cast<double>(h0_k3);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d0_0), "+d"(d0_1) : "d"(a0), "d"(b_frag3));

                double d1_0 = 0.0, d1_1 = 0.0;
                double a1 = static_cast<double>(h1_k0);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag0));
                a1 = static_cast<double>(h1_k1);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag1));
                a1 = static_cast<double>(h1_k2);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag2));
                a1 = static_cast<double>(h1_k3);
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(d1_0), "+d"(d1_1) : "d"(a1), "d"(b_frag3));

                float qbe0 = __shfl_sync(0xffffffffU, static_cast<float>(d0_0), (grp << 2) | 1);
                float qbe1 = __shfl_sync(0xffffffffU, static_cast<float>(d1_0), (grp << 2) | 1);
                if (sub == 0) {
                    sc->scratch_q4[cid0] = make_vec4f(static_cast<float>(d0_0), static_cast<float>(d0_1), qbe0, 0.0f);
                    sc->scratch_q4[cid1] = make_vec4f(static_cast<float>(d1_0), static_cast<float>(d1_1), qbe1, 0.0f);
                }
            });
            return;
        }
#endif

        auto contract_cell_tiled = [&](int tile_id, int a_idx, int s_idx, int tp, int tt, int c16) {
            const int dp = c16 >> 2, dt = c16 & 3;
            const size_t cell_id = ((static_cast<size_t>(a_idx) * P_SIG + s_idx) * P_V + ((tp << 2) + dp)) * P_V + ((tt << 2) + dt);
            const float* base_t = pp6_tiled + (static_cast<size_t>(tile_id) * P_BE + be0) * (P_BA * 16) + ba0 * 16 + c16;
            double q0 = 0.0, q_ba = 0.0, q_be = 0.0;
            #pragma unroll
            for (int oe = 0; oe < 4; ++oe) {
                const int k0 = oe * 4;
                double v0 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA * 16) + 0 * 16));
                double v1 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA * 16) + 1 * 16));
                double v2 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA * 16) + 2 * 16));
                double v3 = static_cast<double>(MEGANUTS_LDG(base_t + oe * (P_BA * 16) + 3 * 16));
                q0   += v0 * gw.W16x3[k0][0] + v1 * gw.W16x3[k0 + 1][0] + v2 * gw.W16x3[k0 + 2][0] + v3 * gw.W16x3[k0 + 3][0];
                q_ba += v0 * gw.W16x3[k0][1] + v1 * gw.W16x3[k0 + 1][1] + v2 * gw.W16x3[k0 + 2][1] + v3 * gw.W16x3[k0 + 3][1];
                q_be += v0 * gw.W16x3[k0][2] + v1 * gw.W16x3[k0 + 1][2] + v2 * gw.W16x3[k0 + 2][2] + v3 * gw.W16x3[k0 + 3][2];
            }
            sc->scratch_q4[cell_id] = make_vec4f(static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f);
        };

        auto contract_cell_pad12 = [&](int a_idx, int s_idx, int p_idx, int t_idx) {
            size_t cell_id = ((static_cast<size_t>(a_idx) * P_SIG + s_idx) * P_V + p_idx) * P_V + t_idx;
            const Vec4f* cell4 = pp6_pad12_f4 + cell_id * (P_BE * 3);
            double q0 = 0.0, q_ba = 0.0, q_be = 0.0;
            #pragma unroll
            for (int oe = 0; oe < 4; ++oe) {
                float f0, f1, f2, f3;
                load_ba4(cell4 + (be0 + oe) * 3, ba0, f0, f1, f2, f3);
                const int k0 = oe * 4;
                double v0 = static_cast<double>(f0), v1 = static_cast<double>(f1);
                double v2 = static_cast<double>(f2), v3 = static_cast<double>(f3);
                q0   += v0 * gw.W16x3[k0][0] + v1 * gw.W16x3[k0 + 1][0] + v2 * gw.W16x3[k0 + 2][0] + v3 * gw.W16x3[k0 + 3][0];
                q_ba += v0 * gw.W16x3[k0][1] + v1 * gw.W16x3[k0 + 1][1] + v2 * gw.W16x3[k0 + 2][1] + v3 * gw.W16x3[k0 + 3][1];
                q_be += v0 * gw.W16x3[k0][2] + v1 * gw.W16x3[k0 + 1][2] + v2 * gw.W16x3[k0 + 2][2] + v3 * gw.W16x3[k0 + 3][2];
            }
            sc->scratch_q4[cell_id] = make_vec4f(static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f);
        };

#ifdef __CUDA_ARCH__
        // GPU (`sm_89` Ada L4 scalar fallback): 24 coalesced half-warps sweep active tiles (`64 B` coalesced if pp6_tiled!)
        const int sub_id = tid >> 4;
        const int num_subs = nthreads >> 4;
        const int c16 = tid & 15;
        const int dp = c16 >> 2;
        const int dt = c16 & 3;
        sh.tile_bits.for_each_active_tile(sub_id, num_subs, [&](int tile_id) {
            int tt = tile_id % NT_V;
            int tmp = tile_id / NT_V;
            int tp = tmp % NT_V;
            tmp /= NT_V;
            int s_idx = tmp % P_SIG;
            int a_idx = tmp / P_SIG;
            if (pp6_tiled != nullptr) {
                contract_cell_tiled(tile_id, a_idx, s_idx, tp, tt, c16);
            } else {
                contract_cell_pad12(a_idx, s_idx, (tp << 2) + dp, (tt << 2) + dt);
            }
        });
#else
        // CPU: single thread per chain contracts all 16 cells of each marked tile
        sh.tile_bits.for_each_active_tile(0, 1, [&](int tile_id) {
            int tt = tile_id % NT_V;
            int tmp = tile_id / NT_V;
            int tp = tmp % NT_V;
            tmp /= NT_V;
            int s_idx = tmp % P_SIG;
            int a_idx = tmp / P_SIG;
            for (int c16 = 0; c16 < 16; ++c16) {
                if (pp6_tiled != nullptr) {
                    contract_cell_tiled(tile_id, a_idx, s_idx, tp, tt, c16);
                } else {
                    contract_cell_pad12(a_idx, s_idx, (tp << 2) + (c16 >> 2), (tt << 2) + (c16 & 3));
                }
            }
        });
#endif
    }

    // Pass 2: Zero-spill (`0 B` spill stores/loads) 1-Thread-Per-Binary Morton-sorted likelihood + gradient
    MEGANUTS_HD void eval_datum(
        int i, const double /*u*/[DIM], const Shared& sh, const Scratch* sc,
        double& ll_acc, double g_u_acc[DIM]
    ) const {
        const GlobalScalarWeights& gw = sh.gw;
        double inv_vs, dvsc_dag = 0.0, dvsc_ddm = 0.0;
        double log_s_k, ae_i, log_sig_u, u_par, u_perp;
        bool sig_gt_floor;
        {
            const double ag = gw.th[0], dm = gw.th[4];
            const double log_an_raw = MEGANUTS_LDG(log10_065_an_arr + i) + dm;
            const bool a_pos = (log_an_raw > -15.0);
            double g_q, dg_dlogan;
            qumond_lut_eval(a_pos ? log_an_raw : -15.0, g_lut, g_q, dg_dlogan);
            const double g_eff_raw = 1.0 + ag * (g_q - 1.0);
            const double g_eff = g_eff_raw > 0.25 ? g_eff_raw : 0.25;
            const double boost = sqrt(g_eff);
            const double v_sc_raw = boost * gw.v_m_fac;
            const double v_scale = v_sc_raw > 0.25 ? v_sc_raw : 0.25;
            if (v_sc_raw > 0.25) {
                const double dboost_dgeff = (g_eff_raw > 0.25) ? (0.5 / boost) : 0.0;
                dvsc_dag = gw.v_m_fac * dboost_dgeff * (g_q - 1.0);
                const double dgeff_ddm = a_pos ? (ag * dg_dlogan) : 0.0;
                dvsc_ddm = dboost_dgeff * dgeff_ddm * gw.v_m_fac + boost * (0.5 * 2.3025850929940459 * gw.v_m_fac);
            }
            inv_vs = 1.0 / v_scale;
            u_par  = MEGANUTS_LDG(vp_arr + i) * inv_vs;
            u_perp = MEGANUTS_LDG(vt_arr + i) * inv_vs;
            const double sig_ratio = MEGANUTS_LDG(si_arr + i) * inv_vs;
            sig_gt_floor = (sig_ratio > 1e-4);
            log_sig_u = log(sig_gt_floor ? sig_ratio : 1e-4);
            log_s_k = MEGANUTS_LDG(log_s_k_arr + i);
            ae_i = gw.th[1] + gw.th[2] * log_s_k;
        }

        int ia, isg;
        double wa[4], dwa[4], ws[4], dws[4];
        meganuts::bspline_weights_derivs(ae_i, AE0_PURE, DAE_PURE, N_AE_PURE, ia, wa, dwa);
        meganuts::bspline_weights_derivs(log_sig_u, LSIG0_PURE, DLSIG_PURE, N_SIG_PURE, isg, ws, dws);

        // 1. Scoped 4D Pure lookup from coherent L1/L2 scratch_q4 (`MLP = 16` unrolled 64B row loads, 0 spills!)
        double p_u = 0.0, gp_ae = 0.0, gp_sig = 0.0, gp_vsc_uv = 0.0, gp_ba = 0.0, gp_be = 0.0;
        {
            int ip, it;
            double wp[4], dwp[4], wt[4], dwt[4];
            meganuts::bspline_weights_derivs(u_par, 0.5 * DV_PURE, DV_PURE, NV_PURE, ip, wp, dwp);
            meganuts::bspline_weights_derivs(u_perp, 0.5 * DV_PURE, DV_PURE, NV_PURE, it, wt, dwt);

            double gp_up = 0.0, gp_ut = 0.0;
            for (int oa = 0; oa < 4; ++oa) {
                double a_val = 0.0, a_sig = 0.0, a_up = 0.0, a_ut = 0.0, a_ba = 0.0, a_be = 0.0;
                const size_t base_a = static_cast<size_t>(ia - 1 + oa) * P_SIG;
                for (int os = 0; os < 4; ++os) {
                    double s_val = 0.0, s_up = 0.0, s_ut = 0.0, s_ba = 0.0, s_be = 0.0;
                    const size_t base_as = (base_a + (isg - 1 + os)) * P_V;
                    #pragma unroll
                    for (int op = 0; op < 4; ++op) {
                        const Vec4f* row_q = sc->scratch_q4 + (base_as + (ip - 1 + op)) * P_V + (it - 1);
                        const Vec4f q0 = row_q[0];
                        const Vec4f q1 = row_q[1];
                        const Vec4f q2 = row_q[2];
                        const Vec4f q3 = row_q[3];

                        double t_val = static_cast<double>(q0.x) * wt[0]  + static_cast<double>(q1.x) * wt[1]  + static_cast<double>(q2.x) * wt[2]  + static_cast<double>(q3.x) * wt[3];
                        double t_ut  = static_cast<double>(q0.x) * dwt[0] + static_cast<double>(q1.x) * dwt[1] + static_cast<double>(q2.x) * dwt[2] + static_cast<double>(q3.x) * dwt[3];
                        double t_ba  = static_cast<double>(q0.y) * wt[0]  + static_cast<double>(q1.y) * wt[1]  + static_cast<double>(q2.y) * wt[2]  + static_cast<double>(q3.y) * wt[3];
                        double t_be  = static_cast<double>(q0.z) * wt[0]  + static_cast<double>(q1.z) * wt[1]  + static_cast<double>(q2.z) * wt[2]  + static_cast<double>(q3.z) * wt[3];

                        double wp_v = wp[op];
                        s_val += t_val * wp_v;
                        s_up  += t_val * dwp[op];
                        s_ut  += t_ut  * wp_v;
                        s_ba  += t_ba  * wp_v;
                        s_be  += t_be  * wp_v;
                    }
                    double ws_v  = meganuts::bspline_pick4(os, ws);
                    double dws_v = meganuts::bspline_pick4(os, dws);
                    a_val += s_val * ws_v;
                    a_sig += s_val * dws_v;
                    a_up  += s_up  * ws_v;
                    a_ut  += s_ut  * ws_v;
                    a_ba  += s_ba  * ws_v;
                    a_be  += s_be  * ws_v;
                }
                double wa_v  = meganuts::bspline_pick4(oa, wa);
                double dwa_v = meganuts::bspline_pick4(oa, dwa);
                p_u    += a_val * wa_v;
                gp_ae  += a_val * dwa_v;
                gp_sig += a_sig * wa_v;
                gp_up  += a_up  * wa_v;
                gp_ut  += a_ut  * wa_v;
                gp_ba  += a_ba  * wa_v;
                gp_be  += a_be  * wa_v;
            }
            gp_vsc_uv = (gp_up * u_par + gp_ut * u_perp) * inv_vs;
        }

        // 2. Scoped 3D Z_pure lookup from coherent 16B `Vec4f` scratch_z4 (accumulated in IEEE FP64)
        double z_raw = 0.0, gz_ae = 0.0, gz_sig = 0.0, gz_um_vsc = 0.0, gz_ba = 0.0, gz_be = 0.0;
        {
            const double u_max = VT_MAX * inv_vs;
            int iu;
            double wu[4], dwu[4];
            meganuts::bspline_weights_derivs(u_max, UMAX0_Z, DUMAX_Z, N_UMAX_Z, iu, wu, dwu);
            double gz_um = 0.0;
            for (int oa = 0; oa < 4; ++oa) {
                double za = 0.0, zsig = 0.0, zum = 0.0, zba = 0.0, zbe = 0.0;
                const int base_za = (ia - 1 + oa) * P_SIG;
                for (int os = 0; os < 4; ++os) {
                    const Vec4f* row_z = sc->scratch_z4 + (base_za + (isg - 1 + os)) * P_UMAX + (iu - 1);
                    const Vec4f z0 = row_z[0];
                    const Vec4f z1 = row_z[1];
                    const Vec4f z2 = row_z[2];
                    const Vec4f z3 = row_z[3];

                    double zs   = static_cast<double>(z0.x) * wu[0]  + static_cast<double>(z1.x) * wu[1]  + static_cast<double>(z2.x) * wu[2]  + static_cast<double>(z3.x) * wu[3];
                    double zsu  = static_cast<double>(z0.x) * dwu[0] + static_cast<double>(z1.x) * dwu[1] + static_cast<double>(z2.x) * dwu[2] + static_cast<double>(z3.x) * dwu[3];
                    double zsba = static_cast<double>(z0.y) * wu[0]  + static_cast<double>(z1.y) * wu[1]  + static_cast<double>(z2.y) * wu[2]  + static_cast<double>(z3.y) * wu[3];
                    double zsbe = static_cast<double>(z0.z) * wu[0]  + static_cast<double>(z1.z) * wu[1]  + static_cast<double>(z2.z) * wu[2]  + static_cast<double>(z3.z) * wu[3];

                    double ws_v  = meganuts::bspline_pick4(os, ws);
                    double dws_v = meganuts::bspline_pick4(os, dws);
                    za   += zs   * ws_v;
                    zsig += zs   * dws_v;
                    zum  += zsu  * ws_v;
                    zba  += zsba * ws_v;
                    zbe  += zsbe * ws_v;
                }
                double wa_v  = meganuts::bspline_pick4(oa, wa);
                double dwa_v = meganuts::bspline_pick4(oa, dwa);
                z_raw  += za   * wa_v;
                gz_ae  += za   * dwa_v;
                gz_sig += zsig * wa_v;
                gz_um  += zum  * wa_v;
                gz_ba  += zba  * wa_v;
                gz_be  += zbe  * wa_v;
            }
            gz_um_vsc = gz_um * (u_max * inv_vs);
        }

        // 3. Scoped 2D Symmetric Triple [11, 9, n_data] SoA (`100%` `32/32 B` coalesced!) with fallback
        double pt_raw = 0.0, gpt_ag = 0.0, gpt_ae = 0.0;
        double zt_raw = 0.0, gzt_ag = 0.0, gzt_ae = 0.0;
        {
            int ia_t;
            double wat[4], dwat[4];
            meganuts::bspline_weights_derivs(ae_i, AE0_TRIP, DAE_TRIP, N_AE_TRIP, ia_t, wat, dwat);
            if (pt_zt_soa_d2 != nullptr) {
                const size_t stride_n = static_cast<size_t>(n_data);
                #pragma unroll
                for (int og = 0; og < 4; ++og) {
                    const size_t g_off = static_cast<size_t>(gw.ig - 1 + og) * P_AE_T + (ia_t - 1);
                    double tp = 0.0, tpa = 0.0, tz = 0.0, tza = 0.0;
                    #pragma unroll
                    for (int oat = 0; oat < 4; ++oat) {
                        PairD2 pz = load_pair_d2(pt_zt_soa_d2 + (g_off + oat) * stride_n + i);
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
            } else if (pt_zt_interleaved != nullptr) {
                const size_t t_base = static_cast<size_t>(i) * (P_AG_T * P_AE_T);
                #pragma unroll
                for (int og = 0; og < 4; ++og) {
                    const PairD2* row_tz = pt_zt_interleaved + t_base + (gw.ig - 1 + og) * P_AE_T + (ia_t - 1);
                    double tp = 0.0, tpa = 0.0, tz = 0.0, tza = 0.0;
                    #pragma unroll
                    for (int oat = 0; oat < 4; ++oat) {
                        PairD2 pz = load_pair_d2(row_tz + oat);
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
            } else {
                const size_t t_base = static_cast<size_t>(i) * (P_AG_T * P_AE_T);
                #pragma unroll
                for (int og = 0; og < 4; ++og) {
                    const size_t r_off = t_base + (gw.ig - 1 + og) * P_AE_T + (ia_t - 1);
                    double tp = 0.0, tpa = 0.0, tz = 0.0, tza = 0.0;
                    #pragma unroll
                    for (int oat = 0; oat < 4; ++oat) {
                        double ptv = MEGANUTS_LDG(pt_sym + r_off + oat);
                        double ztv = MEGANUTS_LDG(zt_sym + r_off + oat);
                        tp  += ptv * wat[oat];
                        tpa += ptv * dwat[oat];
                        tz  += ztv * wat[oat];
                        tza += ztv * dwat[oat];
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

        // 4. Deferred `pb`/`cid` load + Exact FP64 Mixture Chain Rule
        const double pb = MEGANUTS_LDG(pb_arr + i);
        const int cid = MEGANUTS_LDG(cid_arr + i);
        const double sf_ratio = MEGANUTS_LDG(surv_frac + cid) / gw.sfrac_mean;

        const double inv_vs2 = inv_vs * inv_vs;
        const double p_pure_raw = p_u * inv_vs2;
        const bool pp_ok = (p_pure_raw > 1e-12);
        const double p_pure = pp_ok ? p_pure_raw : 1e-12;
        const bool zp_ok = (z_raw > 1e-4 && z_raw < 1.0);
        const double z_pure = z_raw < 1e-4 ? 1e-4 : (z_raw > 1.0 ? 1.0 : z_raw);
        const bool pt_ok = (pt_raw > 1e-12);
        const double p_trip = pt_ok ? pt_raw : 1e-12;
        const bool zt_ok = (zt_raw > 0.05 && zt_raw < 1.0);
        const double z_trip = zt_raw < 0.05 ? 0.05 : (zt_raw > 1.0 ? 1.0 : zt_raw);

        const double ftr_raw_i = gw.th[5] * sf_ratio;
        const bool ftr_ok = (ftr_raw_i > 1e-6 && ftr_raw_i < 0.85);
        const double f_tr_i = ftr_raw_i < 1e-6 ? 1e-6 : (ftr_raw_i > 0.85 ? 0.85 : ftr_raw_i);
        const double pbg_raw_i = pb * gw.th[6];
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

        const double d_pu = pp_ok ? (d_ppure * inv_vs2) : 0.0;
        const double d_vsc_jac = pp_ok ? (-2.0 * d_ppure * p_pure_raw * inv_vs) : 0.0;
        const double d_zraw = zp_ok ? d_zpure : 0.0;
        const double d_ptraw = pt_ok ? d_ptrip : 0.0;
        const double d_ztraw = zt_ok ? d_ztrip : 0.0;

        const double d_lsig = d_pu * gp_sig + d_zraw * gz_sig;
        const double d_vsc = d_vsc_jac
                           - d_pu * gp_vsc_uv
                           - (sig_gt_floor ? (d_lsig * inv_vs) : 0.0)
                           - d_zraw * gz_um_vsc;
        const double d_ae = d_pu * gp_ae + d_zraw * gz_ae + d_ptraw * gpt_ae + d_ztraw * gzt_ae;

        g_u_acc[0] += (d_vsc * dvsc_dag + d_ptraw * gpt_ag + d_ztraw * gzt_ag) * sh.dth_du[0];
        g_u_acc[1] += d_ae * sh.dth_du[1];
        g_u_acc[2] += (d_ae * log_s_k) * sh.dth_du[2];
        g_u_acc[3] += (d_pu * gp_be + d_zraw * gz_be) * sh.dth_du[3];
        g_u_acc[4] += (d_vsc * dvsc_ddm) * sh.dth_du[4];
        g_u_acc[5] += (ftr_ok ? (d_ftri * sf_ratio) : 0.0) * sh.dth_du[5];
        g_u_acc[6] += (pbg_ok ? (d_pbgi * pb) : 0.0) * sh.dth_du[6];
        g_u_acc[7] += (d_pu * gp_ba + d_zraw * gz_ba) * sh.dth_du[7];
    }

    // Prior + bijector log|det J| in unconstrained `u`-space
    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        double th[DIM], dth_du[DIM], dlj_du[DIM], log_det_j = 0.0;
        unconstrained_to_physical(u, th, dth_du, dlj_du, log_det_j);

        double ag = th[0], ae0 = th[1], aes = th[2], be = th[3], dm = th[4], ftr = th[5], fbg = th[6], ba = th[7];
        double ftr_c = ftr < 1e-12 ? 1e-12 : (ftr > 1.0 - 1e-12 ? 1.0 - 1e-12 : ftr);

        lp = total_prior_log_norm + log_det_j;
        lp -= 0.5 * ((ag - 0.5) / 1.0) * ((ag - 0.5) / 1.0);
        lp -= 0.5 * ((ae0 - 1.2) / 0.7) * ((ae0 - 1.2) / 0.7);
        lp -= 0.5 * aes * aes;
        lp -= 0.5 * (be / 0.35) * (be / 0.35);
        lp -= 0.5 * (dm / 0.04) * (dm / 0.04);
        lp += 0.2 * log(ftr_c) + 5.0 * log(1.0 - ftr_c);
        lp -= 0.5 * ((fbg - 1.5) / 1.2) * ((fbg - 1.5) / 1.2);
        lp -= 0.5 * ((ba - 1.55) / 0.20) * ((ba - 1.55) / 0.20);

        double g_th[DIM];
        g_th[0] = -(ag - 0.5) / 1.0;
        g_th[1] = -(ae0 - 1.2) / 0.49;
        g_th[2] = -aes;
        g_th[3] = -be / 0.1225;
        g_th[4] = -dm / 0.0016;
        g_th[5] = (ftr > 1e-12 && ftr < 1.0 - 1e-12) ? (0.2 / ftr_c - 5.0 / (1.0 - ftr_c)) : 0.0;
        g_th[6] = -(fbg - 1.5) / 1.44;
        g_th[7] = -(ba - 1.55) / 0.04;

        for (int j = 0; j < DIM; ++j) {
            g_u[j] = g_th[j] * dth_du[j] + dlj_du[j];
        }
    }

    // Store physical `(alpha_grav, alpha_e0, ..., beta_a)` directly in output sample array
    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        double d1[DIM], d2[DIM], lj = 0.0;
        unconstrained_to_physical(u, dst, d1, d2, lj);
    }
};

}  // namespace gaia_dr4_wb
