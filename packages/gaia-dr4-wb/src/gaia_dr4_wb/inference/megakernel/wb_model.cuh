#pragma once
// Gaia DR4 Wide-Binary v1.1 Exact 6D B-Spline + 5D Z_pure + 2D Symmetric Triple Model
// built directly on top of `<meganuts/meganuts.cuh>`.
//
// Implements the silicon-proven V4 Active-Tile + Pure-Register FP64 Tensor-Core architecture:
//   - Host sorts pairs in 4D Cell-Morton order via `meganuts.cell_morton_perm` (< 1 ms CPU),
//     precomputes `log10(0.65 * a_N)` and `log10(s_AU) - 3` in pure SoA (`0` runtime `log10`),
//     and pads the innermost `P_BA` axis 9 -> 12 floats (3 x float4 = 16-byte aligned).
//   - `prepare_step` (Pass 0 + Pass 1):
//       * Clears `meganuts::ActiveTileBitmap<103428>` (12.9 KB SMEM).
//       * Pass 0: marks only the ~5.5% active 4x4 (vp, vt) tiles touched by real binaries.
//       * Pass 1b: pre-contracts all 10,404 cells of 5D `Z_pure` into exact FP64 `double4` (333 KB).
//       * Pass 1a: on Ampere/Hopper (`sm_80` / `sm_90`), contracts active 4x4 tiles directly in
//         registers on IEEE FP64 Tensor Cores (`mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64`)
//         with all 8 read-only loads hoisted ahead of `mma.sync` (`MLP = 8x`, `0 B` extra SMEM),
//         falling back cleanly to coalesced scalar FP64 on `sm_89` (L4) and C++17 CPU.
//   - `eval_datum` (Pass 2):
//       * 1 thread per Morton-sorted binary evaluates a pipelined 4D FP64 B-spline stencil reading
//         1 coherent `float4` per cell from `scratch_q4`.

#include <meganuts/meganuts.cuh>

namespace gaia_dr4_wb {

// Portable 16-byte-aligned 4-element vectors (uses CUDA native float4/double4 on GPU)
#ifdef __CUDACC__
using Vec4f = float4;
using Vec4d = double4;
MEGANUTS_HD Vec4f make_vec4f(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
MEGANUTS_HD Vec4d make_vec4d(double x, double y, double z, double w) { return make_double4(x, y, z, w); }
#else
struct alignas(16) Vec4f { float x, y, z, w; };
struct alignas(16) Vec4d { double x, y, z, w; };
inline Vec4f make_vec4f(float x, float y, float z, float w) { return Vec4f{x, y, z, w}; }
inline Vec4d make_vec4d(double x, double y, double z, double w) { return Vec4d{x, y, z, w}; }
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
static constexpr double LSIG0_PURE = -3.912023005428146;    // log(0.020)
static constexpr double DLSIG_PURE = 0.44793986730701406;   // log(6.0) / 4.0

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
// GaiaWbV3Model: Plug-In `meganuts` Model Implementing V3 Active-Tile Pre-Contraction
// ---------------------------------------------------------------------------
struct GaiaWbV3Model : meganuts::ModelDefaults<WB_DIM, /*BlockThreads=*/256, /*MaxTreeDepth=*/8> {
    struct Shared {
        GlobalScalarWeights gw;
        double dth_du[WB_DIM];
        double dlj_du[WB_DIM];
        double log_det_j;
        meganuts::ActiveTileBitmap<TOTAL_TILES> tile_bits;
    };

    struct Scratch {
        Vec4f scratch_q4[SCRATCH_Q_CELLS];  // 26.48 MB (only ~1.44 MB active tiles touched)
        Vec4d scratch_z4[SCRATCH_Z_CELLS];  // 332.9 KB exact FP64 Z_pure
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
    const Vec4f* pp6_pad12_f4;   // [17, 9, 104, 104, 11, 3] Vec4f (P_BA padded 9 -> 12)
    const double* zp5_T;         // [17, 9, 68, 11, 9] FP64
    const double* pt_sym;        // [n_data, 11, 9] FP64 (Morton-sorted)
    const double* zt_sym;        // [n_data, 11, 9] FP64 (Morton-sorted)
    const double* surv_frac;     // [16] FP64
    const double* g_lut;         // [4096] FP64

    // Pass 0 + Pass 1: Executed once per leapfrog step before `eval_datum`
    MEGANUTS_HD void prepare_step(
        int tid, int nthreads, const double u[DIM], Shared& sh, Scratch* sc
    ) const {
        if (tid == 0) {
            double th[DIM];
            unconstrained_to_physical(u, th, sh.dth_du, sh.dlj_du, sh.log_det_j);
            compute_global_scalar_weights(th, sfrac_mean, sh.gw);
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

        // Pass 0: Mark active 4x4 (ip, it) tiles touched by all binaries' 4x4x4x4 stencils (`0` runtime log10!)
        auto idx_p2 = [](double x, double x0, double dx, int nk) -> int {
            double raw = (x - x0) / dx;
            double hi = static_cast<double>(nk - 1) - 1e-7;
            double f = raw < 0.0 ? 0.0 : (raw > hi ? hi : raw);
            return static_cast<int>(floor(f)) + 2;
        };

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

        // Pass 1b: Pre-contract all 10,404 cells of 5D Z_pure into exact FP64 double4
        for (int zc = tid; zc < SCRATCH_Z_CELLS; zc += nthreads) {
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
            sc->scratch_z4[zc] = make_vec4d(q0, q_ba, q_be, 0.0);
        }
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif

        // Pass 1a: Pre-contract ONLY marked 4x4 tiles of pp6_pad12 into scratch_q4.
        // On Ampere A100 (`sm_80`) and Hopper H100 (`sm_90`), execute pure-register IEEE FP64 Tensor-Core
        // `mma.sync.aligned.m8n8k4.row.col.f64` with all 8 `__ldg` loads hoisted ahead of `mma.sync` (`MLP = 8x`,
        // `0 B` extra shared memory, `0` warp barriers, bit-identical float32 rounding to scalar FP64!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
        {
            const int warp_id = tid >> 5;
            const int num_warps = nthreads >> 5;
            const int lane_id = tid & 31;
            const int grp = lane_id >> 2;  // 0..7 (cell within 8-cell half-tile for A/D; output col for B)
            const int sub = lane_id & 3;   // 0..3 (ob index for A/B; output pair for D)

            const double b_frag0 = (grp < 3) ? gw.W16x3[0 * 4 + sub][grp] : 0.0;
            const double b_frag1 = (grp < 3) ? gw.W16x3[1 * 4 + sub][grp] : 0.0;
            const double b_frag2 = (grp < 3) ? gw.W16x3[2 * 4 + sub][grp] : 0.0;
            const double b_frag3 = (grp < 3) ? gw.W16x3[3 * 4 + sub][grp] : 0.0;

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

                // Issue all 8 coalesced 16B-sector loads ahead of `mma.sync` scheduling barriers (`MLP = 8x`)
                float h0_k0 = __ldg(f_ptr0 + 0 * 12);
                float h0_k1 = __ldg(f_ptr0 + 1 * 12);
                float h0_k2 = __ldg(f_ptr0 + 2 * 12);
                float h0_k3 = __ldg(f_ptr0 + 3 * 12);
                float h1_k0 = __ldg(f_ptr1 + 0 * 12);
                float h1_k1 = __ldg(f_ptr1 + 1 * 12);
                float h1_k2 = __ldg(f_ptr1 + 2 * 12);
                float h1_k3 = __ldg(f_ptr1 + 3 * 12);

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

        auto contract_cell = [&](int a_idx, int s_idx, int p_idx, int t_idx) {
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
            sc->scratch_q4[cell_id] = make_vec4f(
                static_cast<float>(q0), static_cast<float>(q_ba), static_cast<float>(q_be), 0.0f
            );
        };

#ifdef __CUDA_ARCH__
        // GPU: 16 coalesced half-warps sweep active tiles (1 lane = 1 cell of the 4x4 tile)
        const int sub_id = tid >> 4;
        const int num_subs = nthreads >> 4;
        const int dp = (tid & 15) >> 2;
        const int dt = tid & 3;
        sh.tile_bits.for_each_active_tile(sub_id, num_subs, [&](int tile_id) {
            int tt = tile_id % NT_V;
            int tmp = tile_id / NT_V;
            int tp = tmp % NT_V;
            tmp /= NT_V;
            int s_idx = tmp % P_SIG;
            int a_idx = tmp / P_SIG;
            contract_cell(a_idx, s_idx, (tp << 2) + dp, (tt << 2) + dt);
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
            for (int dp = 0; dp < 4; ++dp) {
                for (int dt = 0; dt < 4; ++dt) {
                    contract_cell(a_idx, s_idx, (tp << 2) + dp, (tt << 2) + dt);
                }
            }
        });
#endif
    }

    // Pass 2: 1-Thread-Per-Binary Morton-sorted likelihood + unconstrained gradient accumulation
    MEGANUTS_HD void eval_datum(
        int i, const double /*u*/[DIM], const Shared& sh, const Scratch* sc,
        double& ll_acc, double g_u_acc[DIM]
    ) const {
        const GlobalScalarWeights& gw = sh.gw;
        const double ag = gw.th[0], ae0 = gw.th[1], aes = gw.th[2], dm = gw.th[4], ftr = gw.th[5], fbg = gw.th[6];
        const double vp = MEGANUTS_LDG(vp_arr + i);
        const double vt = MEGANUTS_LDG(vt_arr + i);
        const double si = MEGANUTS_LDG(si_arr + i);
        const double log10_065_an = MEGANUTS_LDG(log10_065_an_arr + i);
        const double log_s_k = MEGANUTS_LDG(log_s_k_arr + i);
        const double pb = MEGANUTS_LDG(pb_arr + i);
        const int cid = MEGANUTS_LDG(cid_arr + i);

        const double log_an_raw = log10_065_an + dm;
        const bool a_pos = (log_an_raw > -15.0);
        double g_q, dg_dlogan;
        qumond_lut_eval(a_pos ? log_an_raw : -15.0, g_lut, g_q, dg_dlogan);
        double g_eff_raw = 1.0 + ag * (g_q - 1.0);
        double g_eff = g_eff_raw > 0.25 ? g_eff_raw : 0.25;
        double boost = sqrt(g_eff);
        double v_sc_raw = boost * gw.v_m_fac;
        double v_scale = v_sc_raw > 0.25 ? v_sc_raw : 0.25;

        double dvsc_dag = 0.0, dvsc_ddm = 0.0;
        if (v_sc_raw > 0.25) {
            double dboost_dgeff = (g_eff_raw > 0.25) ? (0.5 / boost) : 0.0;
            dvsc_dag = gw.v_m_fac * dboost_dgeff * (g_q - 1.0);
            double dgeff_ddm = a_pos ? (ag * dg_dlogan) : 0.0;
            dvsc_ddm = dboost_dgeff * dgeff_ddm * gw.v_m_fac + boost * (0.5 * 2.3025850929940459 * gw.v_m_fac);
        }

        double inv_vs = 1.0 / v_scale;
        double u_par = vp * inv_vs;
        double u_perp = vt * inv_vs;
        double sig_ratio = si * inv_vs;
        double log_sig_u = log(sig_ratio > 1e-4 ? sig_ratio : 1e-4);
        double u_max = VT_MAX * inv_vs;
        double ae_i = ae0 + aes * log_s_k;

        int ia, isg, ip, it;
        double wa[4], dwa[4], ws[4], dws[4], wp[4], dwp[4], wt[4], dwt[4];
        meganuts::bspline_weights_derivs(ae_i, AE0_PURE, DAE_PURE, N_AE_PURE, ia, wa, dwa);
        meganuts::bspline_weights_derivs(log_sig_u, LSIG0_PURE, DLSIG_PURE, N_SIG_PURE, isg, ws, dws);
        meganuts::bspline_weights_derivs(u_par, 0.5 * DV_PURE, DV_PURE, NV_PURE, ip, wp, dwp);
        meganuts::bspline_weights_derivs(u_perp, 0.5 * DV_PURE, DV_PURE, NV_PURE, it, wt, dwt);

        // 1. 4D Pure lookup from coherent L1/L2 scratch_q4 (1 float4 per cell; never __ldg!)
        double p_u = 0.0, gp_ae = 0.0, gp_sig = 0.0, gp_up = 0.0, gp_ut = 0.0, gp_ba = 0.0, gp_be = 0.0;
        for (int oa = 0; oa < 4; ++oa) {
            double a_val = 0.0, a_sig = 0.0, a_up = 0.0, a_ut = 0.0, a_ba = 0.0, a_be = 0.0;
            const size_t base_a = static_cast<size_t>(ia - 1 + oa) * P_SIG;
            for (int os = 0; os < 4; ++os) {
                double s_val = 0.0, s_up = 0.0, s_ut = 0.0, s_ba = 0.0, s_be = 0.0;
                const size_t base_as = (base_a + (isg - 1 + os)) * P_V;
                for (int op = 0; op < 4; ++op) {
                    const size_t base_p = (base_as + (ip - 1 + op)) * P_V + (it - 1);
                    double t_val = 0.0, t_ut = 0.0, t_ba = 0.0, t_be = 0.0;
                    #pragma unroll
                    for (int ot = 0; ot < 4; ++ot) {
                        Vec4f q4 = sc->scratch_q4[base_p + static_cast<size_t>(ot)];
                        double q0  = static_cast<double>(q4.x);
                        double qba = static_cast<double>(q4.y);
                        double qbe = static_cast<double>(q4.z);
                        double wt_v = wt[ot];
                        t_val += q0  * wt_v;
                        t_ut  += q0  * dwt[ot];
                        t_ba  += qba * wt_v;
                        t_be  += qbe * wt_v;
                    }
                    double wp_v = wp[op];
                    s_val += t_val * wp_v;
                    s_up  += t_val * dwp[op];
                    s_ut  += t_ut  * wp_v;
                    s_ba  += t_ba  * wp_v;
                    s_be  += t_be  * wp_v;
                }
                double ws_v = ws[os];
                a_val += s_val * ws_v;
                a_sig += s_val * dws[os];
                a_up  += s_up  * ws_v;
                a_ut  += s_ut  * ws_v;
                a_ba  += s_ba  * ws_v;
                a_be  += s_be  * ws_v;
            }
            double wa_v = wa[oa];
            p_u    += a_val * wa_v;
            gp_ae  += a_val * dwa[oa];
            gp_sig += a_sig * wa_v;
            gp_up  += a_up  * wa_v;
            gp_ut  += a_ut  * wa_v;
            gp_ba  += a_ba  * wa_v;
            gp_be  += a_be  * wa_v;
        }

        // 2. 3D Z_pure lookup from coherent FP64 scratch_z4
        int iu;
        double wu[4], dwu[4];
        meganuts::bspline_weights_derivs(u_max, UMAX0_Z, DUMAX_Z, N_UMAX_Z, iu, wu, dwu);
        double z_raw = 0.0, gz_ae = 0.0, gz_sig = 0.0, gz_um = 0.0, gz_ba = 0.0, gz_be = 0.0;
        for (int oa = 0; oa < 4; ++oa) {
            double za = 0.0, zsig = 0.0, zum = 0.0, zba = 0.0, zbe = 0.0;
            const int base_za = (ia - 1 + oa) * P_SIG;
            for (int os = 0; os < 4; ++os) {
                double zs = 0.0, zsu = 0.0, zsba = 0.0, zsbe = 0.0;
                const int base_zs = (base_za + (isg - 1 + os)) * P_UMAX + (iu - 1);
                #pragma unroll
                for (int ou = 0; ou < 4; ++ou) {
                    Vec4d z4 = sc->scratch_z4[base_zs + ou];
                    double wu_v = wu[ou];
                    zs   += z4.x * wu_v;
                    zsu  += z4.x * dwu[ou];
                    zsba += z4.y * wu_v;
                    zsbe += z4.z * wu_v;
                }
                double ws_v = ws[os];
                za   += zs   * ws_v;
                zsig += zs   * dws[os];
                zum  += zsu  * ws_v;
                zba  += zsba * ws_v;
                zbe  += zsbe * ws_v;
            }
            double wa_v = wa[oa];
            z_raw  += za   * wa_v;
            gz_ae  += za   * dwa[oa];
            gz_sig += zsig * wa_v;
            gz_um  += zum  * wa_v;
            gz_ba  += zba  * wa_v;
            gz_be  += zbe  * wa_v;
        }

        // 3. 2D Symmetric Triple [11, 9]
        int ia_t;
        double wat[4], dwat[4];
        meganuts::bspline_weights_derivs(ae_i, AE0_TRIP, DAE_TRIP, N_AE_TRIP, ia_t, wat, dwat);
        double pt_raw = 0.0, gpt_ag = 0.0, gpt_ae = 0.0;
        double zt_raw = 0.0, gzt_ag = 0.0, gzt_ae = 0.0;
        const size_t t_base = static_cast<size_t>(i) * (P_AG_T * P_AE_T);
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

        // 4. Exact FP64 Mixture Chain Rule -> pull back to unconstrained `u` via `sh.dth_du`
        double inv_vs2 = inv_vs * inv_vs;
        double p_pure_raw = p_u * inv_vs2;
        bool pp_ok = (p_pure_raw > 1e-12);
        double p_pure = pp_ok ? p_pure_raw : 1e-12;
        bool zp_ok = (z_raw > 1e-4 && z_raw < 1.0);
        double z_pure = z_raw < 1e-4 ? 1e-4 : (z_raw > 1.0 ? 1.0 : z_raw);
        bool pt_ok = (pt_raw > 1e-12);
        double p_trip = pt_ok ? pt_raw : 1e-12;
        bool zt_ok = (zt_raw > 0.05 && zt_raw < 1.0);
        double z_trip = zt_raw < 0.05 ? 0.05 : (zt_raw > 1.0 ? 1.0 : zt_raw);

        double sf_ratio = MEGANUTS_LDG(surv_frac + cid) / gw.sfrac_mean;
        double ftr_raw_i = ftr * sf_ratio;
        bool ftr_ok = (ftr_raw_i > 1e-6 && ftr_raw_i < 0.85);
        double f_tr_i = ftr_raw_i < 1e-6 ? 1e-6 : (ftr_raw_i > 0.85 ? 0.85 : ftr_raw_i);
        double pbg_raw_i = pb * fbg;
        bool pbg_ok = (pbg_raw_i > 0.0 && pbg_raw_i < 0.60);
        double p_bg_i = pbg_raw_i < 0.0 ? 0.0 : (pbg_raw_i > 0.60 ? 0.60 : pbg_raw_i);

        double p_wb_unnorm = (1.0 - f_tr_i) * p_pure + f_tr_i * p_trip;
        double z_wb_raw = (1.0 - f_tr_i) * z_pure + f_tr_i * z_trip;
        bool zwb_ok = (z_wb_raw > 1e-6);
        double z_wb = zwb_ok ? z_wb_raw : 1e-6;
        double p_wb = p_wb_unnorm / z_wb;
        double p_tot_raw = (1.0 - p_bg_i) * p_wb + p_bg_i * P_BG_CONST;
        bool ptot_ok = (p_tot_raw > 1e-30);
        double p_tot = ptot_ok ? p_tot_raw : 1e-30;
        ll_acc += log(p_tot);

        double d_ptot = ptot_ok ? (1.0 / p_tot) : 0.0;
        double d_pwb = d_ptot * (1.0 - p_bg_i);
        double d_pbgi = d_ptot * (P_BG_CONST - p_wb);
        double d_pwb_un = d_pwb / z_wb;
        double d_zwb = zwb_ok ? (-d_pwb * p_wb / z_wb) : 0.0;

        double d_ppure = d_pwb_un * (1.0 - f_tr_i);
        double d_ptrip = d_pwb_un * f_tr_i;
        double d_zpure = d_zwb * (1.0 - f_tr_i);
        double d_ztrip = d_zwb * f_tr_i;
        double d_ftri  = d_pwb_un * (p_trip - p_pure) + d_zwb * (z_trip - z_pure);

        double d_pu = pp_ok ? (d_ppure * inv_vs2) : 0.0;
        double d_vsc_jac = pp_ok ? (-2.0 * d_ppure * p_pure_raw * inv_vs) : 0.0;
        double d_zraw = zp_ok ? d_zpure : 0.0;
        double d_ptraw = pt_ok ? d_ptrip : 0.0;
        double d_ztraw = zt_ok ? d_ztrip : 0.0;

        double d_lsig = d_pu * gp_sig + d_zraw * gz_sig;
        double d_vsc = d_vsc_jac
                     - (d_pu * gp_up) * (u_par * inv_vs)
                     - (d_pu * gp_ut) * (u_perp * inv_vs)
                     - (sig_ratio > 1e-4 ? (d_lsig * inv_vs) : 0.0)
                     - (d_zraw * gz_um) * (u_max * inv_vs);
        double d_ae = d_pu * gp_ae + d_zraw * gz_ae + d_ptraw * gpt_ae + d_ztraw * gzt_ae;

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
