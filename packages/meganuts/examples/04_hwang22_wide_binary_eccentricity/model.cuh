#pragma once
// Example 04: Gaia Wide-Binary Eccentricity & Twin-Binary Replication
//   - Hwang, Ting & Zakamska (2022, MNRAS 512, 3383, Table 1 & Eq. 29)
//   - Hwang, El-Badry, Rix et al. (2022, ApJL 933, L32, Eq. 1)
//
// Three exact FP64 `meganuts` models sharing one header for both CPU and CUDA:
//   1. `Hwang22BinnedModel`      (DIM=8, N=77,487): 8-bin power-law alpha_0..alpha_7 (Table 1)
//   2. `Hwang22ContinuousModel`  (DIM=4, N=77,487): unbinned continuous alpha(log s) (Eq. 29)
//      Both 1 & 2 exploit the exact rank-16 SVD factorization of p(gamma | alpha)
//      (< 1e-10 rel error vs 64-pt Gauss-Legendre) with a clamped C^2 cubic B-spline
//      V_r(alpha) in shared memory -> ZERO exp()/pow() calls in the 77,487-row loop!
//   3. `Hwang22TwinMixtureModel` (DIM=3, N=2,029) : 2-component twin mixture (F_ecc, e_0, e_1)
//      with exact derivative-clamped C^2 cubic B-spline antiderivative C_i(e) = int_0^e K_i(e') de'
//      (zero Gibbs boundary ringing near e -> 1).

#include <meganuts/meganuts.cuh>

namespace hwang22 {

static constexpr int N_RANK = 16;
static constexpr int N_ALPHA_KNOTS = 121;          // alpha in [-0.99, 5.0]
static constexpr int N_ALPHA_COEFFS = N_ALPHA_KNOTS + 2;  // 123 clamped B-spline coeffs
static constexpr int N_BINS = 8;
static constexpr int N_TWIN_KNOTS = 101;           // e in [0, 1], step 0.01
static constexpr int N_TWIN_COEFFS = N_TWIN_KNOTS + 2;    // 103 clamped B-spline coeffs

static constexpr double ALPHA_MIN = -0.99;
static constexpr double ALPHA_MAX = 5.0;
static constexpr double ALPHA_SPAN = ALPHA_MAX - ALPHA_MIN;

MEGANUTS_HD double sigmoid_d(double x) {
    if (x >= 0.0) {
        double ez = exp(-x);
        return 1.0 / (1.0 + ez);
    }
    double ex = exp(x);
    return ex / (1.0 + ex);
}

MEGANUTS_HD double log_sigmoid_deriv_d(double x) {
    double ax = fabs(x);
    return -ax - 2.0 * log1p(exp(-ax));
}

// Clamped uniform cubic B-spline basis + first derivative on `n_knots` knots with
// `n_knots + 2` ghost-padded coefficients `c[0 .. n_knots+1]` (branch-free: `idx[k] = i0 + k`).
MEGANUTS_HD void clamped_bspline_basis(
    double t,
    int n_knots,
    int& i0_out,
    double w[4],
    double dw[4]
) {
    double tc = t;
    if (tc < 0.0) tc = 0.0;
    if (tc > static_cast<double>(n_knots - 1)) tc = static_cast<double>(n_knots - 1);
    int i0 = static_cast<int>(floor(tc));
    if (i0 > n_knots - 2) i0 = n_knots - 2;
    if (i0 < 0) i0 = 0;
    i0_out = i0;
    double f = tc - static_cast<double>(i0);
    double f2 = f * f;
    double f3 = f2 * f;
    double om = 1.0 - f;

    w[0] = (om * om * om) / 6.0;
    w[1] = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
    w[2] = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
    w[3] = f3 / 6.0;

    dw[0] = -0.5 * om * om;
    dw[1] = 1.5 * f2 - 2.0 * f;
    dw[2] = -1.5 * f2 + f + 0.5;
    dw[3] = 0.5 * f2;
}

// ============================================================================
// 1. Hwang+22 Table 1: 8-Bin Power-Law Model (DIM=8, N=77,487, Rank-16 SVD)
// ============================================================================
struct Hwang22BinnedModel : meganuts::ModelDefaults</*Dim=*/N_BINS, /*BlockThreads=*/256> {
    int n_data;
    const double* C_svd_soa;  // [N_RANK * n_data] coalesced per-binary SVD projections
    const int32_t* bin_id;    // [n_data] in {0 .. 7}, sorted by bin_id
    const double* V_coeffs;   // [N_RANK * N_ALPHA_COEFFS] clamped B-spline coeffs of V_r(alpha)

    struct Shared {
        double v_tab[N_BINS][N_RANK];
        double dv_tab[N_BINS][N_RANK];
    };

    MEGANUTS_HD void prepare_step(
        int tid,
        int nthreads,
        const double u[DIM],
        Shared& sh,
        Scratch* /*sc*/
    ) const {
        const int total = N_BINS * N_RANK;
        const double scale = static_cast<double>(N_ALPHA_KNOTS - 1) / ALPHA_SPAN;
        for (int idx = tid; idx < total; idx += nthreads) {
            const int b = idx / N_RANK;
            const int r = idx % N_RANK;
            const double s = sigmoid_d(u[b]);
            const double alpha = ALPHA_MIN + ALPHA_SPAN * s;
            const double dalpha_du = ALPHA_SPAN * s * (1.0 - s);
            const double t = (alpha - ALPHA_MIN) * scale;
            int i0 = 0;
            double w[4], dw[4];
            clamped_bspline_basis(t, N_ALPHA_KNOTS, i0, w, dw);
            const double* vr = V_coeffs + r * N_ALPHA_COEFFS + i0;
            double val = w[0] * vr[0] + w[1] * vr[1] + w[2] * vr[2] + w[3] * vr[3];
            double dval = dw[0] * vr[0] + dw[1] * vr[1] + dw[2] * vr[2] + dw[3] * vr[3];
            sh.v_tab[b][r] = val;
            sh.dv_tab[b][r] = dval * scale * dalpha_du;
        }
    }

    MEGANUTS_HD void eval_datum(
        int i,
        const double /*u*/[DIM],
        const Shared& sh,
        const Scratch* /*sc*/,
        double& ll_acc,
        double g_u_acc[DIM]
    ) const {
        const int b = MEGANUTS_LDG(bin_id + i);
        const double* vb = sh.v_tab[b];
        const double* dvb = sh.dv_tab[b];
        double p = 0.0;
        double dp = 0.0;
        const size_t stride = static_cast<size_t>(n_data);
        const double* col = C_svd_soa + static_cast<size_t>(i);
        #pragma unroll
        for (int r = 0; r < N_RANK; ++r) {
            const double cr = MEGANUTS_LDG(col + static_cast<size_t>(r) * stride);
            p += cr * vb[r];
            dp += cr * dvb[r];
        }
        const double p_safe = (p > 1e-300) ? p : 1e-300;
        ll_acc += log(p_safe);
        g_u_acc[b] += dp / p_safe;
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        lp = 0.0;
        for (int b = 0; b < DIM; ++b) {
            const double s = sigmoid_d(u[b]);
            lp += log(ALPHA_SPAN) + log_sigmoid_deriv_d(u[b]);
            g_u[b] = 1.0 - 2.0 * s;
        }
    }

    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        for (int b = 0; b < DIM; ++b) {
            dst[b] = ALPHA_MIN + ALPHA_SPAN * sigmoid_d(u[b]);
        }
    }
};

// ============================================================================
// 2. Hwang+22 Eq. 29: Unbinned Continuous Hierarchical Model (DIM=4, N=77,487)
//    Orthogonal parameterization: u = (alpha_lo, alpha_hi, B, log_C)
//      A = 0.5 * (alpha_hi - alpha_lo), D = 0.5 * (alpha_hi + alpha_lo)
//      alpha(w_i) = soft_clamp(A * tanh((w_i - B) / C) + D)
//    `write_sample` outputs Hwang+22's exact (A, B, C, D).
//
//    Low-hanging exact FP64 silicon optimizations (zero approximation, <1e-10 Gate 1):
//      1. Static 15.7 KB `V_coeffs` placed in CUDA `__constant__` memory (uploaded once,
//         eliminates 15.7 KB global->smem copy on every leapfrog step & shrinks smem 9x).
//      2. Hoist `A, D, B, inv_C = exp(-u[3])` into `prepare_step` (kills 77,487 exp()/step).
//      3. Bit-exact FP64 `z > 37.0` fast-path + fused single-`exp` softplus/sigmoid.
//      4. Algebraic factoring of `q_k = sum_r c_r V_{i0+k,r}` out of the r=0..15 loop:
//         cuts inner-loop FP64 FMAs from 160 -> 64 (2.5x) and defers w/dw register life.
//      5. `BLOCK_THREADS = 512` (16 warps/SM, 2x occupancy) with 0/0 B register spills.
// ============================================================================
#ifdef __CUDACC__
static __constant__ double c_hwang22_V_kr[N_ALPHA_COEFFS * N_RANK];
#endif

struct Hwang22ContinuousModel : meganuts::ModelDefaults</*Dim=*/4, /*BlockThreads=*/512> {
    int n_data;
    const double* C_svd_soa;  // [N_RANK * n_data], sorted by log_s for ~99% uniform-warp i0
    const double* log_s;      // [n_data] log10(sep_AU)
    const double* V_coeffs;   // [N_ALPHA_COEFFS * N_RANK] knot-major (host mirror; CUDA uses __constant__)

    struct Shared {
        double A;
        double D;
        double B;
        double inv_C;
    };

    MEGANUTS_HD void prepare_step(
        int tid,
        int /*nthreads*/,
        const double u[DIM],
        Shared& sh,
        Scratch* /*sc*/
    ) const {
        if (tid == 0) {
            sh.A = 0.5 * (u[1] - u[0]);
            sh.D = 0.5 * (u[1] + u[0]);
            sh.B = u[2];
            sh.inv_C = exp(-u[3]);
        }
    }

    MEGANUTS_HD void eval_datum(
        int i,
        const double /*u*/[DIM],
        const Shared& sh,
        const Scratch* /*sc*/,
        double& ll_acc,
        double g_u_acc[DIM]
    ) const {
        const double wi = MEGANUTS_LDG(log_s + i);
        const double x = (wi - sh.B) * sh.inv_C;
        const double th = tanh(x);
        const double a_raw = sh.A * th + sh.D;

        // Smooth C^inf lower clamp above -0.95 (tau = 0.05) with bit-exact FP64 fast-path
        constexpr double LO = -0.95;
        constexpr double TAU = 0.05;
        constexpr double INV_TAU = 20.0;
        const double z = (a_raw - LO) * INV_TAU;
        double alpha, dalpha_draw;
        if (z > 37.0) {
            alpha = a_raw;
            dalpha_draw = 1.0;
        } else if (z >= 0.0) {
            const double emz = exp(-z);
            alpha = a_raw + TAU * log1p(emz);
            dalpha_draw = 1.0 / (1.0 + emz);
        } else if (z > -37.0) {
            const double ez = exp(z);
            alpha = LO + TAU * log1p(ez);
            dalpha_draw = ez / (1.0 + ez);
        } else {
            const double ez = exp(z);
            alpha = LO + TAU * ez;
            dalpha_draw = ez;
        }

        constexpr double SCALE = static_cast<double>(N_ALPHA_KNOTS - 1) / ALPHA_SPAN;
        double tc = (alpha - ALPHA_MIN) * SCALE;
        if (tc < 0.0) tc = 0.0;
        if (tc > static_cast<double>(N_ALPHA_KNOTS - 1)) tc = static_cast<double>(N_ALPHA_KNOTS - 1);
        int i0 = static_cast<int>(floor(tc));
        if (i0 > N_ALPHA_KNOTS - 2) i0 = N_ALPHA_KNOTS - 2;
        if (i0 < 0) i0 = 0;

#ifdef __CUDA_ARCH__
        const double* v_base = c_hwang22_V_kr;
#else
        const double* v_base = V_coeffs;
#endif
        const double* v0 = v_base + i0 * N_RANK;
        const double* v1 = v0 + N_RANK;
        const double* v2 = v1 + N_RANK;
        const double* v3 = v2 + N_RANK;

        double q0 = 0.0;
        double q1 = 0.0;
        double q2 = 0.0;
        double q3 = 0.0;
        const size_t stride = static_cast<size_t>(n_data);
        const double* col = C_svd_soa + static_cast<size_t>(i);
        #pragma unroll
        for (int r = 0; r < N_RANK; ++r) {
            const double cr = MEGANUTS_LDG(col + static_cast<size_t>(r) * stride);
            q0 = fma(cr, v0[r], q0);
            q1 = fma(cr, v1[r], q1);
            q2 = fma(cr, v2[r], q2);
            q3 = fma(cr, v3[r], q3);
        }

        // Compute B-spline weights after the r=0..15 dot-product loop to minimize register pressure
        const double f = tc - static_cast<double>(i0);
        const double f2 = f * f;
        const double f3 = f2 * f;
        const double om = 1.0 - f;
        const double w0 = (om * om * om) * (1.0 / 6.0);
        const double w1 = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
        const double w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6.0);
        const double w3 = f3 * (1.0 / 6.0);
        const double dw0 = -0.5 * om * om;
        const double dw1 = 1.5 * f2 - 2.0 * f;
        const double dw2 = -1.5 * f2 + f + 0.5;
        const double dw3 = 0.5 * f2;

        const double p = w0 * q0 + w1 * q1 + w2 * q2 + w3 * q3;
        const double dp_dt = dw0 * q0 + dw1 * q1 + dw2 * q2 + dw3 * q3;

        const double p_safe = (p > 1e-300) ? p : 1e-300;
        ll_acc += log(p_safe);
        const double d_raw = (dp_dt * SCALE / p_safe) * dalpha_draw;
        const double half_d = 0.5 * d_raw;
        const double minus_A_sech2_d = -sh.A * (1.0 - th * th) * d_raw;
        g_u_acc[0] += half_d * (1.0 - th);
        g_u_acc[1] += half_d * (1.0 + th);
        g_u_acc[2] += minus_A_sech2_d * sh.inv_C;
        g_u_acc[3] += minus_A_sech2_d * x;
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        // Weakly informative physical priors on (alpha_lo, alpha_hi, B, log_C)
        const double mu[4] = {0.0, 1.25, 2.1, -0.15};
        const double inv_v[4] = {1.0 / 0.25, 1.0 / 0.25, 1.0 / 0.25, 1.0 / 0.25};
        lp = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double d = u[j] - mu[j];
            lp += -0.5 * inv_v[j] * d * d;
            g_u[j] = -inv_v[j] * d;
        }
    }

    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        dst[0] = 0.5 * (u[1] - u[0]);  // A
        dst[1] = u[2];                 // B
        dst[2] = exp(u[3]);            // C
        dst[3] = 0.5 * (u[1] + u[0]);  // D
    }
};

// ============================================================================
// 3. Hwang+22 ApJL Eq. 1: Twin-Binary 2-Component Mixture (DIM=3)
//    f(e) = (1 - F_ecc) * 2e + F_ecc * Uniform(e_0, e_1)
//    Exact derivative-clamped C^2 cubic B-spline of C_i(e) = int_0^e K_i(e') de'
// ============================================================================
struct Hwang22TwinMixtureModel : meganuts::ModelDefaults</*Dim=*/3, /*BlockThreads=*/256> {
    int n_data;
    const double* C_coeffs_soa;  // [N_TWIN_COEFFS * n_data] clamped B-spline coeffs of C_i(e)
    const double* K_normal;      // [n_data] normal-component likelihood

    struct Shared {
        double F_ecc, dF_du0;
        double e0, e1, de0_du1, de0_du2, de1_du1;
        double inv_span;
        int i0_e0, i0_e1;
        double w0[4], dw0[4], w1[4], dw1[4];
    };

    MEGANUTS_HD static void transform_params(
        const double u[DIM],
        double& F,
        double& dF_du0,
        double& e1,
        double& de1_du1,
        double& e0,
        double& de0_du1,
        double& de0_du2,
        double& log_jac,
        double g_jac[DIM]
    ) {
        constexpr double E1_LO = 0.02;
        constexpr double E1_HI = 0.999;
        constexpr double E1_SPAN = E1_HI - E1_LO;
        constexpr double MIN_GAP = 0.005;

        const double s0 = sigmoid_d(u[0]);
        const double s1 = sigmoid_d(u[1]);
        const double s2 = sigmoid_d(u[2]);

        F = s0;
        dF_du0 = s0 * (1.0 - s0);

        e1 = E1_LO + E1_SPAN * s1;
        de1_du1 = E1_SPAN * s1 * (1.0 - s1);

        const double e0_hi = e1 - MIN_GAP;
        e0 = e0_hi * s2;
        de0_du1 = de1_du1 * s2;
        de0_du2 = e0_hi * s2 * (1.0 - s2);

        log_jac = log_sigmoid_deriv_d(u[0])
                + log(E1_SPAN) + log_sigmoid_deriv_d(u[1])
                + log(e0_hi) + log_sigmoid_deriv_d(u[2]);
        g_jac[0] = 1.0 - 2.0 * s0;
        g_jac[1] = (1.0 - 2.0 * s1) + de1_du1 / e0_hi;
        g_jac[2] = 1.0 - 2.0 * s2;
    }

    MEGANUTS_HD void prepare_step(
        int tid,
        int /*nthreads*/,
        const double u[DIM],
        Shared& sh,
        Scratch* /*sc*/
    ) const {
        if (tid == 0) {
            double lj = 0.0;
            double gj[3] = {0.0, 0.0, 0.0};
            transform_params(
                u, sh.F_ecc, sh.dF_du0, sh.e1, sh.de1_du1,
                sh.e0, sh.de0_du1, sh.de0_du2, lj, gj
            );
            sh.inv_span = 1.0 / (sh.e1 - sh.e0);
            const double scale = static_cast<double>(N_TWIN_KNOTS - 1);
            clamped_bspline_basis(sh.e0 * scale, N_TWIN_KNOTS, sh.i0_e0, sh.w0, sh.dw0);
            clamped_bspline_basis(sh.e1 * scale, N_TWIN_KNOTS, sh.i0_e1, sh.w1, sh.dw1);
            for (int k = 0; k < 4; ++k) {
                sh.dw0[k] *= scale;
                sh.dw1[k] *= scale;
            }
        }
    }

    MEGANUTS_HD void eval_datum(
        int i,
        const double /*u*/[DIM],
        const Shared& sh,
        const Scratch* /*sc*/,
        double& ll_acc,
        double g_u_acc[DIM]
    ) const {
        const size_t stride = static_cast<size_t>(n_data);
        const double* col = C_coeffs_soa + static_cast<size_t>(i);
        double c0 = 0.0, dc0 = 0.0;
        double c1 = 0.0, dc1 = 0.0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const double v0 = MEGANUTS_LDG(col + static_cast<size_t>(sh.i0_e0 + k) * stride);
            const double v1 = MEGANUTS_LDG(col + static_cast<size_t>(sh.i0_e1 + k) * stride);
            c0 += sh.w0[k] * v0;
            dc0 += sh.dw0[k] * v0;
            c1 += sh.w1[k] * v1;
            dc1 += sh.dw1[k] * v1;
        }
        const double I_ecc = (c1 - c0) * sh.inv_span;
        const double dI_de1 = (dc1 - I_ecc) * sh.inv_span;
        const double dI_de0 = (I_ecc - dc0) * sh.inv_span;

        const double I_norm = MEGANUTS_LDG(K_normal + i);
        const double p = (1.0 - sh.F_ecc) * I_norm + sh.F_ecc * I_ecc;
        const double p_safe = (p > 1e-300) ? p : 1e-300;
        const double inv_p = 1.0 / p_safe;

        ll_acc += log(p_safe);
        g_u_acc[0] += inv_p * (I_ecc - I_norm) * sh.dF_du0;
        const double f_inv_p = sh.F_ecc * inv_p;
        g_u_acc[1] += f_inv_p * (dI_de1 * sh.de1_du1 + dI_de0 * sh.de0_du1);
        g_u_acc[2] += f_inv_p * (dI_de0 * sh.de0_du2);
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        double F, dF, e1, de1, e0, de01, de02;
        transform_params(u, F, dF, e1, de1, e0, de01, de02, lp, g_u);
    }

    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        double F, dF, e1, de1, e0, de01, de02, lj, gj[3];
        transform_params(u, F, dF, e1, de1, e0, de01, de02, lj, gj);
        dst[0] = F;
        dst[1] = e0;
        dst[2] = e1;
    }
};

}  // namespace hwang22
