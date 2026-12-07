#pragma once
// Portable host/device macros, numerically stable math primitives, parameter bijectors,
// uniform cubic B-spline basis evaluation, and 16-byte aligned read-only float4 loaders.

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define MEGANUTS_HD __host__ __device__ __forceinline__
#else
#define MEGANUTS_HD inline
#endif

// Read-only cache hint (__ldg on CUDA device; plain dereference on CPU).
// IMPORTANT: Never use MEGANUTS_LDG on scratchpad memory written earlier in the same kernel launch,
// because the read-only texture cache is not coherent with in-kernel global writes.
#ifdef __CUDA_ARCH__
#define MEGANUTS_LDG(ptr) __ldg(ptr)
#else
#define MEGANUTS_LDG(ptr) (*(ptr))
#endif

namespace meganuts {

static constexpr double PI = 3.14159265358979323846;

template <int DIM>
MEGANUTS_HD void copy_vec(const double src[DIM], double dst[DIM]) {
    #pragma unroll
    for (int j = 0; j < DIM; ++j) {
        dst[j] = src[j];
    }
}

MEGANUTS_HD bool is_finite_d(double x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Numerically stable log(exp(a) + exp(b)) handling -INFINITY cleanly.
MEGANUTS_HD double logaddexp_d(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double hi = (a > b) ? a : b;
    double lo = (a > b) ? b : a;
    return hi + log1p(exp(lo - hi));
}

// Overflow-safe log(1 + exp(x)).
MEGANUTS_HD double softplus_d(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

// Box-constrained logistic bijector: maps unconstrained `u` in (-inf, +inf) -> `theta` in (lo, hi).
// Outputs:
//   - theta:      lo + (hi - lo) * sigmoid(u)
//   - dtheta_du:  d(theta)/du = (hi - lo) * s * (1 - s)
//   - dlj_du:     d(log |d(theta)/du|) / du = 1 - 2*s
//   - log_det_j:  accumulates log |d(theta)/du| (for change-of-variables density)
MEGANUTS_HD void biject_box(
    double u,
    double lo,
    double hi,
    double& theta,
    double& dtheta_du,
    double& dlj_du,
    double& log_det_j
) {
    double s = 1.0 / (1.0 + exp(-u));
    double span = hi - lo;
    theta = lo + span * s;
    dtheta_du = span * s * (1.0 - s);
    dlj_du = 1.0 - 2.0 * s;
    log_det_j += log(span) - softplus_d(-u) - softplus_d(u);
}

// Positive exponential bijector: maps unconstrained `u` -> `theta = exp(u) > 0`.
MEGANUTS_HD void biject_exp(
    double u,
    double& theta,
    double& dtheta_du,
    double& dlj_du,
    double& log_det_j
) {
    theta = exp(u);
    dtheta_du = theta;
    dlj_du = 1.0;
    log_det_j += u;
}

// Exact C^2 uniform cubic B-spline basis weights `w[4]` and analytical derivatives `dw[4]` wrt `x`.
// Assumes the knot table has 2 boundary-replicated padding knots on each side (`n_knots + 4` total),
// returning `idx_p2` such that the 4 active control points are `table[idx_p2 - 1 + k]` for `k = 0..3`.
MEGANUTS_HD void bspline_weights_derivs(
    double x,
    double x0,
    double dx,
    int n_knots,
    int& idx_p2,
    double w[4],
    double dw[4]
) {
    double raw = (x - x0) / dx;
    double hi = static_cast<double>(n_knots - 1) - 1e-7;
    bool inside_domain = (raw > 0.0) && (raw < hi);
    double clamped = (raw < 0.0) ? 0.0 : ((raw > hi) ? hi : raw);

    int cell = static_cast<int>(floor(clamped));
    double t = clamped - static_cast<double>(cell);
    double om = 1.0 - t;
    double t2 = t * t;
    double t3 = t2 * t;
    constexpr double inv6 = 1.0 / 6.0;

    w[0] = (om * om * om) * inv6;
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) * inv6;
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * inv6;
    w[3] = t3 * inv6;

    double inv_dx = inside_domain ? (1.0 / dx) : 0.0;
    dw[0] = (-0.5 * om * om) * inv_dx;
    dw[1] = (1.5 * t2 - 2.0 * t) * inv_dx;
    dw[2] = (-1.5 * t2 + t + 0.5) * inv_dx;
    dw[3] = (0.5 * t2) * inv_dx;
    idx_p2 = cell + 2;
}

// Scalar-register selector for length-4 B-spline weight arrays inside non-unrolled outer loops.
// Indexing `w[o]` by a runtime loop variable `o` forces `nvcc` SROA to abort and spill `double w[4]`
// to local stack memory (`STL`/`LDL`, causing 32x L2 sector amplification on Ampere/Hopper).
// Reading only constant indices `0..3` compiles to 3 1-cycle `SEL` instructions with 0 B spills.
MEGANUTS_HD double bspline_pick4(int idx, const double a[4]) {
    return (idx < 2) ? ((idx == 0) ? a[0] : a[1])
                     : ((idx == 2) ? a[2] : a[3]);
}

#ifdef __CUDACC__
// Extract 4 contiguous floats `row[offset .. offset+3]` from a 16-byte-aligned `float4` row
// using at most two 128-bit `LDG.E.128` instructions (vs. four unaligned 32-bit loads).
// Pad your innermost table dimension to a multiple of 4 floats (e.g. 9 -> 12) to use this helper.
__device__ __forceinline__ void load_4_aligned_ro(
    const float4* __restrict__ row4,
    int offset,
    float& v0,
    float& v1,
    float& v2,
    float& v3
) {
    const int quad_idx = offset >> 2;
    const int lane_rem = offset & 3;
    float4 a = __ldg(row4 + quad_idx);
    if (lane_rem == 0) {
        v0 = a.x; v1 = a.y; v2 = a.z; v3 = a.w;
    } else {
        float4 b = __ldg(row4 + quad_idx + 1);
        if (lane_rem == 1) {
            v0 = a.y; v1 = a.z; v2 = a.w; v3 = b.x;
        } else if (lane_rem == 2) {
            v0 = a.z; v1 = a.w; v2 = b.x; v3 = b.y;
        } else {
            v0 = a.w; v1 = b.x; v2 = b.y; v3 = b.z;
        }
    }
}
#endif

}  // namespace meganuts
