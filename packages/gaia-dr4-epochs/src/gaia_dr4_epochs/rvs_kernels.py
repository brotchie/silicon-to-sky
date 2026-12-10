"""Pure NumPy/SciPy raw-epoch RVS (Student-t nu=4 jitter, linear slope, vbroad, Fisher K_1sigma)."""

from __future__ import annotations

import math

import numpy as np

from .constants import DAYS_PER_YEAR, REF_EPOCH_DAY, RV_BIT_OUTLIER_PROB, RV_BIT_UNRELIABLE, RV_SENS_PERIODS_D, TWO_PI


def student_t_wls(
    X: np.ndarray, y: np.ndarray, sig: np.ndarray, nu: float = 4.0, n_iter: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iteratively reweighted Student-t (`nu`) linear regression.

    Minimizes the negative Student-t log-likelihood via exact EM/IRLS updates
    `w_i = ((nu + 1) / (nu + (r_i / sig_i)^2)) / sig_i^2`, returning `(beta, residuals, final_weights)`.
    """
    inv_v = 1.0 / np.maximum(sig, 1e-6) ** 2
    w = inv_v.copy()
    p = X.shape[1]
    eye = 1e-12 * np.eye(p)
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(n_iter):
        Xw = X * w[:, None]
        G = X.T @ Xw + eye
        beta = np.linalg.solve(G, Xw.T @ y)
        r = y - X @ beta
        u2 = (r * r) * inv_v
        w = inv_v * (nu + 1.0) / (nu + u2)
    return beta, y - X @ beta, w


def fit_rv_epochs(
    t_days: np.ndarray,
    rv: np.ndarray,
    err: np.ndarray,
    inv_reason: np.ndarray,
    sb2_flag: np.ndarray,
    out_prob: np.ndarray,
    em_flag: np.ndarray,
    vbroad: np.ndarray,
    vbroad_err: np.ndarray,
    vbroad_inv: np.ndarray,
    allow_bit9_outlier: bool = False,
) -> dict[str, float]:
    """Fit per-transit Gaia DR4 RVS radial velocities and line-broadening time series for one star.

    Executes four analytical stages:
      1. DR4 bitmask hygiene: keeps strictly clean (`invalid_reason == 0`) transits by default
         (rejecting `bit 9 = 512` outlier-probability transits unless `allow_bit9_outlier=True`,
         and always rejecting `bit 62` unreliable epochs), while summarizing `vbroad` variability.
      2. Constant-RV Gaussian WLS + heavy-tailed Student-t (`nu = 4`) excess (`rv_t4_excess`)
         and MAD-deconvolved RV jitter (`rv_jitter_kms`).
      3. Student-t (`nu = 4`) linear RV acceleration (`km/s/yr`) fit (`rv_slope_snr`, `rv_dchi2_slope_t4`),
         requiring baseline `span_yr > 0.25` to report nonzero slope SNR.
      4. Per-star circular-orbit Fisher matrix `G_p` across `RV_SENS_PERIODS_D` (`10..3000 d`),
         yielding 1-sigma semi-amplitude sensitivity `K_1sigma(P)` [km/s].
    """
    # ------------------------------------------------------------------
    # Stage 1: DR4 RVS transit bitmask hygiene & vbroad variability
    # ------------------------------------------------------------------
    n_raw = len(rv)
    inv64 = np.asarray(inv_reason, dtype=np.int64)
    base_ok = np.isfinite(t_days) & np.isfinite(rv) & np.isfinite(err) & (err > 0.0) & (np.abs(rv) < 350.0)
    good_b0 = base_ok & (inv64 == 0)
    good = base_ok & ((inv64 == 0) | (inv64 == RV_BIT_OUTLIER_PROB)) if allow_bit9_outlier else good_b0
    n_good = int(np.sum(good))
    n_good_b0 = int(np.sum(good_b0))
    n_inv512 = int(np.sum(base_ok & (inv64 == RV_BIT_OUTLIER_PROB)))
    n_bit62_rejected = int(np.sum(base_ok & (inv64 >= 0) & ((inv64 & RV_BIT_UNRELIABLE) != 0)))

    vb_good = np.isfinite(vbroad) & np.isfinite(vbroad_err) & (vbroad_err > 0.0) & (vbroad_inv == 0)
    n_vb = int(np.sum(vb_good))
    if n_vb >= 3:
        vb_g = vbroad[vb_good]
        vbe_g = vbroad_err[vb_good]
        vb_med = float(np.median(vb_g))
        vb_mad = float(1.4826 * np.median(np.abs(vb_g - vb_med)))
        vb_std_over_err = float(np.std(vb_g, ddof=1) / max(math.sqrt(float(np.mean(vbe_g**2))), 1e-4))
    else:
        vb_med = float(np.median(vbroad[vb_good])) if n_vb > 0 else np.nan
        vb_mad = np.nan
        vb_std_over_err = np.nan

    out: dict[str, float] = {
        "rv_n_raw": n_raw,
        "rv_n_good": n_good,
        "rv_n_good_b0": n_good_b0,
        "rv_n_bit62_rej": n_bit62_rejected,
        "rv_span_yr": np.nan,
        "rv_med": np.nan,
        "rv_t4_mean": np.nan,
        "rv_std": np.nan,
        "rv_mad": np.nan,
        "rv_iqr": np.nan,
        "rv_rms_err": np.nan,
        "rv_chi2_dof": np.nan,
        "rv_t4_rchi2": np.nan,
        "rv_t4_excess": np.nan,
        "rv_t4_excess_b0": np.nan,
        "rv_jitter_kms": np.nan,
        "rv_slope_kmsyr": np.nan,
        "rv_slope_err": np.nan,
        "rv_slope_snr": np.nan,
        "rv_dchi2_slope_t4": np.nan,
        "rv_n_inv512": n_inv512,
        "rv_sb2_frac": float(np.mean(sb2_flag[good])) if n_good > 0 else 0.0,
        "rv_out_frac": float(np.mean(out_prob[good] > 0.5)) if n_good > 0 else 0.0,
        "rv_em_frac": float(np.mean(em_flag[good])) if n_good > 0 else 0.0,
        "vbroad_n_valid": n_vb,
        "vbroad_med": vb_med,
        "vbroad_mad": vb_mad,
        "vbroad_std_over_err": vb_std_over_err,
    }
    for p_d in RV_SENS_PERIODS_D:
        out[f"rv_sens_k_{int(p_d)}d"] = np.nan

    if n_good < 3:
        return out

    # ------------------------------------------------------------------
    # Stage 2: Constant-RV WLS, Student-t (nu=4) excess & RV jitter
    # ------------------------------------------------------------------
    t_g = t_days[good]
    dt_yr = (t_g - REF_EPOCH_DAY) / DAYS_PER_YEAR
    v_g = rv[good]
    e_g = err[good]
    inv_v = 1.0 / (e_g * e_g)

    span_yr = float(np.max(dt_yr) - np.min(dt_yr))
    med_v = float(np.median(v_g))
    std_v = float(np.std(v_g, ddof=1))
    mad_v = float(1.4826 * np.median(np.abs(v_g - med_v)))
    q75, q25 = np.percentile(v_g, [75.0, 25.0])
    iqr_v = float(0.7413 * (q75 - q25))
    rms_e = float(math.sqrt(float(np.mean(e_g * e_g))))

    w_sum = float(np.sum(inv_v))
    mu_g = float(np.sum(inv_v * v_g) / w_sum)
    r_g = v_g - mu_g
    chi2_const = float(np.sum(inv_v * r_g * r_g))
    dof_c = max(n_good - 1, 1)

    X1 = np.ones((n_good, 1), dtype=np.float64)
    b1_t4, r1_t4, w1_t4 = student_t_wls(X1, v_g, e_g, nu=4.0, n_iter=8)
    u2_1 = (r1_t4 / e_g) ** 2
    t4_rchi2 = float(np.sum(w1_t4 * r1_t4 * r1_t4) / dof_c)
    t4_excess = float(np.mean(np.log1p(u2_1 / 4.0)))
    jitter_kms = float(math.sqrt(max(0.0, mad_v * mad_v - rms_e * rms_e)))

    # ------------------------------------------------------------------
    # Stage 3: Student-t (nu=4) linear RV slope & acceleration SNR
    # ------------------------------------------------------------------
    t_c = dt_yr - float(np.average(dt_yr, weights=inv_v))
    X2 = np.column_stack([np.ones(n_good), t_c])
    b2_t4, r2_t4, w2_t4 = student_t_wls(X2, v_g, e_g, nu=4.0, n_iter=8)
    u2_2 = (r2_t4 / e_g) ** 2
    dchi2_slope_t4 = float(max(0.0, 5.0 * np.sum(np.log1p(u2_1 / 4.0) - np.log1p(u2_2 / 4.0))))

    G2 = X2.T @ (X2 * w2_t4[:, None]) + 1e-12 * np.eye(2)
    dof_2 = max(n_good - 2, 1)
    scale2 = max(float(np.sum(w2_t4 * r2_t4 * r2_t4) / dof_2), 1.0)
    cov2 = np.linalg.inv(G2) * scale2
    slope_err = float(math.sqrt(max(cov2[1, 1], 1e-12)))
    slope_snr = float(abs(b2_t4[1]) / slope_err) if span_yr > 0.25 else 0.0

    # ------------------------------------------------------------------
    # Stage 4: Circular-orbit Fisher semi-amplitude sensitivity K_1sig(P)
    # ------------------------------------------------------------------
    for p_d in RV_SENS_PERIODS_D:
        omega = TWO_PI / p_d
        ph = omega * (t_g - REF_EPOCH_DAY)
        c_p, s_p = np.cos(ph), np.sin(ph)
        Xp = np.column_stack([np.ones(n_good), c_p, s_p])
        Gp = Xp.T @ (Xp * inv_v[:, None]) + 1e-12 * np.eye(3)
        try:
            cov_p = np.linalg.inv(Gp)
            sig_k = math.sqrt(max(0.5 * (cov_p[1, 1] + cov_p[2, 2]), 1e-12))
        except np.linalg.LinAlgError:
            sig_k = np.nan
        out[f"rv_sens_k_{int(p_d)}d"] = float(sig_k)

    t4_excess_b0 = np.nan
    if n_good_b0 >= 3:
        v_b0 = rv[good_b0]
        e_b0 = err[good_b0]
        _, r1_b0, _ = student_t_wls(np.ones((n_good_b0, 1), dtype=np.float64), v_b0, e_b0, nu=4.0, n_iter=6)
        t4_excess_b0 = float(np.mean(np.log1p(((r1_b0 / e_b0) ** 2) / 4.0)))

    out.update(
        {
            "rv_span_yr": span_yr,
            "rv_med": med_v,
            "rv_t4_mean": float(b1_t4[0]),
            "rv_std": std_v,
            "rv_mad": mad_v,
            "rv_iqr": iqr_v,
            "rv_rms_err": rms_e,
            "rv_chi2_dof": chi2_const / dof_c,
            "rv_t4_rchi2": t4_rchi2,
            "rv_t4_excess": t4_excess,
            "rv_t4_excess_b0": t4_excess_b0,
            "rv_jitter_kms": jitter_kms,
            "rv_slope_kmsyr": float(b2_t4[1]),
            "rv_slope_err": slope_err,
            "rv_slope_snr": slope_snr,
            "rv_dchi2_slope_t4": dchi2_slope_t4,
        }
    )
    return out
