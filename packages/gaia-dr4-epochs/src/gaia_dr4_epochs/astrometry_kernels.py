"""Pure NumPy/SciPy raw AGIS along-scan (AL) 5p/7p WLS, Student-t, scan-angle, and Fisher sensitivity kernels."""

from __future__ import annotations

import math

import numpy as np

from .constants import DAYS_PER_YEAR, EA_SENS_PERIODS_YR, TWO_PI
from .rvs_kernels import student_t_wls


def fit_al_epochs(
    t_days: np.ndarray,
    psi_deg: np.ndarray,
    pf: np.ndarray,
    eta: np.ndarray,
    sig_form: np.ndarray,
    sig_eff: np.ndarray,
    pair_pa_deg: float | None = None,
) -> dict[str, float]:
    """Fit per-transit Gaia DR4 AGIS along-scan (AL) astrometric residuals for one star.

    Executes five exact analytical stages:
      1. 5-parameter single-star WLS (`Delta alpha*`, `Delta delta`, `plx`, `pmra`, `pmdec`)
         under both formal CCD centroid errors (`sig_form`) and effective errors (`sig_eff`).
      2. Heavy-tailed Student-t (`nu = 4`) IRLS 5-parameter fit to isolate genuine orbital
         wobble (`ea_t4_excess`, `ea_excess_wobble_mas`) from isolated cosmic-ray/crowding glitches.
      3. 7-parameter orbital acceleration (`+ 0.5 dt^2 ä_alpha*, 0.5 dt^2 ä_delta`) WLS & Student-t
         fits (`ea_dchi2_acc_t4`, `ea_acc_snr_t4`, `ea_acc_amp_masyr2`).
      4. Close-pair PSF scan-angle `2*psi` harmonic regression (`ea_scan_harm_r2`) and companion
         position-angle alignment RMS ratio (`ea_pa_align_ratio`).
      5. Exact Schur-complement Fisher matrix `S(P) = H_oo - H_o5 G_5^{-1} H_o5^T` giving the
         1-sigma astrometric photocentre sensitivity `alpha_1sigma(P)` [mas] across `EA_SENS_PERIODS_YR`
         after marginalizing over the 5 single-star astrometric parameters.
    """
    n_tr = len(eta)
    dt = t_days / DAYS_PER_YEAR
    psi = np.deg2rad(psi_deg)
    s, c = np.sin(psi), np.cos(psi)

    # ------------------------------------------------------------------
    # Stage 1: 5-parameter single-star WLS (formal vs. effective errors)
    # ------------------------------------------------------------------
    X5 = np.column_stack([s, c, pf, dt * s, dt * c])
    w_f = 1.0 / np.maximum(sig_form, 1e-4) ** 2
    w_e = 1.0 / np.maximum(sig_eff, 1e-4) ** 2
    dof5 = max(n_tr - 5, 1)
    dof7 = max(n_tr - 7, 1)

    G5f = X5.T @ (X5 * w_f[:, None]) + 1e-12 * np.eye(5)
    b5f = np.linalg.solve(G5f, (X5 * w_f[:, None]).T @ eta)
    r5f = eta - X5 @ b5f
    chi2_5f = float(np.sum(w_f * r5f * r5f))
    rchi2_form = chi2_5f / dof5
    wrms_form = float(math.sqrt(chi2_5f / float(np.sum(w_f))))

    G5e = X5.T @ (X5 * w_e[:, None]) + 1e-12 * np.eye(5)
    b5e = np.linalg.solve(G5e, (X5 * w_e[:, None]).T @ eta)
    r5e = eta - X5 @ b5e
    chi2_5e = float(np.sum(w_e * r5e * r5e))
    rchi2_eff = chi2_5e / dof5
    wrms_eff = float(math.sqrt(chi2_5e / float(np.sum(w_e))))

    # ------------------------------------------------------------------
    # Stage 2: Robust Student-t (nu=4) 5-parameter fit & AL wobble
    # ------------------------------------------------------------------
    _, r5_t4, w5_t4 = student_t_wls(X5, eta, sig_eff, nu=4.0, n_iter=6)
    u2_5 = (r5_t4 / np.maximum(sig_eff, 1e-4)) ** 2
    t4_rchi2 = float(np.sum(w5_t4 * r5_t4 * r5_t4) / dof5)
    t4_excess = float(np.mean(np.log1p(u2_5 / 4.0)))
    mad_al = float(1.4826 * np.median(np.abs(r5_t4)))
    med_sig_eff = float(np.median(sig_eff))
    excess_wobble_mas = float(math.sqrt(max(0.0, mad_al * mad_al - med_sig_eff * med_sig_eff)))

    # ------------------------------------------------------------------
    # Stage 3: 7-parameter orbital acceleration WLS & Student-t SNR
    # ------------------------------------------------------------------
    X7 = np.column_stack([s, c, pf, dt * s, dt * c, 0.5 * (dt**2) * s, 0.5 * (dt**2) * c])
    G7e = X7.T @ (X7 * w_e[:, None]) + 1e-12 * np.eye(7)
    b7e = np.linalg.solve(G7e, (X7 * w_e[:, None]).T @ eta)
    r7e = eta - X7 @ b7e
    chi2_7e = float(np.sum(w_e * r7e * r7e))
    dchi2_acc_wls = max(0.0, chi2_5e - chi2_7e)

    b7_t4, r7_t4, w7_t4 = student_t_wls(X7, eta, sig_eff, nu=4.0, n_iter=6)
    u2_7 = (r7_t4 / np.maximum(sig_eff, 1e-4)) ** 2
    dchi2_acc_t4 = float(max(0.0, 5.0 * np.sum(np.log1p(u2_5 / 4.0) - np.log1p(u2_7 / 4.0))))

    G7_t4 = X7.T @ (X7 * w7_t4[:, None]) + 1e-12 * np.eye(7)
    scale7 = max(float(np.sum(w7_t4 * r7_t4 * r7_t4) / dof7), 1.0)
    cov7 = np.linalg.inv(G7_t4) * scale7
    a_vec = b7_t4[5:7]
    cov_a = cov7[5:7, 5:7]
    try:
        acc_snr_t4 = float(math.sqrt(max(0.0, float(a_vec @ np.linalg.solve(cov_a, a_vec)))))
    except np.linalg.LinAlgError:
        acc_snr_t4 = 0.0
    acc_amp = float(math.hypot(a_vec[0], a_vec[1]))
    acc_err = float(math.sqrt(0.5 * max(cov_a[0, 0] + cov_a[1, 1], 1e-12)))

    # ------------------------------------------------------------------
    # Stage 4: Scan-angle 2*psi blending & wide-pair PA alignment ratio
    # ------------------------------------------------------------------
    X_harm = np.column_stack([np.ones(n_tr), np.cos(2.0 * psi), np.sin(2.0 * psi)])
    G_h = X_harm.T @ (X_harm * w_e[:, None]) + 1e-12 * np.eye(3)
    b_h = np.linalg.solve(G_h, (X_harm * w_e[:, None]).T @ r5_t4)
    r_h = r5_t4 - X_harm @ b_h
    ss_tot = float(np.sum(w_e * (r5_t4**2)))
    scan_harm_r2 = float(max(0.0, 1.0 - float(np.sum(w_e * (r_h**2))) / max(ss_tot, 1e-12)))

    pa_align_ratio = np.nan
    if pair_pa_deg is not None and math.isfinite(pair_pa_deg):
        dpsi = np.deg2rad(psi_deg - pair_pa_deg)
        along = np.abs(np.cos(dpsi)) > 0.7071
        across = ~along
        if np.sum(along) >= 4 and np.sum(across) >= 4:
            rms_al = float(np.sqrt(np.mean((r5_t4[along] / np.maximum(sig_eff[along], 1e-4)) ** 2)))
            rms_ac = float(np.sqrt(np.mean((r5_t4[across] / np.maximum(sig_eff[across], 1e-4)) ** 2)))
            pa_align_ratio = rms_al / max(rms_ac, 1e-4)

    out: dict[str, float] = {
        "ea_n_tr": n_tr,
        "ea_span_yr": float(np.max(dt) - np.min(dt)),
        "ea_plx_fit": float(b5f[2]),
        "ea_pmra_fit": float(b5f[3]),
        "ea_pmdec_fit": float(b5f[4]),
        "ea_rchi2_form": rchi2_form,
        "ea_rchi2_eff": rchi2_eff,
        "ea_t4_rchi2": t4_rchi2,
        "ea_t4_excess": t4_excess,
        "ea_wrms_form_mas": wrms_form,
        "ea_wrms_eff_mas": wrms_eff,
        "ea_mad_al_mas": mad_al,
        "ea_med_sig_eff_mas": med_sig_eff,
        "ea_excess_wobble_mas": excess_wobble_mas,
        "ea_dchi2_acc_wls": dchi2_acc_wls,
        "ea_dchi2_acc_t4": dchi2_acc_t4,
        "ea_acc_snr_t4": acc_snr_t4,
        "ea_acc_amp_masyr2": acc_amp,
        "ea_acc_err_masyr2": acc_err,
        "ea_scan_harm_r2": scan_harm_r2,
        "ea_pa_align_ratio": pa_align_ratio,
    }

    # ------------------------------------------------------------------
    # Stage 5: Schur-complement Fisher photocentre sensitivity alpha_1sig(P)
    # ------------------------------------------------------------------
    try:
        G5e_inv = np.linalg.inv(G5e)
    except np.linalg.LinAlgError:
        G5e_inv = np.linalg.pinv(G5e)
    X5w = X5 * w_e[:, None]

    for p_yr in EA_SENS_PERIODS_YR:
        omega = TWO_PI / p_yr
        cp, sp = np.cos(omega * dt), np.sin(omega * dt)
        Xo = np.column_stack([cp * s, sp * s, cp * c, sp * c])
        Xow = Xo * w_e[:, None]
        H_oo = Xo.T @ Xow
        H_o5 = Xo.T @ X5w
        S = H_oo - H_o5 @ G5e_inv @ H_o5.T
        eigvals = np.linalg.eigvalsh(S)
        tr_s = float(np.sum(np.maximum(eigvals, 0.0)))
        # Orientation-averaged 3D circular orbit projection yields <SNR^2> = (alpha^2 / 3) * Tr(S)
        alpha_1sig = math.sqrt(3.0 / max(tr_s, 1e-12)) if tr_s > 1e-10 else 1e4
        tag = str(p_yr).replace(".", "p")
        out[f"ea_sens_a_{tag}yr_mas"] = float(min(alpha_1sig, 1e4))

    return out
