"""16-cell stratified surviving triple kicks (MS + dark inner WD branch, 7-knot symmetric QUMOND scaling)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter

from ..physics.constants import AU_M, DR4_EA_BASELINE_YR, GM_SUN
from ..physics.gravity import velocity_boost_from_alpha_grav
from .kepler_qmc import build_kepler_crn_library, solve_kepler_np

TRIPLE_D_EDGES = np.array([0.0, 100.0, 150.0, 200.0, 500.0], dtype=np.float64)
TRIPLE_S_EDGES = np.array([0.0, 1000.0, 3000.0, 10000.0, 1e6], dtype=np.float64)

V_MAX_TRIP = 4.2
NV_TRIP = 64
DV_TRIP = V_MAX_TRIP / NV_TRIP
V_CENTERS_TRIP = (np.arange(NV_TRIP, dtype=np.float64) + 0.5) * DV_TRIP
AE_KNOTS_TRIP = np.array([-0.4, 0.4, 1.2, 2.0, 2.8], dtype=np.float64)
AG_KNOTS_TRIP = np.linspace(-0.5, 2.5, 7, dtype=np.float64)


def wls_pm_response(t_yr: float, p_yr: np.ndarray) -> np.ndarray:
    """Exact linear WLS proper-motion response `R(x) = 3*(sin x - x cos x)/x^3`, `x = pi*T/P`."""
    x = np.pi * t_yr / np.maximum(p_yr, 1e-6)
    small = x < 1e-3
    xs = np.where(small, 1.0, x)
    resp = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / (xs**3)
    return np.where(small, 1.0 - 0.1 * (x**2), np.abs(resp))


def assign_triple_cell_np(d_pc: np.ndarray, s_au: np.ndarray) -> np.ndarray:
    id_d = np.clip(np.digitize(d_pc, TRIPLE_D_EDGES) - 1, 0, 3)
    id_s = np.clip(np.digitize(s_au, TRIPLE_S_EDGES) - 1, 0, 3)
    return (id_d * 4 + id_s).astype(np.int32)


def build_sens_grid_from_df(
    df,
    mask: np.ndarray,
    ea_snr_thresh: float = 3.5,
    rv_snr_thresh: float = 3.5,
    cmd_dmg_cut: float = -0.35,
) -> list[dict[str, float]]:
    sub_all = df.loc[mask]
    grid: list[dict[str, float]] = []
    for id_d in range(4):
        for id_s in range(4):
            in_c = (
                (sub_all["d_pc"] >= TRIPLE_D_EDGES[id_d])
                & (sub_all["d_pc"] < TRIPLE_D_EDGES[id_d + 1])
                & (sub_all["s_au"] >= TRIPLE_S_EDGES[id_s])
                & (sub_all["s_au"] < TRIPLE_S_EDGES[id_s + 1])
            )
            sub = sub_all.loc[in_c] if in_c.sum() >= 15 else sub_all
            ea3_has = "ea_sens_a_3p0yr_mas_1" in sub and "ea_sens_a_3p0yr_mas_2" in sub
            eaa_has = "ea_acc_err_masyr2_1" in sub and "ea_acc_err_masyr2_2" in sub
            rv100_has = "rv_sens_k_100d_1" in sub and "rv_sens_k_100d_2" in sub
            rvsl_has = "rv_slope_err_1" in sub and "rv_slope_err_2" in sub
            ea3 = (
                np.concatenate([sub["ea_sens_a_3p0yr_mas_1"], sub["ea_sens_a_3p0yr_mas_2"]])
                if ea3_has
                else np.array([], dtype=np.float64)
            )
            eaa = (
                np.concatenate([sub["ea_acc_err_masyr2_1"], sub["ea_acc_err_masyr2_2"]])
                if eaa_has
                else np.array([], dtype=np.float64)
            )
            rv100 = (
                np.concatenate([sub["rv_sens_k_100d_1"], sub["rv_sens_k_100d_2"]])
                if rv100_has
                else np.array([], dtype=np.float64)
            )
            rvsl = (
                np.concatenate([sub["rv_slope_err_1"], sub["rv_slope_err_2"]])
                if rvsl_has
                else np.array([], dtype=np.float64)
            )
            ea3_ok = bool(len(ea3) > 0 and np.any(np.isfinite(ea3)))
            eaa_ok = bool(len(eaa) > 0 and np.any(np.isfinite(eaa)))
            rv100_ok = bool(len(rv100) > 0 and np.any(np.isfinite(rv100)))
            rvsl_ok = bool(len(rvsl) > 0 and np.any(np.isfinite(rvsl)))
            grid.append(
                {
                    "m_host": float(np.nanmedian(sub["mass_1"])),
                    "m_tot_wide": float(np.nanmedian(sub["m_tot"])),
                    "d_pc": float(np.nanmedian(sub["d_pc"])),
                    "s_wide_au": float(np.nanmedian(sub["s_au"])),
                    "ea_sens_3yr_mas": float(np.nanmedian(ea3)) if ea3_ok else 0.015,
                    "ea_acc_err_masyr2": float(np.nanmedian(eaa)) if eaa_ok else 0.035,
                    "rv_sens_100d_kms": float(np.nanmedian(rv100)) if rv100_ok else 0.45,
                    "rv_slope_err_kmsyr": float(np.nanmedian(rvsl)) if rvsl_ok else 0.25,
                    "used_fallback": float(not (ea3_ok and eaa_ok and rv100_ok and rvsl_ok)),
                    "ea_snr_thresh": ea_snr_thresh,
                    "rv_snr_thresh": rv_snr_thresh,
                    "cmd_dmg_cut": cmd_dmg_cut,
                }
            )
    return grid


def simulate_surviving_triple_kicks_np(
    n_kicks: int,
    m_host: float = 0.9,
    m_tot_wide: float = 1.6,
    d_pc: float = 150.0,
    s_wide_au: float = 5000.0,
    ea_sens_3yr_mas: float = 0.015,
    ea_acc_err_masyr2: float = 0.03,
    rv_sens_100d_kms: float = 0.45,
    rv_slope_err_kmsyr: float = 0.25,
    ea_snr_thresh: float = 3.5,
    rv_snr_thresh: float = 3.5,
    cmd_dmg_cut: float = -0.35,
    q_gamma: float = 0.0,
    f_wd_inner: float = 0.12,
    m_wd_mean: float = 0.60,
    m_wd_std: float = 0.08,
    baseline_yr: float = DR4_EA_BASELINE_YR,
    seed: int = 999,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Draw surviving inner-binary sky kicks & hidden outer-mass boosts (MS + optional dark inner WD)."""
    rng = np.random.default_rng(seed)
    n_raw = max(n_kicks * 12, 60_000)

    log_p_d = rng.normal(5.03, 2.28, size=n_raw)
    p_yr = (10.0**log_p_d) / 365.25
    u_q = rng.uniform(0.0, 1.0, size=n_raw)
    if abs(q_gamma + 1.0) < 1e-6:
        q = 0.08 * (1.0 / 0.08) ** u_q
    else:
        a_q = 0.08 ** (q_gamma + 1.0)
        q = (a_q + u_q * (1.0 - a_q)) ** (1.0 / (q_gamma + 1.0))

    is_wd = None
    if f_wd_inner > 0.0:
        rng_wd = np.random.default_rng(seed + 104729)
        is_wd = rng_wd.random(n_raw) < float(f_wd_inner)
        m_wd = np.clip(rng_wd.normal(m_wd_mean, m_wd_std, size=n_raw), 0.45, 1.10)
        q = np.where(is_wd, m_wd / max(m_host, 0.15), q)

    m_in_tot = m_host * (1.0 + q)
    a_in_au = (m_in_tot * (p_yr**2)) ** (1.0 / 3.0)
    theta_max_arcsec = np.where(((~is_wd) & (q > 0.65)) if is_wd is not None else (q > 0.65), 0.8, 3.0)
    stable = (p_yr > 1e-3) & (a_in_au < np.minimum(0.25 * s_wide_au, theta_max_arcsec * d_pc))
    p_yr, q, a_in_au, m_in_tot = p_yr[stable], q[stable], a_in_au[stable], m_in_tot[stable]
    if is_wd is not None:
        is_wd = is_wd[stable]
    n_s = len(p_yr)

    l_ratio = np.where(is_wd, 0.0, q**3.5) if is_wd is not None else (q**3.5)
    dmg_bin = -2.5 * np.log10(1.0 + l_ratio)
    f_phot = np.abs(q / (1.0 + q) - l_ratio / (1.0 + l_ratio))

    e_in = rng.uniform(0.0, 0.8, size=n_s)
    E_in = solve_kepler_np(rng.uniform(0.0, 2.0 * np.pi, size=n_s), e_in)
    r_fac = 1.0 - e_in * np.cos(E_in)
    v_circ_in = np.sqrt(GM_SUN * m_in_tot / (a_in_au * AU_M)) / 1000.0
    v_inst_in = v_circ_in * np.sqrt(np.maximum(2.0 / r_fac - 1.0, 0.05))

    cos_i = rng.uniform(-1.0, 1.0, size=n_s)
    sin_i = np.sqrt(1.0 - cos_i**2)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_s)

    unresolved_psf = (a_in_au / d_pc) < 0.8
    det_cmd = unresolved_psf & (dmg_bin < cmd_dmg_cut)
    k1_kms = v_circ_in * (q / (1.0 + q)) * sin_i / np.sqrt(1.0 - e_in**2)
    rv_snr_orb = (k1_kms * np.minimum(1.0, baseline_yr / p_yr)) / max(rv_sens_100d_kms, 0.05)
    rv_snr_sl = ((2.0 * np.pi / p_yr) * k1_kms * np.abs(np.cos(phi))) / max(rv_slope_err_kmsyr, 0.03)
    det_rv = (rv_snr_orb > rv_snr_thresh) | (rv_snr_sl > rv_snr_thresh)

    proj_2d = np.sqrt(np.cos(phi) ** 2 + (np.sin(phi) * cos_i) ** 2)
    f_ast = np.where(unresolved_psf, f_phot, q / (1.0 + q))
    alpha_ast_mas = (a_in_au / d_pc) * f_ast * 1000.0
    ea_snr_wob = (alpha_ast_mas * np.minimum(1.0, (baseline_yr / p_yr) ** 2)) / max(ea_sens_3yr_mas, 0.005)
    ea_snr_acc = (((2.0 * np.pi / p_yr) ** 2) * alpha_ast_mas * proj_2d * np.minimum(1.0, p_yr / baseline_yr)) / max(
        ea_acc_err_masyr2, 0.005
    )
    det_ea = (ea_snr_wob > ea_snr_thresh) | (ea_snr_acc > ea_snr_thresh)

    surv = (~det_cmd) & (~det_rv) & (~det_ea)
    surv_frac = float(np.mean(surv))
    v_kick_sky = (v_inst_in * f_ast)[surv] * proj_2d[surv] * wls_pm_response(baseline_yr, p_yr[surv])
    m_vboost = np.sqrt(1.0 + (q[surv] * m_host) / max(m_tot_wide, 0.2))
    if len(v_kick_sky) == 0:
        return np.zeros(n_kicks, dtype=np.float64), np.ones(n_kicks, dtype=np.float64), 0.0
    idx = rng.integers(0, len(v_kick_sky), size=n_kicks)
    return v_kick_sky[idx], m_vboost[idx], surv_frac


def build_pair_triple_tables_sym_alpha_grav(
    sens_grid: list[dict[str, float]],
    n_draws_per_cell: int = 131_072,
    seed: int = 20261205,
    f_wd_inner: float = 0.12,
    m_wd_mean: float = 0.60,
    m_wd_std: float = 0.08,
    symmetric_qumond: bool = True,
    g_ext_over_a0: float = 1.8,
    interp: str = "mls",
    baseline_yr: float = DR4_EA_BASELINE_YR,
) -> dict[str, np.ndarray]:
    """Build 16-cell x 7-knot `alpha_grav` x 5-knot `alpha_e` surviving triple 2D PDF & disk Z tables."""
    lib = build_kepler_crn_library(n_draws=n_draws_per_cell, seed=seed + 13, e_max=0.999)
    vp_k, vt_k = lib["vpar_tilde"], lib["vperp_tilde"]
    log_e, log_soa = np.log(lib["ecc"]), np.log(lib["s_over_a"])

    n_ag, n_ae = len(AG_KNOTS_TRIP), len(AE_KNOTS_TRIP)
    pdf_trip = np.zeros((16, n_ag, n_ae, NV_TRIP, NV_TRIP), dtype=np.float64)
    z_trip_25 = np.zeros((16, n_ag, n_ae), dtype=np.float64)
    z_trip_40 = np.zeros((16, n_ag, n_ae), dtype=np.float64)
    surv_frac = np.zeros(16, dtype=np.float64)

    r_trip = np.hypot(V_CENTERS_TRIP[:, None], V_CENTERS_TRIP[None, :])
    m25 = np.clip((2.5 - r_trip) / DV_TRIP + 0.5, 0.0, 1.0)
    m40 = np.clip((4.0 - r_trip) / DV_TRIP + 0.5, 0.0, 1.0)
    cell_t = DV_TRIP * DV_TRIP
    w_ae_list = [np.exp(ae * log_e + 0.5 * log_soa) for ae in AE_KNOTS_TRIP]
    w_sum_list = [float(np.sum(w)) for w in w_ae_list]

    rng = np.random.default_rng(seed + 71)
    for c_idx in range(16):
        cfg = sens_grid[c_idx]
        vk, mvb, sf = simulate_surviving_triple_kicks_np(
            n_draws_per_cell,
            m_host=cfg["m_host"],
            m_tot_wide=cfg["m_tot_wide"],
            d_pc=cfg["d_pc"],
            s_wide_au=cfg["s_wide_au"],
            ea_sens_3yr_mas=cfg["ea_sens_3yr_mas"],
            ea_acc_err_masyr2=cfg["ea_acc_err_masyr2"],
            rv_sens_100d_kms=cfg["rv_sens_100d_kms"],
            rv_slope_err_kmsyr=cfg["rv_slope_err_kmsyr"],
            ea_snr_thresh=cfg.get("ea_snr_thresh", 3.5),
            rv_snr_thresh=cfg.get("rv_snr_thresh", 3.5),
            cmd_dmg_cut=cfg.get("cmd_dmg_cut", -0.35),
            f_wd_inner=f_wd_inner,
            m_wd_mean=m_wd_mean,
            m_wd_std=m_wd_std,
            baseline_yr=baseline_yr,
            seed=seed + 41 * c_idx,
        )
        surv_frac[c_idx] = sf
        s_m = cfg["s_wide_au"] * AU_M
        vc_cell = math.sqrt(GM_SUN * cfg["m_tot_wide"] / s_m) / 1000.0
        a_n_cell = GM_SUN * cfg["m_tot_wide"] / (s_m * s_m)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_draws_per_cell)
        kx_t, ky_t = (vk / vc_cell) * np.cos(ang), (vk / vc_cell) * np.sin(ang)
        mvb_vp, mvb_vt = mvb * vp_k, mvb * vt_k

        for iag, ag in enumerate(AG_KNOTS_TRIP):
            if symmetric_qumond:
                v_boost_ag = float(
                    velocity_boost_from_alpha_grav(
                        jnp.asarray(0.65 * a_n_cell, dtype=jnp.float64),
                        jnp.asarray(ag, dtype=jnp.float64),
                        g_ext_over_a0=g_ext_over_a0,
                        interp=interp,
                    )
                )
            else:
                v_boost_ag = 1.0
                if iag > 0:
                    pdf_trip[c_idx, iag] = pdf_trip[c_idx, 0]
                    z_trip_25[c_idx, iag] = z_trip_25[c_idx, 0]
                    z_trip_40[c_idx, iag] = z_trip_40[c_idx, 0]
                    continue

            vp_tot = np.abs(v_boost_ag * mvb_vp + kx_t)
            vt_tot = np.abs(v_boost_ag * mvb_vt + ky_t)
            ivp = np.floor(vp_tot / DV_TRIP).astype(np.int32)
            ivt = np.floor(vt_tot / DV_TRIP).astype(np.int32)
            in_g = (ivp >= 0) & (ivp < NV_TRIP) & (ivt >= 0) & (ivt < NV_TRIP)
            flat_idx = ivp[in_g] * NV_TRIP + ivt[in_g]

            for iae in range(n_ae):
                h_raw = np.bincount(flat_idx, weights=w_ae_list[iae][in_g], minlength=NV_TRIP * NV_TRIP).reshape(
                    NV_TRIP, NV_TRIP
                ) / (w_sum_list[iae] * cell_t)
                h_sm = np.maximum(gaussian_filter(h_raw, sigma=0.8, mode="reflect"), 1e-10)
                pdf_trip[c_idx, iag, iae] = h_sm
                z_trip_25[c_idx, iag, iae] = float(np.clip(np.sum(h_sm * m25) * cell_t, 0.05, 1.0))
                z_trip_40[c_idx, iag, iae] = float(np.clip(np.sum(h_sm * m40) * cell_t, 0.05, 1.0))

    return {
        "pdf_trip_sym": pdf_trip,
        "z_trip_sym_25": z_trip_25,
        "z_trip_sym_40": z_trip_40,
        "surv_frac": surv_frac,
        "ag_knots": AG_KNOTS_TRIP,
        "ae_knots": AE_KNOTS_TRIP,
        "dv": DV_TRIP,
    }


def precompute_pair_sym_triple_table_np(
    vpar_abs: np.ndarray,
    vperp_abs: np.ndarray,
    cell_idx: np.ndarray,
    tt_sym_np: dict[str, np.ndarray],
    vt_max: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-evaluate padded per-pair `[N, 11, 9]` symmetric triple PDF & disk normalizer tables."""
    pdf_trip = tt_sym_np["pdf_trip_sym"]
    if abs(vt_max - 2.5) < 1e-6:
        z_tab = tt_sym_np["z_trip_sym_25"]
    elif abs(vt_max - 4.0) < 1e-6:
        z_tab = tt_sym_np["z_trip_sym_40"]
    else:
        r_trip = np.hypot(V_CENTERS_TRIP[:, None], V_CENTERS_TRIP[None, :])
        m_vt = np.clip((float(vt_max) - r_trip) / DV_TRIP + 0.5, 0.0, 1.0)
        z_tab = np.clip(np.sum(pdf_trip * m_vt[None, None, None, :, :], axis=(-2, -1)) * (DV_TRIP * DV_TRIP), 0.05, 1.0)
    fp = np.clip(vpar_abs / DV_TRIP - 0.5, 0.0, NV_TRIP - 1.0001)
    ft = np.clip(vperp_abs / DV_TRIP - 0.5, 0.0, NV_TRIP - 1.0001)
    ip, it = np.floor(fp).astype(np.int32), np.floor(ft).astype(np.int32)
    tp, tt = (fp - ip)[:, None, None], (ft - it)[:, None, None]
    p_pair = np.maximum(
        (1.0 - tp) * ((1.0 - tt) * pdf_trip[cell_idx, :, :, ip, it] + tt * pdf_trip[cell_idx, :, :, ip, it + 1])
        + tp * ((1.0 - tt) * pdf_trip[cell_idx, :, :, ip + 1, it] + tt * pdf_trip[cell_idx, :, :, ip + 1, it + 1]),
        1e-12,
    )
    z_pair = np.clip(z_tab[cell_idx, :, :], 0.05, 1.0)
    return (
        np.pad(p_pair, ((0, 0), (2, 2), (2, 2)), mode="edge"),
        np.pad(z_pair, ((0, 0), (2, 2), (2, 2)), mode="edge"),
    )


def eval_sym_triple_2d(
    tab_pad: jnp.ndarray,
    alpha_grav: jnp.ndarray,
    ae_i: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate 2D C^2 cubic B-spline in `(alpha_grav, ae_i)` for per-pair `[N, 11, 9]` triple table."""
    from .grid_bspline import bspline_uniform_weights

    ig, wg0, wg1, wg2, wg3 = bspline_uniform_weights(
        alpha_grav, float(AG_KNOTS_TRIP[0]), float(AG_KNOTS_TRIP[1] - AG_KNOTS_TRIP[0]), len(AG_KNOTS_TRIP)
    )
    ia, wa0, wa1, wa2, wa3 = bspline_uniform_weights(
        ae_i, float(AE_KNOTS_TRIP[0]), float(AE_KNOTS_TRIP[1] - AE_KNOTS_TRIP[0]), len(AE_KNOTS_TRIP)
    )
    wg = jnp.stack([wg0, wg1, wg2, wg3])
    wa = jnp.stack([wa0, wa1, wa2, wa3], axis=-1)

    def _one(row, ia1, w_a):
        patch = jax.lax.dynamic_slice(row, (ig - 1, ia1 - 1), (4, 4))
        return jnp.dot(jnp.tensordot(patch, w_a, axes=([-1], [0])), wg)

    return jax.vmap(_one)(tab_pad, ia, wa)
