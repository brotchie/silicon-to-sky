"""Pluggable main-sequence mass-luminosity registry (`mamajek_v1`, `eem2022`, `hwang24_eval`, `hwang24_mc`)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import erf

_MAMAJEK_TABLE = np.array(
    [
        [-0.04, 0.70, 2.18],
        [0.14, 1.45, 1.86],
        [0.37, 2.51, 1.59],
        [0.56, 3.31, 1.33],
        [0.72, 4.02, 1.12],
        [0.78, 4.29, 1.06],
        [0.82, 4.67, 1.00],
        [0.88, 4.98, 0.96],
        [0.94, 5.24, 0.92],
        [1.00, 5.68, 0.88],
        [1.10, 6.11, 0.82],
        [1.24, 6.61, 0.75],
        [1.45, 7.19, 0.68],
        [1.65, 7.76, 0.62],
        [1.85, 8.33, 0.57],
        [2.08, 8.94, 0.50],
        [2.30, 9.55, 0.44],
        [2.55, 10.27, 0.36],
        [2.86, 11.24, 0.23],
        [3.35, 12.60, 0.16],
        [3.85, 14.10, 0.10],
        [4.40, 15.60, 0.08],
    ],
    dtype=np.float64,
)

_EEM2022_TABLE = np.array(
    [
        [-0.120, 0.52, 2.750],
        [-0.087, 0.61, 2.680],
        [-0.037, 1.00, 2.180],
        [0.005, 1.16, 2.050],
        [0.068, 1.34, 1.980],
        [0.110, 1.69, 1.860],
        [0.166, 1.92, 1.930],
        [0.194, 1.98, 1.880],
        [0.222, 2.09, 1.830],
        [0.263, 2.19, 1.770],
        [0.320, 2.27, 1.810],
        [0.327, 2.37, 1.750],
        [0.377, 2.51, 1.610],
        [0.434, 2.69, 1.500],
        [0.490, 2.89, 1.460],
        [0.518, 2.99, 1.440],
        [0.546, 3.10, 1.380],
        [0.587, 3.26, 1.330],
        [0.640, 3.56, 1.250],
        [0.670, 3.66, 1.210],
        [0.694, 3.90, 1.180],
        [0.719, 4.11, 1.130],
        [0.767, 4.20, 1.080],
        [0.784, 4.33, 1.060],
        [0.803, 4.46, 1.030],
        [0.823, 4.63, 1.000],
        [0.832, 4.70, 0.990],
        [0.841, 4.76, 0.985],
        [0.850, 4.80, 0.980],
        [0.869, 4.91, 0.970],
        [0.880, 5.01, 0.950],
        [0.900, 5.10, 0.940],
        [0.950, 5.34, 0.900],
        [0.983, 5.55, 0.880],
        [1.010, 5.65, 0.860],
        [1.100, 5.83, 0.820],
        [1.210, 6.20, 0.780],
        [1.340, 6.53, 0.730],
        [1.430, 6.83, 0.700],
        [1.530, 7.02, 0.690],
        [1.700, 7.57, 0.640],
        [1.730, 7.74, 0.620],
        [1.790, 8.03, 0.590],
        [1.840, 8.16, 0.570],
        [1.970, 8.44, 0.540],
        [2.090, 8.82, 0.500],
        [2.130, 8.98, 0.470],
        [2.230, 9.29, 0.440],
        [2.390, 9.67, 0.400],
        [2.500, 10.05, 0.370],
        [2.780, 10.87, 0.270],
        [2.940, 11.21, 0.230],
        [3.160, 12.04, 0.184],
        [3.350, 12.45, 0.162],
        [3.710, 13.35, 0.123],
        [4.160, 14.26, 0.102],
        [4.500, 14.40, 0.093],
        [4.650, 14.72, 0.090],
        [4.720, 15.20, 0.088],
        [5.100, 15.90, 0.080],
        [4.780, 16.20, 0.079],
        [4.860, 16.40, 0.078],
    ],
    dtype=np.float64,
)

_INTERP_MASS_FROM_MG = PchipInterpolator(_MAMAJEK_TABLE[:, 1], _MAMAJEK_TABLE[:, 2], extrapolate=True)
_INTERP_MG_FROM_BPRP = PchipInterpolator(_MAMAJEK_TABLE[:, 0], _MAMAJEK_TABLE[:, 1], extrapolate=True)
_INTERP_MASS_EEM2022 = PchipInterpolator(_EEM2022_TABLE[:, 1], _EEM2022_TABLE[:, 2], extrapolate=True)
_HWANG24_WEIGHTS_CACHE: dict[str, np.ndarray] | None = None


def mass_from_mg(m_g: np.ndarray | float) -> np.ndarray:
    """v1.0 22-row Pecaut & Mamajek (2013) main-sequence mass [M_sun] from M_G."""
    mg_arr = np.asarray(m_g, dtype=np.float64)
    return np.asarray(
        _INTERP_MASS_FROM_MG(np.clip(mg_arr, _MAMAJEK_TABLE[0, 1], _MAMAJEK_TABLE[-1, 1])), dtype=np.float64
    )


def mass_from_mg_eem2022(m_g: np.ndarray | float) -> np.ndarray:
    """v1.1 default: official EEM 2022.04.16 (Pecaut & Mamajek + Mann+19 M-dwarfs) mass [M_sun]."""
    mg_arr = np.asarray(m_g, dtype=np.float64)
    return np.asarray(
        _INTERP_MASS_EEM2022(np.clip(mg_arr, _EEM2022_TABLE[0, 1], _EEM2022_TABLE[-1, 1])), dtype=np.float64
    )


def _load_hwang24_weights(weights_path: Path | str | None = None) -> dict[str, np.ndarray]:
    global _HWANG24_WEIGHTS_CACHE
    if _HWANG24_WEIGHTS_CACHE is not None and weights_path is None:
        return _HWANG24_WEIGHTS_CACHE
    if weights_path is None:
        env = os.environ.get("GAIA_DR4_HWANG24_NPZ")
        if env:
            weights_path = Path(env)
        else:
            bdir = os.environ.get("GAIA_DR4_BUNDLE_DIR")
            candidates = (
                [Path(bdir) / "hwang24" / "hwang24_mlp_weights.npz", Path(bdir) / "hwang24_mlp_weights.npz"]
                if bdir
                else []
            )
            candidates.append(
                Path.home() / ".cache" / "silicon-to-sky" / "gaia-dr4-wb" / "hwang24" / "hwang24_mlp_weights.npz"
            )
            for cand in candidates:
                if cand.exists():
                    weights_path = cand
                    break
    if weights_path is None or not Path(weights_path).exists():
        raise FileNotFoundError("Hwang+24 MLP weights not found; set GAIA_DR4_HWANG24_NPZ or fetch release bundle.")
    data = np.load(weights_path)
    sd = {k: data[k].astype(np.float64) for k in data.files}
    if _HWANG24_WEIGHTS_CACHE is None:
        _HWANG24_WEIGHTS_CACHE = sd
    return sd


def mass_from_hwang24_mc(
    bp_rp: np.ndarray | float,
    m_g: np.ndarray | float,
    n_mc: int = 200,
    seed: int = 20261205,
    weights_path: Path | str | None = None,
    deterministic_eval: bool = False,
) -> np.ndarray:
    """Hwang, Ting, Cheng & Speagle (2024, MNRAS) 2D HR-diagram dynamical mass [M_sun]."""
    sd = _load_hwang24_weights(weights_path)
    bprp_arr = np.atleast_1d(np.asarray(bp_rp, dtype=np.float64))
    mg_arr = np.atleast_1d(np.asarray(m_g, dtype=np.float64))
    scalar_out = (np.ndim(bp_rp) == 0) and (np.ndim(m_g) == 0)
    x = np.column_stack([np.clip(bprp_arr, -0.1, 4.2), np.clip(mg_arr, 0.5, 14.5)])

    layers = (0, 3, 6, 9, 12, 15)
    W_list = [sd[f"mlp.{idx}.weight"] for idx in layers]
    b_list = [sd[f"mlp.{idx}.bias"] for idx in layers]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    if deterministic_eval:
        h = x
        for W, b in zip(W_list[:-1], b_list[:-1], strict=True):
            h = h @ W.T + b
            h = 0.5 * h * (1.0 + erf(h * inv_sqrt2))
        out = np.exp((h @ W_list[-1].T + b_list[-1])[:, 0])
        return float(out[0]) if scalar_out else out

    p_drop = 0.2
    scale = 1.0 / (1.0 - p_drop)
    rng = np.random.default_rng(seed)
    preds = np.empty((n_mc, len(x)), dtype=np.float64)
    for m in range(n_mc):
        h = x
        for W, b in zip(W_list[:-1], b_list[:-1], strict=True):
            h = h @ W.T + b
            mask = (rng.random(h.shape) >= p_drop).astype(np.float64) * scale
            hm = h * mask
            h = 0.5 * hm * (1.0 + erf(hm * inv_sqrt2))
        preds[m] = np.exp((h @ W_list[-1].T + b_list[-1])[:, 0])
    med = np.median(preds, axis=0)
    return float(med[0]) if scalar_out else med


def ms_mg_from_bprp(bp_rp: np.ndarray | float) -> np.ndarray:
    """Empirical single-star main-sequence M_G locus as a function of BP-RP."""
    c_arr = np.asarray(bp_rp, dtype=np.float64)
    return np.asarray(
        _INTERP_MG_FROM_BPRP(np.clip(c_arr, _MAMAJEK_TABLE[0, 0], _MAMAJEK_TABLE[-1, 0])), dtype=np.float64
    )


def cmd_delta_mg(m_g: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    """Signed vertical offset from the single-star main sequence (mag)."""
    return np.asarray(m_g, dtype=np.float64) - ms_mg_from_bprp(bp_rp)


MASS_MODEL_REGISTRY: dict[str, Callable[..., np.ndarray]] = {
    "mamajek_v1": lambda m_g, bp_rp=None, seed=20261205: mass_from_mg(m_g),
    "eem2022": lambda m_g, bp_rp=None, seed=20261205: mass_from_mg_eem2022(m_g),
    "eem_2022": lambda m_g, bp_rp=None, seed=20261205: mass_from_mg_eem2022(m_g),
    "hwang24_eval": lambda m_g, bp_rp=None, seed=20261205: mass_from_hwang24_mc(bp_rp, m_g, deterministic_eval=True),
    "hwang24_mc": lambda m_g, bp_rp=None, seed=20261205: mass_from_hwang24_mc(bp_rp, m_g, n_mc=200, seed=seed),
}


def estimate_ms_mass(
    m_g: np.ndarray | float,
    bp_rp: np.ndarray | float | None = None,
    model: str = "eem2022",
    seed: int = 20261205,
) -> np.ndarray:
    """Pluggable main-sequence mass-luminosity dispatcher."""
    if model not in MASS_MODEL_REGISTRY:
        raise ValueError(f"Unknown mass model {model!r}; registered: {sorted(MASS_MODEL_REGISTRY)}")
    if model.startswith("hwang24") and bp_rp is None:
        raise ValueError(f"bp_rp is required for model={model!r}")
    return MASS_MODEL_REGISTRY[model](m_g, bp_rp=bp_rp, seed=seed)
