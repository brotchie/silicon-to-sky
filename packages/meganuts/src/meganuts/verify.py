"""Fail-Closed 5-Gate Posterior & Pointwise Equivalence Verification Harness.

When replacing an autodiff sampler (NumPyro / BlackJAX / PyMC) with a hand-written C++/CUDA
megakernel, a single sign error or missing Jacobian term can produce fast, smooth, yet subtly
biased posteriors. `meganuts.verify` enforces five independent, fail-closed gates:

  - Gate 1 (Pointwise Oracle): `max |Delta ll| < tol_ll` and `max_rel_grad_err < tol_grad`
                               across random draws spanning the `+-4 sigma` posterior volume.
  - Gate 2 (1D Marginals):     Mean `< 0.03 sigma`, std `< 3%`, and `q16/q50/q84 < 0.04 sigma`
                               across every parameter dimension.
  - Gate 3 (Correlations):     Full `D x D` correlation matrix `max |R_ij - R_ref_ij| < 0.025`.
                               (Note: HMC trajectories with negative linear autocorrelation have
                               positive lag-1 autocorrelation on quadratic products `z_i * z_j`,
                               so use `>= 20,000` draws for both reference and candidate.)
  - Gate 4 (Joint Geometry):   Max 1D Wasserstein-1 `< 0.04 sigma` AND 5-fold cross-validated
                               quadratic Classifier Two-Sample Test (C2ST) ROC-AUC `< 0.52`.
  - Gate 5 (Sampler Health):   Vehtari+21 rank-normalized `max_rhat <= 1.01`, `min_ess_bulk >= 4000`,
                               `min_ess_tail >= 2000`, and `n_divergences == 0` (or PSIS `k_hat < 0.5`
                               for importance sampling).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import genpareto, norm, rankdata, wasserstein_distance


def check_grad_vs_fd(
    vg_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    points: np.ndarray,
    eps: float = 1e-6,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Verify analytic gradients against central finite differences `(f(x+e) - f(x-e)) / (2e)`."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    max_rel_err = 0.0

    for pt in pts:
        _, grad_analytic = vg_fn(pt)
        grad_analytic = np.asarray(grad_analytic, dtype=np.float64)
        grad_fd = np.zeros_like(grad_analytic)
        for j in range(len(pt)):
            step = np.zeros_like(pt)
            step[j] = eps
            lp_plus, _ = vg_fn(pt + step)
            lp_minus, _ = vg_fn(pt - step)
            grad_fd[j] = (float(lp_plus) - float(lp_minus)) / (2.0 * eps)

        denom = np.maximum(np.abs(grad_fd), 1.0)
        rel_err = float(np.max(np.abs(grad_analytic - grad_fd) / denom))
        max_rel_err = max(max_rel_err, rel_err)

    return {
        "pass": bool(max_rel_err < tol),
        "max_rel_grad_err_vs_fd": float(f"{max_rel_err:.3e}"),
        "tol": tol,
        "n_pts": int(len(pts)),
    }


def check_gate1_pointwise(
    cand_vg_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ref_vg_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    points: np.ndarray,
    tol_ll: float = 1e-5,
    tol_grad: float = 1e-5,
) -> dict[str, Any]:
    """Gate 1: Compare candidate `(logp, grad)` against a reference oracle at `points [K, D]`."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    ll_diffs: list[float] = []
    grad_rel_errs: list[float] = []

    for pt in pts:
        lp_ref, grad_ref = ref_vg_fn(pt)
        lp_cand, grad_cand = cand_vg_fn(pt)
        ll_diffs.append(abs(float(lp_cand) - float(lp_ref)))

        gr = np.asarray(grad_ref, dtype=np.float64)
        gc = np.asarray(grad_cand, dtype=np.float64)
        denom = np.maximum(np.abs(gr), 1.0)
        grad_rel_errs.append(float(np.max(np.abs(gc - gr) / denom)))

    max_dll = float(np.max(ll_diffs))
    max_dgr = float(np.max(grad_rel_errs))
    return {
        "pass": bool((max_dll < tol_ll) and (max_dgr < tol_grad)),
        "max_abs_d_ll": float(f"{max_dll:.3e}"),
        "max_rel_grad_err": float(f"{max_dgr:.3e}"),
        "tol_ll": tol_ll,
        "tol_grad": tol_grad,
        "n_pts": int(len(pts)),
    }


def _split_chains_rhat_and_ess(chains_2d: np.ndarray, rank_normalize: bool) -> tuple[float, float]:
    """Shared Vehtari et al. (2021) split-chain R-hat and FFT Geyer initial-positive-sequence ESS.

    Fail-closed on non-finite draws and frozen/zero-variance chains: a constant chain returns
    `rhat = inf, ess = 0.0` instead of falsely certifying `rhat = 1.0`.
    """
    arr = np.asarray(chains_2d, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return float("inf"), 0.0
    n_chains, n_draws = arr.shape
    half = n_draws // 2
    if n_chains < 1 or half < 10:
        return float("nan"), 0.0

    # Split each chain in half to detect non-stationarity within individual chains
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)
    n_split, n_len = split.shape
    if n_split < 2:
        return float("nan"), 0.0

    # Fail closed on frozen / zero-variance chains BEFORE rank normalization
    if float(np.var(split)) <= 1e-30:
        return float("inf"), 0.0

    if rank_normalize:
        ranks = rankdata(split.ravel()).reshape(n_split, n_len)
        series = norm.ppf((ranks - 0.375) / (n_split * n_len + 0.25))
    else:
        series = split.astype(np.float64, copy=False)

    chain_means = np.mean(series, axis=1)
    within_var = float(np.mean(np.var(series, axis=1, ddof=1)))
    between_var = float(n_len * np.var(chain_means, ddof=1))
    pooled_var = ((n_len - 1.0) / n_len) * within_var + (1.0 / n_len) * between_var
    if not math.isfinite(pooled_var) or pooled_var <= 1e-30 or within_var <= 1e-30:
        return float("inf"), 0.0

    rhat = math.sqrt(max(pooled_var / within_var, 1.0))

    # Zero-padded FFT autocovariance across lags 0 .. n_len-1
    centered = series - chain_means[:, None]
    n_fft = 1 << int(math.ceil(math.log2(2 * n_len)))
    freq = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(freq * np.conj(freq), n=n_fft, axis=1)[:, :n_len]
    acov /= np.maximum(np.arange(n_len, 0, -1)[None, :], 1.0)

    rho = 1.0 - (within_var - np.mean(acov, axis=0)) / pooled_var
    rho[0] = 1.0

    # Geyer's initial positive sequence truncation of integrated autocorrelation time `tau`
    tau = -1.0
    for lag in range(0, n_len - 1, 2):
        pair_sum = float(rho[lag] + rho[lag + 1])
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum

    ess = float((n_split * n_len) / max(tau, 1.0))
    return float(rhat), ess


def split_rhat_ess_bulk_tail(chains_3d: np.ndarray) -> dict[str, Any]:
    """Compute Vehtari+21 unfolded + folded rank-normalized split-Rhat, bulk-ESS, and tail-ESS on `[C, N, D]`."""
    arr = np.asarray(chains_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array [n_chains, n_samples, dim], got shape {arr.shape}")
    _, _, dim = arr.shape

    rhats, ess_bulk, ess_tail = [], [], []
    for j in range(dim):
        ch = arr[:, :, j]
        rh_bulk, eb = _split_chains_rhat_and_ess(ch, rank_normalize=True)
        # Folded rank-normalized split-Rhat (Vehtari et al. 2021 §3.1) catches scale differences across chains
        folded = np.abs(ch - float(np.median(ch)))
        rh_folded, _ = _split_chains_rhat_and_ess(folded, rank_normalize=True)
        rh = float(max(rh_bulk, rh_folded))
        q05 = (ch <= float(np.quantile(ch, 0.05))).astype(np.float64)
        q95 = (ch <= float(np.quantile(ch, 0.95))).astype(np.float64)
        _, et_lo = _split_chains_rhat_and_ess(q05, rank_normalize=False)
        _, et_hi = _split_chains_rhat_and_ess(q95, rank_normalize=False)
        rhats.append(rh)
        ess_bulk.append(eb)
        ess_tail.append(min(et_lo, et_hi))

    def _round_finite(val: float, ndigits: int) -> float:
        return round(float(val), ndigits) if math.isfinite(val) else float(val)

    return {
        "max_rhat": _round_finite(float(np.max(rhats)), 5),
        "min_ess_bulk": _round_finite(float(np.min(ess_bulk)), 1),
        "min_ess_tail": _round_finite(float(np.min(ess_tail)), 1),
        "per_dim_rhat": [_round_finite(x, 5) for x in rhats],
        "per_dim_ess_bulk": [_round_finite(x, 1) for x in ess_bulk],
        "per_dim_ess_tail": [_round_finite(x, 1) for x in ess_tail],
    }


def _roc_auc_mann_whitney(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via the Mann-Whitney U rank statistic (zero sklearn dependency)."""
    ranks = rankdata(scores)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    u_stat = float(np.sum(ranks[y_true == 1])) - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def c2st_quadratic_auc(
    x_cand: np.ndarray,
    x_ref: np.ndarray,
    n_sub: int = 4000,
    seed: int = 20261206,
    weights_cand: np.ndarray | None = None,
) -> float:
    """5-fold CV Classifier Two-Sample Test (C2ST) AUC on standardized quadratic features.

    Expanding `z -> [1, z_i, z_i * z_j]` (`1 + D + D(D+1)/2` features) makes L2-regularized
    logistic regression directly sensitive to mean shifts, variance inflation, off-diagonal
    covariance errors, and skewness. Indistinguishable posteriors yield `AUC ~ 0.50`.
    """
    rng = np.random.default_rng(seed)
    n = min(n_sub, len(x_ref), len(x_cand))
    idx_ref = rng.choice(len(x_ref), size=n, replace=False)

    if weights_cand is not None:
        w = np.asarray(weights_cand, dtype=np.float64)
        w = w / np.sum(w)
        idx_cand = rng.choice(len(x_cand), size=n, replace=True, p=w)
    else:
        idx_cand = rng.choice(len(x_cand), size=n, replace=(len(x_cand) < n))

    xr, xc = x_ref[idx_ref], x_cand[idx_cand]
    mu = np.mean(xr, axis=0)
    sd = np.maximum(np.std(xr, axis=0), 1e-8)
    X_std = np.vstack([(xr - mu) / sd, (xc - mu) / sd])
    y = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])

    dim = X_std.shape[1]
    iu, ju = np.triu_indices(dim)
    Phi = np.hstack([np.ones((2 * n, 1)), X_std, X_std[:, iu] * X_std[:, ju]])

    perm = rng.permutation(2 * n)
    Phi, y = Phi[perm], y[perm]
    n_folds = 5
    fold_size = (2 * n) // n_folds
    l2_reg = 1e-2
    fold_aucs: list[float] = []

    def _logistic_loss_and_grad(w_vec: np.ndarray, X_b: np.ndarray, y_b: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(X_b @ w_vec, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        nll = -np.mean(y_b * np.log(prob + 1e-12) + (1.0 - y_b) * np.log(1.0 - prob + 1e-12))
        penalty = 0.5 * l2_reg * np.sum(w_vec[1:] ** 2)
        grad = (X_b.T @ (prob - y_b)) / len(y_b)
        grad[1:] += l2_reg * w_vec[1:]
        return float(nll + penalty), grad

    for fold in range(n_folds):
        val_slice = slice(fold * fold_size, (fold + 1) * fold_size)
        train_mask = np.ones(2 * n, dtype=bool)
        train_mask[val_slice] = False
        X_tr, y_tr = Phi[train_mask], y[train_mask]
        X_va, y_va = Phi[val_slice], y[val_slice]

        fit = minimize(
            _logistic_loss_and_grad,
            np.zeros(Phi.shape[1]),
            args=(X_tr, y_tr),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 80},
        )
        fold_aucs.append(_roc_auc_mann_whitney(y_va, X_va @ fit.x))

    return round(float(np.mean(fold_aucs)), 4)


def psis_khat(log_weights: np.ndarray) -> float:
    """Pareto-Smoothed Importance Sampling tail index `k_hat` (`< 0.5` indicates finite variance)."""
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    lw = lw - np.max(lw)
    weights = np.exp(lw)
    n = len(weights)
    tail_count = min(int(n // 5), int(3 * math.sqrt(n)))
    if tail_count < 20:
        return float("nan")

    w_sorted = np.sort(weights)
    excess = w_sorted[n - tail_count :] - w_sorted[n - tail_count - 1]
    excess = excess[excess > 0.0]
    if len(excess) < 15:
        return 0.0
    try:
        k_hat, _, _ = genpareto.fit(excess, floc=0.0)
        return round(float(k_hat), 4)
    except Exception:
        return float("nan")


def _moments_and_quantiles(
    samples: np.ndarray, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(mean, std, q16, q50, q84, corr)` for unweighted or importance-weighted draws."""
    dim = samples.shape[1]
    if weights is None:
        mu = np.mean(samples, axis=0)
        sd = np.maximum(np.std(samples, axis=0), 1e-12)
        q16, q50, q84 = np.percentile(samples, [16.0, 50.0, 84.0], axis=0)
        corr = np.corrcoef(samples, rowvar=False) if dim > 1 else np.ones((1, 1))
        return mu, sd, q16, q50, q84, corr

    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    mu = np.sum(samples * w[:, None], axis=0)
    diff = samples - mu[None, :]
    cov = (diff.T * w[None, :]) @ diff
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    corr = (cov / np.outer(sd, sd)) if dim > 1 else np.ones((1, 1))

    q16, q50, q84 = np.zeros(dim), np.zeros(dim), np.zeros(dim)
    for j in range(dim):
        order = np.argsort(samples[:, j])
        cdf = np.cumsum(w[order])
        q16[j] = np.interp(0.16, cdf, samples[order, j])
        q50[j] = np.interp(0.50, cdf, samples[order, j])
        q84[j] = np.interp(0.84, cdf, samples[order, j])
    return mu, sd, q16, q50, q84, corr


def evaluate_5gate_equivalence(
    ref_samples_flat: np.ndarray,
    cand_chains_3d: np.ndarray | None = None,
    cand_samples_flat: np.ndarray | None = None,
    cand_weights: np.ndarray | None = None,
    n_divergences: int = 0,
    ref_n_divergences: int | None = None,
    psis_khat_val: float | None = None,
    gate1_result: dict[str, Any] | None = None,
    require_gate1: bool = True,
    is_mode: bool = False,
    min_ess_bulk: float = 4000.0,
    min_ess_tail: float = 2000.0,
    max_rhat: float = 1.01,
) -> dict[str, Any]:
    """Run all 5 fail-closed equivalence gates against reference posterior draws `[N_ref, D]`."""
    ref = np.atleast_2d(np.asarray(ref_samples_flat, dtype=np.float64))
    dim = ref.shape[1]

    if cand_samples_flat is None:
        if cand_chains_3d is None:
            raise ValueError("Provide either `cand_chains_3d` or `cand_samples_flat`.")
        cand = np.asarray(cand_chains_3d, dtype=np.float64).reshape(-1, dim)
    else:
        cand = np.atleast_2d(np.asarray(cand_samples_flat, dtype=np.float64))

    w_norm = None
    if cand_weights is not None:
        w_norm = np.asarray(cand_weights, dtype=np.float64)
        w_norm = w_norm / np.sum(w_norm)

    mu_r, sd_r, q16_r, q50_r, q84_r, corr_r = _moments_and_quantiles(ref, None)
    mu_c, sd_c, q16_c, q50_c, q84_c, corr_c = _moments_and_quantiles(cand, w_norm)

    # Gate 2: 1D marginal moments & quantiles
    max_mu_err = float(np.max(np.abs(mu_c - mu_r) / sd_r))
    max_sd_rel = float(np.max(np.abs(sd_c / sd_r - 1.0)))
    max_q_err = float(
        max(
            np.max(np.abs(q16_c - q16_r) / sd_r),
            np.max(np.abs(q50_c - q50_r) / sd_r),
            np.max(np.abs(q84_c - q84_r) / sd_r),
        )
    )
    g2_pass = (max_mu_err < 0.03) and (max_sd_rel < 0.03) and (max_q_err < 0.04)

    # Gate 3: Full D x D pairwise correlation matrix
    max_corr_err = float(np.max(np.abs(corr_c - corr_r))) if dim > 1 else 0.0
    g3_pass = max_corr_err < 0.025

    # Gate 4: 1D Wasserstein-1 distance + multivariate quadratic C2ST ROC-AUC
    w1_per_dim = [
        (
            wasserstein_distance(ref[:, j], cand[:, j], v_weights=w_norm)
            if w_norm is not None
            else wasserstein_distance(ref[:, j], cand[:, j])
        )
        / sd_r[j]
        for j in range(dim)
    ]
    max_w1 = float(np.max(w1_per_dim))
    auc = c2st_quadratic_auc(cand, ref, weights_cand=w_norm)
    g4_pass = (max_w1 < 0.04) and (auc < 0.52)

    # Gate 5: Convergence & sampler health (strictly fail-closed on non-finite values and divergences)
    ref_div_ok = True if ref_n_divergences is None else (int(ref_n_divergences) == 0)
    if is_mode:
        ess_is = float(1.0 / np.sum(w_norm * w_norm)) if w_norm is not None else 0.0
        kh = float(psis_khat_val) if psis_khat_val is not None else float("nan")
        g5 = {
            "pass": bool(
                math.isfinite(kh) and (kh < 0.5) and math.isfinite(ess_is) and (ess_is >= min_ess_bulk) and ref_div_ok
            ),
            "psis_khat": round(kh, 4) if math.isfinite(kh) else kh,
            "ess_is": round(ess_is, 1),
            "min_ess_bulk": round(ess_is, 1),
            "min_ess_tail": round(ess_is, 1),
            "max_rhat": 1.0,
            "n_divergences": 0,
        }
    else:
        health = (
            split_rhat_ess_bulk_tail(cand_chains_3d)
            if cand_chains_3d is not None
            else {"max_rhat": float("nan"), "min_ess_bulk": 0.0, "min_ess_tail": 0.0}
        )
        rh = float(health["max_rhat"])
        eb = float(health["min_ess_bulk"])
        et = float(health["min_ess_tail"])
        g5 = {
            "pass": bool(
                math.isfinite(rh)
                and (rh <= max_rhat)
                and math.isfinite(eb)
                and (eb >= min_ess_bulk)
                and math.isfinite(et)
                and (et >= min_ess_tail)
                and (int(n_divergences) == 0)
                and ref_div_ok
            ),
            "max_rhat": health["max_rhat"],
            "min_ess_bulk": health["min_ess_bulk"],
            "min_ess_tail": health["min_ess_tail"],
            "n_divergences": int(n_divergences),
        }
    if ref_n_divergences is not None:
        g5["ref_n_divergences"] = int(ref_n_divergences)

    if gate1_result is not None:
        g1 = dict(gate1_result)
        g1["pass"] = bool(g1.get("pass", False))
    elif require_gate1:
        g1 = {
            "pass": False,
            "note": "Gate 1 pointwise evaluation not provided (pass `gate1_result` or set `require_gate1=False`).",
        }
    else:
        g1 = {"pass": True, "skipped": True, "note": "Gate 1 explicitly skipped (`require_gate1=False`)."}
    all_pass = bool(g1["pass"] and g2_pass and g3_pass and g4_pass and g5["pass"])

    return {
        "all_5_gates_pass": all_pass,
        "gate1_pointwise": g1,
        "gate2_marginals": {
            "pass": bool(g2_pass),
            "max_mu_err_sigma": round(max_mu_err, 5),
            "max_sd_rel_err": round(max_sd_rel, 5),
            "max_q_err_sigma": round(max_q_err, 5),
        },
        "gate3_correlation": {
            "pass": bool(g3_pass),
            "max_abs_corr_err": round(max_corr_err, 5),
        },
        "gate4_joint": {
            "pass": bool(g4_pass),
            "max_w1_sigma": round(max_w1, 5),
            "c2st_auc": round(auc, 4),
        },
        "gate5_health": g5,
    }
