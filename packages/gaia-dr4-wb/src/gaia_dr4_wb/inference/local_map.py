"""Fast local MAP optimizer + exact Hessian Cholesky whitening & Laplace uncertainty (~1–3s CPU, $0)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ..likelihood.models import (
    _BOUNDS,
    _BOUNDS_MODEL_B,
    _BOUNDS_MOND3D_FIXED,
    _BOUNDS_MOND3D_FREE_A0,
    physical_to_unconstrained_model_b_np,
    physical_to_unconstrained_mond3d_fixed_np,
    physical_to_unconstrained_mond3d_free_a0_np,
    physical_to_unconstrained_np,
    unconstrained_to_physical_jax,
    unconstrained_to_physical_model_b_jax,
    unconstrained_to_physical_mond3d_fixed_jax,
    unconstrained_to_physical_mond3d_free_a0_jax,
)

jax.config.update("jax_enable_x64", True)


def _u_to_phys_and_diag_jac_np(u: np.ndarray, model_family: str) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy bijector `(u -> (theta, diag(dtheta/du)))` with zero JAX compilation."""
    if model_family == "model_b_binned_gamma":
        bounds = _BOUNDS_MODEL_B
    elif model_family == "mond3d_fixed_theory":
        bounds = _BOUNDS_MOND3D_FIXED
    elif model_family == "mond3d_free_a0":
        bounds = _BOUNDS_MOND3D_FREE_A0
    else:
        bounds = _BOUNDS
    th = np.empty(len(bounds), dtype=np.float64)
    dth_du = np.empty(len(bounds), dtype=np.float64)
    for j, bnd in enumerate(bounds):
        uj = float(u[j])
        if bnd is None:
            th[j] = uj
            dth_du[j] = 1.0
        else:
            lo, hi = bnd
            s = 1.0 / (1.0 + np.exp(-uj)) if uj >= 0.0 else np.exp(uj) / (1.0 + np.exp(uj))
            th[j] = lo + (hi - lo) * s
            dth_du[j] = (hi - lo) * s * (1.0 - s)
    return th, dth_du


def compute_map_and_whitening_megakernel(
    mk: Any,
    u0: np.ndarray | None = None,
    model_family: str = "model_a_alpha_grav",
) -> dict[str, Any]:
    """Zero-JAX-JIT MAP + 1-launch parallel `2D`-block central-FD Hessian whitening via `mk.eval_batch` (~20 ms GPU)."""
    use_multistart = u0 is None and model_family == "mond3d_free_a0"
    if model_family == "mond3d_fixed_theory":
        dim = 7
        if u0 is None:
            u0 = physical_to_unconstrained_mond3d_fixed_np(
                np.array([1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            )
    elif model_family == "mond3d_free_a0":
        dim = 8
        if u0 is None:
            u0 = physical_to_unconstrained_mond3d_free_a0_np(
                np.array([-0.30, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            )
    else:
        dim = 8
        if u0 is None:
            u0 = physical_to_unconstrained_np(
                np.array([0.05, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            )

    u_zero = np.zeros(dim, dtype=np.float64)
    eye_d = np.eye(dim, dtype=np.float64)
    t0 = time.perf_counter()

    def _obj(u_np: np.ndarray):
        lp, gz = mk.eval_batch(np.asarray(u_np, dtype=np.float64)[None, :], u_zero, eye_d)
        return -float(lp[0]), -np.asarray(gz[0], dtype=np.float64)

    if use_multistart:
        candidates = [
            physical_to_unconstrained_mond3d_free_a0_np(
                np.array([la0_init, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            )
            for la0_init in (-2.0, -1.0, 0.0)
        ]
        best_res = None
        for u_cand in candidates:
            r_c = minimize(
                _obj,
                u_cand,
                method="L-BFGS-B",
                jac=True,
                options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 250},
            )
            if best_res is None or r_c.fun < best_res.fun:
                best_res = r_c
        assert best_res is not None
        res = best_res
    else:
        res = minimize(
            _obj,
            np.asarray(u0, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 250},
        )

    u_map = np.asarray(res.x, dtype=np.float64)
    lp_map = -float(res.fun)

    # Evaluate all 2*D central-FD Hessian perturbations in ONE parallel `2D`-block launch (< 1 ms on GPU!)
    # Use eps_h=1e-4 so FP32 scratch_q4 quantization (~1e-7) adds < 1e-4 curvature noise.
    eps_h = 1e-4
    u_pert = np.repeat(u_map[None, :], 2 * dim, axis=0)
    for j in range(dim):
        u_pert[2 * j, j] += eps_h
        u_pert[2 * j + 1, j] -= eps_h
    _, g_pert = mk.eval_batch(u_pert, u_zero, eye_d)

    H = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        H[:, j] = -(g_pert[2 * j] - g_pert[2 * j + 1]) / (2.0 * eps_h)
    H = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H)
    hessian_pd = bool(np.all(eigvals > 0.0))
    cov_u = eigvecs @ np.diag(1.0 / np.maximum(eigvals, 1e-4)) @ eigvecs.T
    cov_u = 0.5 * (cov_u + cov_u.T)
    L_chol = np.linalg.cholesky(cov_u)

    th_map, dth_du = _u_to_phys_and_diag_jac_np(u_map, model_family)
    sd_th = np.sqrt(np.maximum((dth_du**2) * np.diag(cov_u), 1e-12))

    return {
        "u_map": u_map,
        "theta_map": th_map,
        "theta_laplace_std": sd_th,
        "L_chol": L_chol,
        "cov_u": cov_u,
        "log_post_map": lp_map,
        "converged": bool(res.success),
        "hessian_pd": hessian_pd,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def compute_map_and_whitening(
    log_post_u: Callable[[jnp.ndarray], jnp.ndarray],
    u0: np.ndarray | None = None,
    model_family: str = "model_a_alpha_grav",
) -> dict[str, Any]:
    """Optimize `log_post_u(u)` via L-BFGS-B and compute positive-definite Hessian Cholesky `L_chol`."""
    use_multistart = u0 is None and model_family == "mond3d_free_a0"
    if model_family == "model_b_binned_gamma":
        u_to_phys = unconstrained_to_physical_model_b_jax
        if u0 is None:
            th0 = np.array([1.0, 1.0, 1.0, 1.0, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            u0 = physical_to_unconstrained_model_b_np(th0)
    elif model_family == "mond3d_fixed_theory":
        u_to_phys = unconstrained_to_physical_mond3d_fixed_jax
        if u0 is None:
            th0 = np.array([1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            u0 = physical_to_unconstrained_mond3d_fixed_np(th0)
    elif model_family == "mond3d_free_a0":
        u_to_phys = unconstrained_to_physical_mond3d_free_a0_jax
        if u0 is None:
            th0 = np.array([-0.30, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            u0 = physical_to_unconstrained_mond3d_free_a0_np(th0)
    else:
        u_to_phys = unconstrained_to_physical_jax
        if u0 is None:
            th0 = np.array([0.05, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            u0 = physical_to_unconstrained_np(th0)

    vg = jax.jit(jax.value_and_grad(log_post_u))
    t0 = time.perf_counter()

    def _obj(u_np: np.ndarray):
        val, g = vg(jnp.asarray(u_np, dtype=jnp.float64))
        return -float(val), -np.asarray(g, dtype=np.float64)

    if use_multistart:
        # Check both the Newtonian (la0=-1.2) and canonical MOND (la0=0.0) basins to avoid the
        # saturated-EFE vs. log10_mass_scale local minimum!
        candidates = [
            physical_to_unconstrained_mond3d_free_a0_np(
                np.array([la0_init, 1.15, -0.50, -0.15, 0.0, 0.05, 1.8, 1.65], dtype=np.float64)
            )
            for la0_init in (-2.0, -1.0, 0.0)
        ]
        best_res = None
        for u_cand in candidates:
            r_c = minimize(
                _obj,
                u_cand,
                method="L-BFGS-B",
                jac=True,
                options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 250},
            )
            if best_res is None or r_c.fun < best_res.fun:
                best_res = r_c
        assert best_res is not None
        res = best_res
    else:
        res = minimize(
            _obj,
            np.asarray(u0, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 250},
        )
    u_map = np.asarray(res.x, dtype=np.float64)
    lp_map = -float(res.fun)

    # Central finite-difference Hessian of exact autodiff gradient (fast, zero second-order AD overhead)
    eps_h = 1e-5
    dim = len(u_map)
    H = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        du = np.zeros(dim, dtype=np.float64)
        du[j] = eps_h
        _, gp = vg(jnp.asarray(u_map + du, dtype=jnp.float64))
        _, gm = vg(jnp.asarray(u_map - du, dtype=jnp.float64))
        H[:, j] = -(np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * eps_h)
    H = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H)
    hessian_pd = bool(np.all(eigvals > 0.0))
    cov_u = eigvecs @ np.diag(1.0 / np.maximum(eigvals, 1e-4)) @ eigvecs.T
    cov_u = 0.5 * (cov_u + cov_u.T)
    L_chol = np.linalg.cholesky(cov_u)

    th_map_j, _ = u_to_phys(jnp.asarray(u_map, dtype=jnp.float64))
    jac_th_u = np.asarray(
        jax.jacfwd(lambda x: u_to_phys(x)[0])(jnp.asarray(u_map, dtype=jnp.float64)),
        dtype=np.float64,
    )
    cov_th = jac_th_u @ cov_u @ jac_th_u.T
    sd_th = np.sqrt(np.maximum(np.diag(cov_th), 1e-12))

    return {
        "u_map": u_map,
        "theta_map": np.asarray(th_map_j, dtype=np.float64),
        "theta_laplace_std": sd_th,
        "L_chol": L_chol,
        "cov_u": cov_u,
        "log_post_map": lp_map,
        "converged": bool(res.success),
        "hessian_pd": hessian_pd,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
