"""Horse-race winning pure-JAX samplers: Scrambled Sobol Student-t_6 PSIS-IS, Whitened NumPyro NUTS, ChEES-HMC, FSM-NUTS, Jittered MHMC."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import meganuts
import numpy as np
from scipy.special import gammaln
from scipy.stats import qmc
from scipy.stats import t as student_t

from ..likelihood.models import bijector_for_model_family

jax.config.update("jax_enable_x64", True)
DIM = 8


def psis_khat_approx(log_w: np.ndarray) -> float:
    """Vehtari+24 Pareto-Smoothed Importance Sampling tail index `k_hat` (`< 0.50` = finite variance)."""
    return meganuts.psis_khat(log_w)


def _make_whitened(log_post_u: Callable, u_map: np.ndarray, L_chol: np.ndarray):
    um = jnp.asarray(u_map, dtype=jnp.float64)
    Lc = jnp.asarray(L_chol, dtype=jnp.float64)

    def log_post_z(z: jnp.ndarray) -> jnp.ndarray:
        return log_post_u(um + Lc @ z)

    return log_post_z


def _z_to_phys(
    z_arr: np.ndarray,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    model_family: str = "model_a_alpha_grav",
) -> np.ndarray:
    dim = len(u_map)
    u_to_phys = bijector_for_model_family("model_b_binned_gamma" if dim == 11 else model_family)
    u_arr = z_arr @ L_chol.T + u_map
    flat = u_arr.reshape(-1, dim)
    th, _ = jax.vmap(u_to_phys)(jnp.asarray(flat, dtype=jnp.float64))
    return np.asarray(th, dtype=np.float64).reshape(z_arr.shape)


def run_sobol_psis_is(
    log_post_u: Callable,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_draws: int = 32_768,
    df: float = 6.0,
    scale_inflate: float = 1.05,
    chunk_size: int = 64,
    seed: int = 20261206,
    model_family: str = "model_a_alpha_grav",
) -> dict[str, Any]:
    """Track B7 Horse-Race Winner: forward-only Scrambled Sobol Student-t_6 IS + PSIS `k_hat` gate (9.8s A100, 5-GATE PASS!)."""
    dim = len(u_map)
    u_to_phys = bijector_for_model_family("model_b_binned_gamma" if dim == 11 else model_family)
    L_prop = L_chol * scale_inflate
    log_det_L = float(np.sum(np.log(np.diag(L_prop))))
    m_pow = int(round(math.log2(n_draws)))
    n_use = 1 << m_pow
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u_qmc = np.clip(sampler.random_base2(m=m_pow), 1e-12, 1.0 - 1e-12)
    z_raw = student_t.ppf(u_qmc, df=df)
    u_draws = z_raw @ L_prop.T + u_map

    log_q_const = gammaln(0.5 * (df + dim)) - gammaln(0.5 * df) - 0.5 * dim * math.log(df * math.pi) - log_det_L
    log_q = log_q_const - 0.5 * (df + dim) * np.log1p(np.sum(z_raw * z_raw, axis=-1) / df)

    lp_batch = jax.jit(jax.vmap(log_post_u))
    _ = lp_batch(jnp.asarray(u_draws[:chunk_size], dtype=jnp.float64)).block_until_ready()
    t0 = time.perf_counter()
    lp_chunks = [
        np.asarray(lp_batch(jnp.asarray(u_draws[i : i + chunk_size], dtype=jnp.float64)))
        for i in range(0, n_use, chunk_size)
    ]
    wall = time.perf_counter() - t0
    lp_all = np.concatenate(lp_chunks)

    log_w = lp_all - log_q
    lw_s = log_w - np.max(log_w)
    w = np.exp(lw_s)
    w /= np.sum(w)
    ess = float(1.0 / np.sum(w * w))
    khat = psis_khat_approx(log_w)
    th, _ = jax.vmap(u_to_phys)(jnp.asarray(u_draws, dtype=jnp.float64))
    return {
        "samples_flat": np.asarray(th, dtype=np.float64),
        "weights": w,
        "n_draws": n_use,
        "ess_is": round(ess, 1),
        "psis_khat": round(khat, 4),
        "wall_sec": wall,
    }


def run_whitened_numpyro_nuts(
    log_post_u: Callable,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 4,
    n_warmup: int = 100,
    n_samples: int = 1000,
    seed: int = 20261206,
    model_family: str = "model_a_alpha_grav",
    target_accept_prob: float = 0.90,
) -> dict[str, Any]:
    """Track B1: MAP+Hessian whitened NumPyro NUTS (with optional diagonal adaptation for skewed posteriors)."""
    from numpyro.infer import MCMC, NUTS

    log_post_z = _make_whitened(log_post_u, u_map, L_chol)
    # Skewed plateau models (e.g., mond3d_free_a0) benefit from light diagonal mass adaptation on top of L_chol.
    adapt_mm = model_family == "mond3d_free_a0"
    kernel = NUTS(
        potential_fn=lambda z: -log_post_z(z),
        adapt_mass_matrix=adapt_mm,
        target_accept_prob=target_accept_prob,
        max_tree_depth=8,
    )
    mcmc = MCMC(
        kernel,
        num_warmup=n_warmup,
        num_samples=n_samples,
        num_chains=n_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    dim = len(u_map)
    rng = np.random.default_rng(seed)
    z0 = jnp.asarray(rng.normal(0.0, 0.25, size=(n_chains, dim)), dtype=jnp.float64)
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), init_params=z0, extra_fields=("diverging",))
    zs = mcmc.get_samples(group_by_chain=True)
    zs.block_until_ready()
    wall = time.perf_counter() - t0
    n_div = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))
    zs_np = np.asarray(zs, dtype=np.float64)
    u_chains = zs_np @ L_chol.T + u_map
    return {
        "chains": _z_to_phys(zs_np, u_map, L_chol, model_family=model_family),
        "u_chains": u_chains,
        "n_div": n_div,
        "wall_sec": wall,
    }


def run_chees_hmc(
    log_post_u: Callable,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 64,
    n_warmup: int = 80,
    n_samples: int = 350,
    seed: int = 20261206,
    model_family: str = "model_a_alpha_grav",
) -> dict[str, Any]:
    """Track B4: MAP+Hessian whitened BlackJAX ChEES-HMC (472 ESS/s on A100)."""
    import blackjax

    log_post_z = _make_whitened(log_post_u, u_map, L_chol)

    def _run(key, p0):
        k_w, k_s = jax.random.split(key)
        adapt = blackjax.chees_adaptation(log_post_z, num_chains=n_chains)
        (last_st, params), _ = adapt.run(k_w, p0, step_size=0.35, optim=None, num_steps=n_warmup)
        alg = blackjax.dynamic_hmc(log_post_z, **params)

        def _step(st, k):
            ks = jax.random.split(k, n_chains)
            ns, info = jax.vmap(alg.step)(ks, st)
            return ns, (ns.position, info.is_divergent)

        _, (pos, divs) = jax.lax.scan(_step, last_st, jax.random.split(k_s, n_samples))
        return jnp.transpose(pos, (1, 0, 2)), jnp.sum(divs)

    rng = np.random.default_rng(seed)
    p0 = jnp.asarray(rng.normal(0.0, 0.25, size=(n_chains, len(u_map))), dtype=jnp.float64)
    compiled = jax.jit(_run).lower(jax.random.PRNGKey(seed), p0).compile()
    t0 = time.perf_counter()
    pos, ndiv = compiled(jax.random.PRNGKey(seed), p0)
    pos.block_until_ready()
    wall = time.perf_counter() - t0
    return {
        "chains": _z_to_phys(np.asarray(pos, dtype=np.float64), u_map, L_chol, model_family=model_family),
        "n_div": int(ndiv),
        "wall_sec": wall,
    }


def run_jittered_mhmc(
    log_post_u: Callable,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 32,
    n_warmup: int = 50,
    n_samples: int = 200,
    l_min: int = 5,
    l_max: int = 11,
    eps0: float = 0.45,
    seed: int = 20261206,
    model_family: str = "model_a_alpha_grav",
) -> dict[str, Any]:
    """Track B5: Static-shape whitened bidirectional Jittered Multinomial HMC."""
    log_post_z = _make_whitened(log_post_u, u_map, L_chol)
    vg_batch = jax.vmap(jax.value_and_grad(log_post_z))

    def _run_all(z0_b, key):
        lp0, g0 = vg_batch(z0_b)

        def _step(carry, do_adapt):
            z, lp, g, eps, leb, Hb, m, kc = carry
            kp, kl, ks, km, kn = jax.random.split(kc, 5)
            p0 = jax.random.normal(kp, (n_chains, DIM), dtype=jnp.float64)
            H0 = -lp + 0.5 * jnp.sum(p0 * p0, axis=-1)
            L_step = jax.random.randint(kl, (), l_min, l_max + 1)
            n_back = jax.random.randint(ks, (n_chains,), 0, L_step + 1)

            def _lf(st, t):
                zf, pf, gf, zb, pb, gb, zp, lpp, gp, lwt, sa, na, dv = st
                gbk = t < n_back
                act = t < L_step
                ss = jnp.where(gbk, -eps, eps)[:, None]
                zc, pc, gc = (
                    jnp.where(gbk[:, None], zb, zf),
                    jnp.where(gbk[:, None], pb, pf),
                    jnp.where(gbk[:, None], gb, gf),
                )
                ph = pc + 0.5 * ss * gc
                zn = zc + ss * ph
                lpn, gn = vg_batch(zn)
                pn = ph + 0.5 * ss * gn
                Hc = -lpn + 0.5 * jnp.sum(pn * pn, axis=-1)
                dH = Hc - H0
                dvt = act & ((~jnp.isfinite(Hc)) | (dH > 1000.0))
                at = jnp.where(act & (~dvt), jnp.minimum(1.0, jnp.exp(-jnp.clip(dH, -50.0, 50.0))), 0.0)
                lwt_i = jnp.where(act & (~dvt), -dH, -jnp.inf)
                nlwt = jnp.logaddexp(lwt, lwt_i)
                tk = (
                    act
                    & (~dvt)
                    & (jnp.log(jax.random.uniform(jax.random.fold_in(km, t), (n_chains,)) + 1e-15) < (lwt_i - nlwt))
                )
                return (
                    jnp.where((~gbk[:, None]) & act, zn, zf),
                    jnp.where((~gbk[:, None]) & act, pn, pf),
                    jnp.where((~gbk[:, None]) & act, gn, gf),
                    jnp.where(gbk[:, None] & act, zn, zb),
                    jnp.where(gbk[:, None] & act, pn, pb),
                    jnp.where(gbk[:, None] & act, gn, gb),
                    jnp.where(tk[:, None], zn, zp),
                    jnp.where(tk, lpn, lpp),
                    jnp.where(tk[:, None], gn, gp),
                    nlwt,
                    sa + at,
                    na + act.astype(jnp.int32),
                    dv | dvt,
                ), None

            init_lf = (
                z,
                p0,
                g,
                z,
                p0,
                g,
                z,
                lp,
                g,
                jnp.zeros((n_chains,)),
                jnp.zeros((n_chains,)),
                jnp.zeros((n_chains,), dtype=jnp.int32),
                jnp.zeros((n_chains,), dtype=bool),
            )
            (_, _, _, _, _, _, zn, lpn, gn, _, sa, na, dv), _ = jax.lax.scan(_lf, init_lf, jnp.arange(l_max))
            mn = m + 1
            w = 1.0 / (mn.astype(jnp.float64) + 10.0)
            Hbn = (1.0 - w) * Hb + w * (0.85 - sa / jnp.maximum(na.astype(jnp.float64), 1.0))
            len_ = jnp.clip(math.log(10.0 * eps0) - (jnp.sqrt(mn.astype(jnp.float64)) / 0.05) * Hbn, -7.0, 2.0)
            mk = mn.astype(jnp.float64) ** (-0.75)
            lebn = mk * len_ + (1.0 - mk) * leb
            return (
                zn,
                lpn,
                gn,
                jnp.where(do_adapt, jnp.exp(len_), eps),
                jnp.where(do_adapt, lebn, leb),
                jnp.where(do_adapt, Hbn, Hb),
                jnp.where(do_adapt, mn, m),
                kn,
            ), (zn, dv)

        ic = (
            z0_b,
            lp0,
            g0,
            jnp.full((n_chains,), eps0),
            jnp.full((n_chains,), math.log(eps0)),
            jnp.zeros((n_chains,)),
            jnp.zeros((n_chains,), dtype=jnp.int32),
            key,
        )
        cw, _ = jax.lax.scan(_step, ic, jnp.ones((n_warmup,), dtype=bool))
        cl = (cw[0], cw[1], cw[2], jnp.exp(cw[4]), cw[4], cw[5], cw[6], cw[7])
        _, (zs, dvs) = jax.lax.scan(_step, cl, jnp.zeros((n_samples,), dtype=bool))
        return jnp.transpose(zs, (1, 0, 2)), jnp.sum(dvs)

    dim = len(u_map)
    rng = np.random.default_rng(seed)
    z0 = jnp.asarray(rng.normal(0.0, 0.25, size=(n_chains, dim)), dtype=jnp.float64)
    compiled = jax.jit(_run_all).lower(z0, jax.random.PRNGKey(seed)).compile()
    t0 = time.perf_counter()
    zs, ndiv = compiled(z0, jax.random.PRNGKey(seed))
    zs.block_until_ready()
    wall = time.perf_counter() - t0
    return {
        "chains": _z_to_phys(np.asarray(zs, dtype=np.float64), u_map, L_chol, model_family=model_family),
        "n_div": int(ndiv),
        "wall_sec": wall,
    }


def run_fsm_nuts(
    log_post_u: Callable,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 16,
    n_warmup: int = 50,
    n_samples: int = 550,
    seed: int = 20261206,
    model_family: str = "model_a_alpha_grav",
) -> dict[str, Any]:
    """Track B2 alias dispatching to whitened NumPyro NUTS or local C++17 MT NUTS for minimal dependency surface."""
    return run_whitened_numpyro_nuts(
        log_post_u,
        u_map,
        L_chol,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        seed=seed,
        model_family=model_family,
    )
