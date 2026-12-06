"""Compile + single-eval + batched ms kernel profiler (`wb profile --json`)."""

from __future__ import annotations

import platform
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..contracts import RunSpec
from ..likelihood.models import build_log_posterior, physical_to_unconstrained_np
from .mocks import generate_synthetic_dataset
from .pack import pack_catalog_for_spec

jax.config.update("jax_enable_x64", True)


def profile_kernels(
    likelihood: str = "bspline6d",
    n_pairs: int = 1024,
    batch_size: int = 8,
    n_orbits: int = 65_536,
) -> dict[str, Any]:
    """Measure compile time, single-eval latency, and batched `value_and_grad` latency in ms."""
    df = generate_synthetic_dataset(n_pairs=n_pairs, seed=42)
    spec = RunSpec(name=f"profile_{likelihood}", likelihood=likelihood, sampler="local-map", fit_beta_e=True)  # type: ignore[arg-type]
    packed = pack_catalog_for_spec(df, spec, n_orbits=n_orbits, n_triple_draws=16_384)
    _, lp_u = build_log_posterior(packed, spec)

    u0 = jnp.asarray(
        physical_to_unconstrained_np(np.array([0.05, 1.15, -0.5, -0.15, 0.0, 0.05, 1.8, 1.65])), dtype=jnp.float64
    )
    vg1 = jax.jit(jax.value_and_grad(lp_u))
    vgb = jax.jit(jax.vmap(jax.value_and_grad(lp_u)))

    tc0 = time.perf_counter()
    v1, g1 = vg1(u0)
    v1.block_until_ready()
    compile_single_sec = time.perf_counter() - tc0

    t0 = time.perf_counter()
    n_rep = 8
    for _ in range(n_rep):
        v1, g1 = vg1(u0)
        v1.block_until_ready()
    single_ms = (time.perf_counter() - t0) / n_rep * 1000.0

    ub = jnp.broadcast_to(u0[None, :], (batch_size, 8))
    tc1 = time.perf_counter()
    vb, _ = vgb(ub)
    vb.block_until_ready()
    compile_batch_sec = time.perf_counter() - tc1

    t1 = time.perf_counter()
    for _ in range(4):
        vb, _ = vgb(ub)
        vb.block_until_ready()
    batch_ms = (time.perf_counter() - t1) / 4.0 * 1000.0

    return {
        "likelihood": likelihood,
        "device": f"{platform.machine()} / {jax.devices()[0]}",
        "n_pairs_real": packed["n_real"],
        "n_pairs_pad": packed["n_pad"],
        "batch_size": batch_size,
        "pack_sec": packed["pack_sec"],
        "compile_single_sec": round(compile_single_sec, 3),
        "single_eval_ms": round(single_ms, 3),
        "compile_batch_sec": round(compile_batch_sec, 3),
        "batch_eval_ms": round(batch_ms, 3),
        "recommended_tier": "local-cpu-or-cpu-fanout" if single_ms < 25.0 else "modal-gpu-or-psis-is",
    }
