"""Pydantic v2 contracts & JSON Schema generators for `gaia-dr4-wb` (`RunSpec`, `FitResult`, `CatalogSchema`)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from gaia_dr4_io.protocol import (
    EXIT_BACKEND_MISSING,
    EXIT_BUDGET_GUARD,
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    CliEnvelope,
    CliError,
    emit_cli_envelope,
)
from pydantic import BaseModel, Field, model_validator

MassModelName = Literal["mamajek_v1", "eem2022", "hwang24_eval", "hwang24_mc"]
LikelihoodKind = Literal["bspline6d", "polar_harmonic", "exact3d_qr", "mond3d_bspline"]
SamplerBackend = Literal[
    "local-map",
    "local-cpu-nuts",
    "cpp-cpu-nuts",
    "whitened-nuts",
    "fsm-nuts",
    "chees-hmc",
    "jittered-mhmc",
    "psis-is",
    "modal-cpu-fanout",
    "modal-gpu",
    "cuda-megakernel",
]
GravityInterp = Literal["mls", "simple", "standard"]
GravityTheoryName = Literal[
    "scalar_qumond",
    "newton",
    "newton_tides",
    "qumond_mls",
    "qumond_simple",
    "qumond_standard",
    "aqual_mls",
    "aqual_simple",
    "aqual_standard",
    "isolated_mond",
    "mi_mond",
    "yukawa_screened",
]
GCOrientation = Literal["all", "parallel", "perpendicular"]
AnisoMode = Literal["iso", "gh3_excess", "gh3x3"]
ModelFamily = Literal["model_a_alpha_grav", "model_b_binned_gamma", "mond3d_fixed_theory", "mond3d_free_a0"]


class RunSpec(BaseModel):
    """Declarative, diffable specification driving every fit, ablation, jackknife, or mock run."""

    name: str = Field(..., description="Unique human-readable experiment identifier")
    description: str = Field("", description="Short scientific description")
    model_family: ModelFamily = Field(
        "model_a_alpha_grav", description="Model A (alpha_grav) or Model B (binned gamma_g)"
    )
    mass_model: MassModelName = Field("eem2022", description="Pluggable main-sequence mass-luminosity relation")
    likelihood: LikelihoodKind = Field("bspline6d", description="Pure-binary likelihood kernel")
    table_dtype: Literal["float32", "float64"] = Field("float32", description="6D B-spline table precision")
    polar_k_harm: int = Field(
        8, ge=4, le=12, description="Number of cos(2k phi) harmonics if likelihood=='polar_harmonic'"
    )
    polar_n_r: int = Field(96, ge=32, le=192)
    aniso_mode: AnisoMode = Field("gh3_excess", description="Anisotropic error quadrature mode for exact3d_qr")
    e_max: float = Field(0.999, ge=0.90, le=0.9999)
    fit_beta_e: bool = Field(True, description="Fit free high-e Beta exponent beta_e (False fixes beta_e=0)")
    symmetric_qumond_triples: bool = Field(True, description="Use 7-knot alpha_grav-scaled surviving triples")
    f_dark_wd_raw: float = Field(0.12, ge=0.0, le=0.50, description="Raw dark inner white-dwarf branch fraction")
    g_ext_over_a0: float = Field(1.8, ge=0.0, le=4.0, description="Galactic external field g_ext / a_0")
    gravity_interp: GravityInterp = Field("mls", description="MOND interpolation function")
    gravity_theory: GravityTheoryName = Field(
        "scalar_qumond", description="Gravity theory for 3D MOND simulator or PDE-LUT override"
    )
    gc_orientation: GCOrientation = Field(
        "all", description="Galactic-Center sky alignment slice ('all', 'parallel', 'perpendicular')"
    )
    mond3d_orbits: int = Field(8192, ge=256, le=65536, description="3D simulated orbits per a/r_M shell")
    vt_max: float = Field(2.5, ge=1.0, le=5.0, description="2D disk truncation radius in v_tilde")
    sky_hemisphere: Literal["all", "north", "south"] = Field("all")
    drop_sky_patch: int | None = Field(None, ge=0, le=11, description="Optional 12-patch leave-one-out jackknife index")
    sampler: SamplerBackend = Field("local-map")
    n_chains: int = Field(4, ge=1, le=512)
    n_warmup: int = Field(100, ge=0, le=4000)
    n_samples: int = Field(1000, ge=10, le=65536)
    is_draws: int = Field(32768, ge=1024, le=131072, description="Sobol Student-t_6 IS draws for sampler=='psis-is'")
    seed: int = Field(20261206)
    max_budget_usd: float = Field(2.00, ge=0.0, le=50.0)

    def spec_hash(self) -> str:
        payload = self.model_dump_json(exclude={"description", "max_budget_usd"}).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]


class ConvergenceGate(BaseModel):
    """Fail-closed inference convergence & health certificate."""

    converged: bool
    max_rhat: float | None = None
    min_ess_bulk: float | None = None
    min_ess_tail: float | None = None
    n_divergences: int = 0
    psis_khat: float | None = None
    optimizer_converged: bool | None = None
    hessian_pd: bool | None = None
    quarantined: bool = False
    failure_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_fail_closed(self) -> ConvergenceGate:
        reasons = list(self.failure_reasons)
        if self.max_rhat is not None and (not math.isfinite(self.max_rhat) or self.max_rhat > 1.015):
            reasons.append(f"max_rhat={self.max_rhat:.4f} > 1.015")
        if self.min_ess_bulk is not None and (not math.isfinite(self.min_ess_bulk) or self.min_ess_bulk < 400.0):
            reasons.append(f"min_ess_bulk={self.min_ess_bulk:.1f} < 400")
        if self.n_divergences > 0:
            reasons.append(f"n_divergences={self.n_divergences} > 0")
        if self.psis_khat is not None and (not math.isfinite(self.psis_khat) or self.psis_khat >= 0.50):
            reasons.append(f"psis_khat={self.psis_khat:.4f} >= 0.50")
        if self.optimizer_converged is False:
            reasons.append("optimizer_converged=False")
        if self.hessian_pd is False:
            reasons.append("hessian_pd=False")
        self.failure_reasons = list(dict.fromkeys(reasons))
        if reasons:
            self.converged = False
            self.quarantined = True
        return self


class ParameterSummary(BaseModel):
    name: str
    median: float
    mean: float
    std: float
    q16: float
    q84: float


class FitResult(BaseModel):
    """Structured output persisted atomically per RunSpec."""

    spec_name: str
    spec_hash: str
    code_hash: str
    git_sha: str | None = None
    catalog_sha256: str | None = None
    table_hash: str | None = None
    sens_used_fallback: bool | None = None
    n_pairs: int
    sampler: str
    hardware: str
    wall_sec: float
    cost_usd: float = 0.0
    log_post_map: float | None = None
    lnz_marginal: float | None = None
    lnz_se: float | None = None
    lnz_psis_khat: float | None = None
    delta_lnz_qumond_minus_newton: float | None = None
    gate: ConvergenceGate
    parameters: dict[str, ParameterSummary] = Field(default_factory=dict)
    param_names: list[str] | None = None
    param_corr: list[list[float]] | None = None
    verdict: Literal[
        "NEWTONIAN_CONSISTENT_SCALAR_QUMOND_TEMPLATE_DISFAVORED",
        "MOND_TEMPLATE_FAVORED",
        "INCONCLUSIVE",
        "QUARANTINED",
    ] = "INCONCLUSIVE"
    notes: str = ""


class CatalogColumn(BaseModel):
    name: str
    dtype: str
    units: str
    description: str
    nullable: bool = True


# Exact 63-column v1.1 primary catalog contract (matching dr4_wb_primary_catalog.parquet)
CATALOG_COLUMNS: list[CatalogColumn] = [
    CatalogColumn(
        name="source_id_1", dtype="int64", units="id", description="Gaia DR4 source_id of primary star", nullable=False
    ),
    CatalogColumn(
        name="source_id_2",
        dtype="int64",
        units="id",
        description="Gaia DR4 source_id of secondary star",
        nullable=False,
    ),
    CatalogColumn(name="ra_1", dtype="float64", units="deg", description="ICRS right ascension of star 1 (J2017.5)"),
    CatalogColumn(name="dec_1", dtype="float64", units="deg", description="ICRS declination of star 1 (J2017.5)"),
    CatalogColumn(name="ra_2", dtype="float64", units="deg", description="ICRS right ascension of star 2 (J2017.5)"),
    CatalogColumn(name="dec_2", dtype="float64", units="deg", description="ICRS declination of star 2 (J2017.5)"),
    CatalogColumn(name="l_gal_1", dtype="float64", units="deg", description="Galactic longitude of star 1"),
    CatalogColumn(name="b_gal_1", dtype="float64", units="deg", description="Galactic latitude of star 1"),
    CatalogColumn(
        name="d_pc",
        dtype="float64",
        units="pc",
        description="Inverse-variance weighted common pair distance 1000/plx_sys",
    ),
    CatalogColumn(
        name="plx_sys", dtype="float64", units="mas", description="Inverse-variance weighted systemic parallax"
    ),
    CatalogColumn(name="plx_sys_err", dtype="float64", units="mas", description="Uncertainty on systemic parallax"),
    CatalogColumn(name="theta_arcsec", dtype="float64", units="arcsec", description="Exact chord angular separation"),
    CatalogColumn(name="s_au", dtype="float64", units="AU", description="Projected physical separation at d_pc"),
    CatalogColumn(name="g_1", dtype="float32", units="mag", description="Observed Gaia G magnitude of star 1"),
    CatalogColumn(name="g_2", dtype="float32", units="mag", description="Observed Gaia G magnitude of star 2"),
    CatalogColumn(name="bp_rp_obs_1", dtype="float64", units="mag", description="Observed Gaia BP-RP color of star 1"),
    CatalogColumn(name="bp_rp_obs_2", dtype="float64", units="mag", description="Observed Gaia BP-RP color of star 2"),
    CatalogColumn(name="bp_rp_1", dtype="float64", units="mag", description="3D-dust dereddened BP-RP color of star 1"),
    CatalogColumn(name="bp_rp_2", dtype="float64", units="mag", description="3D-dust dereddened BP-RP color of star 2"),
    CatalogColumn(
        name="a550_pair",
        dtype="float64",
        units="mag",
        description="Lallement+22/Vergely+22 3D cumulative A_550 at shared pair (l,b,d)",
    ),
    CatalogColumn(name="ag_3d_1", dtype="float64", units="mag", description="Babusiaux+18 3D-dust A_G for star 1"),
    CatalogColumn(name="ag_3d_2", dtype="float64", units="mag", description="Babusiaux+18 3D-dust A_G for star 2"),
    CatalogColumn(
        name="m_g_1", dtype="float64", units="mag", description="3D-dust extinction-corrected absolute M_G of star 1"
    ),
    CatalogColumn(
        name="m_g_2", dtype="float64", units="mag", description="3D-dust extinction-corrected absolute M_G of star 2"
    ),
    CatalogColumn(
        name="cmd_delta_mg_dr4_1",
        dtype="float64",
        units="mag",
        description="Vertical offset of star 1 from empirical DR4 single-star MS ridge",
    ),
    CatalogColumn(
        name="cmd_delta_mg_dr4_2",
        dtype="float64",
        units="mag",
        description="Vertical offset of star 2 from empirical DR4 single-star MS ridge",
    ),
    CatalogColumn(name="mh_1", dtype="float64", units="dex", description="Metallicity [M/H] estimate for star 1"),
    CatalogColumn(name="mh_2", dtype="float64", units="dex", description="Metallicity [M/H] estimate for star 2"),
    CatalogColumn(name="mass_1", dtype="float64", units="Msun", description="Primary stellar mass"),
    CatalogColumn(name="mass_2", dtype="float64", units="Msun", description="Secondary stellar mass"),
    CatalogColumn(name="m_tot", dtype="float64", units="Msun", description="Total binary mass mass_1 + mass_2"),
    CatalogColumn(
        name="q_wide", dtype="float64", units="1", description="Wide-binary mass ratio min(m1,m2)/max(m1,m2)"
    ),
    CatalogColumn(
        name="v_par",
        dtype="float64",
        units="km/s",
        description="Perspective-corrected sky-plane velocity parallel to pair separation",
    ),
    CatalogColumn(
        name="v_perp",
        dtype="float64",
        units="km/s",
        description="Perspective-corrected sky-plane velocity perpendicular to pair separation",
    ),
    CatalogColumn(
        name="v_sky",
        dtype="float64",
        units="km/s",
        description="Perspective-corrected total sky-plane relative velocity",
    ),
    CatalogColumn(
        name="v_circ", dtype="float64", units="km/s", description="Newtonian circular speed sqrt(G M_tot / s)"
    ),
    CatalogColumn(
        name="sigma_v_sky_rms",
        dtype="float64",
        units="km/s",
        description="Trace-based isotropic 1D sky-plane velocity error",
    ),
    CatalogColumn(name="sig_v_par", dtype="float64", units="km/s", description="Formal 1D error on v_par"),
    CatalogColumn(name="sig_v_perp", dtype="float64", units="km/s", description="Formal 1D error on v_perp"),
    CatalogColumn(name="vpar_tilde", dtype="float64", units="1", description="Dimensionless v_par / v_circ"),
    CatalogColumn(name="vperp_tilde", dtype="float64", units="1", description="Dimensionless v_perp / v_circ"),
    CatalogColumn(name="v_tilde", dtype="float64", units="1", description="Dimensionless v_sky / v_circ"),
    CatalogColumn(name="a_n", dtype="float64", units="m/s^2", description="Newtonian acceleration G M_tot / s^2"),
    CatalogColumn(
        name="drv_corr",
        dtype="float64",
        units="km/s",
        description="Perspective-corrected 3D radial velocity difference",
    ),
    CatalogColumn(name="drv_err", dtype="float64", units="km/s", description="Uncertainty on drv_corr"),
    CatalogColumn(name="v_sys_t_kms", dtype="float64", units="km/s", description="Systemic tangential space velocity"),
    CatalogColumn(name="ruwe_1", dtype="float32", units="1", description="Gaia DR4 RUWE of star 1"),
    CatalogColumn(name="ruwe_2", dtype="float32", units="1", description="Gaia DR4 RUWE of star 2"),
    CatalogColumn(
        name="rv_n_good_1", dtype="float64", units="count", description="Hygiene-passing RVS epoch count for star 1"
    ),
    CatalogColumn(
        name="rv_n_good_2", dtype="float64", units="count", description="Hygiene-passing RVS epoch count for star 2"
    ),
    CatalogColumn(
        name="rv_t4_excess_1", dtype="float64", units="1", description="Student-t nu=4 RVS scatter excess for star 1"
    ),
    CatalogColumn(
        name="rv_t4_excess_2", dtype="float64", units="1", description="Student-t nu=4 RVS scatter excess for star 2"
    ),
    CatalogColumn(
        name="rv_slope_snr_1",
        dtype="float64",
        units="sigma",
        description="Student-t nu=4 linear RV acceleration SNR for star 1",
    ),
    CatalogColumn(
        name="rv_slope_snr_2",
        dtype="float64",
        units="sigma",
        description="Student-t nu=4 linear RV acceleration SNR for star 2",
    ),
    CatalogColumn(
        name="ea_n_tr_1", dtype="float64", units="count", description="AGIS along-scan transit count for star 1"
    ),
    CatalogColumn(
        name="ea_n_tr_2", dtype="float64", units="count", description="AGIS along-scan transit count for star 2"
    ),
    CatalogColumn(
        name="ea_t4_excess_1", dtype="float64", units="1", description="Student-t nu=4 AL astrometric excess for star 1"
    ),
    CatalogColumn(
        name="ea_t4_excess_2", dtype="float64", units="1", description="Student-t nu=4 AL astrometric excess for star 2"
    ),
    CatalogColumn(
        name="ea_acc_snr_t4_1",
        dtype="float64",
        units="sigma",
        description="7-parameter AL astrometric acceleration SNR for star 1",
    ),
    CatalogColumn(
        name="ea_acc_snr_t4_2",
        dtype="float64",
        units="sigma",
        description="7-parameter AL astrometric acceleration SNR for star 2",
    ),
    CatalogColumn(
        name="in_strict_clean",
        dtype="bool",
        units="flag",
        description="Membership in v1.1 strict clean primary sample (N=6,061)",
    ),
    CatalogColumn(
        name="p_bg_prior",
        dtype="float64",
        units="1",
        description="Empirical shifted-sky chance-alignment prior probability",
    ),
    CatalogColumn(
        name="sky_patch",
        dtype="int64",
        units="index",
        description="Equal-area 12-patch jackknife sky region index (0..11)",
    ),
]


# Optional diagnostic & Fisher-sensitivity columns preserved alongside the 63-column core contract
OPTIONAL_DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "in_primary_q98",
    "in_strict_q95",
    "ea_sens_a_3p0yr_mas_1",
    "ea_sens_a_3p0yr_mas_2",
    "ea_acc_err_masyr2_1",
    "ea_acc_err_masyr2_2",
    "rv_sens_k_100d_1",
    "rv_sens_k_100d_2",
    "rv_slope_err_1",
    "rv_slope_err_2",
    "ea_pa_align_ratio_1",
    "ea_pa_align_ratio_2",
    "ea_mp_frac_1",
    "ea_mp_frac_2",
    "ea_bl_frac_1",
    "ea_bl_frac_2",
    "rv_n_bit62_rej_1",
    "rv_n_bit62_rej_2",
    "rv_sb2_frac_1",
    "rv_sb2_frac_2",
)


class CatalogSchema(BaseModel):
    version: str = "1.1.0"
    n_columns: int = len(CATALOG_COLUMNS)
    columns: list[CatalogColumn] = Field(default_factory=lambda: list(CATALOG_COLUMNS))


def export_json_schemas(schema_dir: Path) -> dict[str, Path]:
    """Generate canonical JSON Schema files checked in CI."""
    schema_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "run_spec.schema.json": RunSpec.model_json_schema(),
        "fit_result.schema.json": FitResult.model_json_schema(),
        "cli_envelope.schema.json": CliEnvelope.model_json_schema(),
        "catalog.schema.json": CatalogSchema().model_dump(),
    }
    paths: dict[str, Path] = {}
    for fname, obj in outputs.items():
        p = schema_dir / fname
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths[fname] = p
    return paths


__all__ = [
    "CATALOG_COLUMNS",
    "CatalogColumn",
    "CatalogSchema",
    "CliEnvelope",
    "CliError",
    "ConvergenceGate",
    "EXIT_BACKEND_MISSING",
    "EXIT_BUDGET_GUARD",
    "EXIT_GATE_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "FitResult",
    "OPTIONAL_DIAGNOSTIC_COLUMNS",
    "ParameterSummary",
    "RunSpec",
    "emit_cli_envelope",
    "export_json_schemas",
]
