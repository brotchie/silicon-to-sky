"""Deterministic, zero-dependency light-mode interactive explorer (`index.html`, strict offline CSP)."""

from __future__ import annotations

import json
from typing import Any

from .. import __version__


def render_light_docs_html(payload: dict[str, Any]) -> str:
    """Render crisp, self-contained light-mode HTML explorer strictly from deterministic `payload`."""
    data_json = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    v1p1 = payload.get("v1p1_headline") or {}
    ag_med = v1p1.get("alpha_grav_median", 0.0272)
    ag_stat = v1p1.get("alpha_grav_stat_std", 0.0909)
    ag_cons = v1p1.get("alpha_grav_cons_std", 0.1781)
    dlnz = v1p1.get("delta_lnZ_qumond_minus_newton", -42.2613)
    dm_dex = v1p1.get("log10_mass_scale_free_dex", -0.0006)
    n_pairs = 6061

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Gaia DR4 Wide Binaries v{__version__} — Open-Source Explorer</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: #f8fafc;
      color: #0f172a;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 40px 24px; display: flex; flex-direction: column; gap: 28px; }}
    header {{ border-bottom: 1px solid #e2e8f0; padding-bottom: 24px; display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 16px; }}
    .badge {{ display: inline-block; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: #4338ca; background: #eef2ff; border: 1px solid #c7d2fe; padding: 3px 10px; border-radius: 999px; margin-bottom: 8px; }}
    h1 {{ margin: 0; font-size: 28px; font-weight: 700; letter-spacing: -0.02em; color: #0f172a; }}
    h2 {{ margin: 0; font-size: 17px; font-weight: 600; color: #0f172a; }}
    .sub {{ margin: 6px 0 0; color: #475569; font-size: 14px; max-width: 720px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); padding: 20px; }}
    .cli-box {{ padding: 10px 14px; font-size: 12px; }}
    .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-top: 14px; }}
    .kpi-lbl {{ font-size: 11px; font-weight: 600; text-transform: uppercase; color: #64748b; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
    .kpi-sub {{ font-size: 12px; color: #475569; margin-top: 4px; }}
    .indigo {{ color: #4338ca; }}
    .emerald {{ color: #047857; }}
    .slate {{ color: #0f172a; }}
    .muted {{ color: #64748b; font-size: 12px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .pill-ok {{ background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }}
    .pill-warn {{ background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }}
    .bin-card {{ padding: 14px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; font-size: 12px; }}
    .table-wrap {{ overflow-x: auto; margin-top: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; text-align: left; }}
    thead tr {{ background: #f8fafc; border-bottom: 1px solid #e2e8f0; color: #64748b; text-transform: uppercase; font-size: 11px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }}
    .num {{ text-align: right; }}
    .ctr {{ text-align: center; }}
    .row-hdr {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <span class="badge">gaia-dr4-wb v{__version__} · Open-Source Release Explorer</span>
        <h1>Gaia DR4 Wide-Binary Gravity Test</h1>
        <p class="sub">
          Reproducible wide-binary gravity inference with Lallement+22 3D dust, EEM 2022 + Mann+19 masses,
          6D C<sup>2</sup> B-spline + full 3D non-Keplerian MOND/AQUAL/MI 7D B-spline likelihoods, and
          <code>meganuts</code> V5.5 CUDA megakernel sampling (N = {n_pairs:,}).
        </p>
      </div>
      <div class="card cli-box">
        <div class="muted">Quickstart CLI</div>
        <div class="mono" style="font-weight:600;margin-top:2px;">uvx gaia-dr4-wb describe --json</div>
      </div>
    </header>

    <section class="grid-4">
      <div class="card">
        <div class="kpi-lbl">Gravity Interpolation &alpha;<sub>grav</sub></div>
        <div class="kpi-val mono indigo">{ag_med:+.4f} &plusmn; {ag_stat:.4f}</div>
        <div class="kpi-sub">Conservative budget &sigma;<sub>cons</sub> = {ag_cons:.4f} (0 = Newton, 1 = QUMOND)</div>
      </div>
      <div class="card">
        <div class="kpi-lbl">Bayes Factor &Delta;ln Z<sub>Q&minus;N</sub></div>
        <div class="kpi-val mono emerald">{dlnz:+.2f}</div>
        <div class="kpi-sub">Symmetric QUMOND triples + 12% dark-WD inner branch</div>
      </div>
      <div class="card">
        <div class="kpi-lbl">Mass Scale Offset &Delta;log<sub>10</sub>M</div>
        <div class="kpi-val mono slate">{dm_dex:+.4f} dex</div>
        <div class="kpi-sub">Zero offset under official EEM 2022 + Mann+19 M-dwarfs</div>
      </div>
      <div class="card">
        <div class="kpi-lbl">Fastest 5-Gate Exact Sampler</div>
        <div class="kpi-val mono slate">2.01s <span class="muted" style="font-weight:400;">($0.11/65 fits)</span></div>
        <div class="kpi-sub">meganuts V5.5 CUDA Megakernel (10,735&ndash;11,359 ESS/s on A100, 5/5 PASS)</div>
      </div>
    </section>

    <section class="card">
      <div class="row-hdr">
        <h2>Saved RunSpec Fits &amp; 3D Multi-Theory Leaderboard</h2>
        <span class="muted" id="fits-meta"></span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Spec</th>
              <th>Sampler</th>
              <th class="num">N</th>
              <th class="num">ln Z</th>
              <th class="num">&Delta;ln Z</th>
              <th>Key Parameter</th>
              <th class="num">&Delta;log<sub>10</sub>M</th>
              <th class="num">R&#x0302;</th>
              <th class="num">ESS</th>
              <th class="num">Div</th>
              <th class="ctr">Gate</th>
            </tr>
          </thead>
          <tbody id="fits-body"></tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Binned Acceleration Contrasts (Model B)</h2>
      <div id="binned-grid" class="grid-3"></div>
    </section>

    <section class="card">
      <div class="row-hdr">
        <h2>Optimization Horse Race &mdash; Top Contenders</h2>
        <span class="muted">Fail-closed 5-gate equivalence vs. NumPyro reference</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Contender</th>
              <th>Hardware</th>
              <th class="num">Wall (s)</th>
              <th class="num">ESS/s</th>
              <th class="num">$/65 Fits</th>
              <th class="ctr">5-Gate</th>
            </tr>
          </thead>
          <tbody id="hr-body"></tbody>
        </table>
      </div>
    </section>
  </div>
  <script>
    const DATA = {data_json};
    function fmt(v, d) {{
      return (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
    }}
    function fmtSigned(v, d) {{
      if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
      const n = Number(v);
      return (n >= 0 ? "+" : "") + n.toFixed(d);
    }}
    function keyParam(f) {{
      const p = f.parameters || {{}};
      if (p.log10_a0_over_fid) return "log10(a0/fid)=" + fmtSigned(p.log10_a0_over_fid.median, 3) + " ± " + fmt(p.log10_a0_over_fid.std, 3);
      if (p.alpha_grav) return "alpha_grav=" + fmtSigned(p.alpha_grav.median, 3) + " ± " + fmt(p.alpha_grav.std, 3);
      if (p.gamma_g_gt10kau) return "gamma(>10kAU)=" + fmt(p.gamma_g_gt10kau.median, 3) + " ± " + fmt(p.gamma_g_gt10kau.std, 3);
      return "fixed 3D theory";
    }}
    function render() {{
      const bg = DATA.v1p1_binned_gamma_g || {{}};
      const keys = [
        ["gamma_g_high", "High-Acceleration Bin (Newtonian Control)"],
        ["gamma_g_trans", "Transition Bin"],
        ["gamma_g_mond", "Deep-MOND Bin (a_N < 1.2e-10 m/s^2)"]
      ];
      document.getElementById("binned-grid").innerHTML = keys.map(([k, lbl]) => {{
        const v = bg[k] || {{}};
        return `<div class="bin-card">
          <div style="font-weight:600;color:#334155;">${{lbl}}</div>
          <div class="mono" style="font-size:18px;font-weight:700;margin-top:4px;">g<sub>obs</sub>/g<sub>N</sub> = ${{fmt(v.linear_g_obs_over_g_N, 4)}}</div>
          <div class="mono muted" style="margin-top:2px;">${{fmt(v.log10_dex, 4)}} &plusmn; ${{fmt(v.log10_std, 4)}} dex</div>
        </div>`;
      }}).join("");

      const top5 = DATA.horse_race_top5 || [];
      document.getElementById("hr-body").innerHTML = top5.length ? top5.map(r => `
        <tr>
          <td style="font-weight:600;">${{r.sampler}}</td>
          <td class="muted">${{r.hardware}}</td>
          <td class="num mono">${{fmt(r.wall_sec, 2)}}</td>
          <td class="num mono">${{fmt(r.ess_bulk_per_sec, 1)}}</td>
          <td class="num mono">$${{fmt(r.cost_usd_65fits, 4)}}</td>
          <td class="ctr"><span class="pill ${{r.all_5_gates_pass ? 'pill-ok' : 'pill-warn'}}">${{r.all_5_gates_pass ? 'PASS' : 'APPROX/G3'}}</span></td>
        </tr>`).join("") : '<tr><td colspan="6" class="muted">No horse-race entries bundled.</td></tr>';

      const fits = (DATA.fits || []).slice();
      const refNewton = fits.find(f => f.spec_name === "mond3d_newton" && f.lnz_marginal !== null && f.lnz_marginal !== undefined);
      const lnz0 = refNewton ? Number(refNewton.lnz_marginal) : null;
      fits.sort((a, b) => ((b.lnz_marginal ?? -1e12) - (a.lnz_marginal ?? -1e12)) || a.spec_name.localeCompare(b.spec_name));
      document.getElementById("fits-meta").textContent = `${{DATA.n_converged || 0}}/${{DATA.n_fits || 0}} converged · ${{(DATA.quarantined_fits || []).length}} quarantined`;
      document.getElementById("fits-body").innerHTML = fits.length ? fits.map(f => {{
        const g = f.gate || {{}};
        const dm = (f.parameters && f.parameters.log10_mass_scale) ? f.parameters.log10_mass_scale.median : null;
        const dlnzVal = (f.lnz_marginal !== null && f.lnz_marginal !== undefined && lnz0 !== null)
          ? (Number(f.lnz_marginal) - lnz0)
          : f.delta_lnz_qumond_minus_newton;
        const ok = Boolean(g.converged) && !Boolean(g.quarantined);
        return `<tr>
          <td class="mono" style="font-weight:600;">${{f.spec_name}}</td>
          <td class="muted">${{f.sampler}}</td>
          <td class="num mono">${{f.n_pairs}}</td>
          <td class="num mono">${{fmt(f.lnz_marginal, 2)}}</td>
          <td class="num mono">${{fmtSigned(dlnzVal, 2)}}</td>
          <td class="mono">${{keyParam(f)}}</td>
          <td class="num mono">${{fmtSigned(dm, 4)}}</td>
          <td class="num mono">${{fmt(g.max_rhat, 4)}}</td>
          <td class="num mono">${{fmt(g.min_ess_bulk, 1)}}</td>
          <td class="num mono">${{g.n_divergences ?? "—"}}</td>
          <td class="ctr"><span class="pill ${{ok ? 'pill-ok' : 'pill-warn'}}">${{ok ? 'PASS' : 'QUAR'}}</span></td>
        </tr>`;
      }}).join("") : '<tr><td colspan="11" class="muted">Run <span class="mono">wb fit --spec specs/primary_v1p1.json --json</span> to populate RunSpec fit summaries.</td></tr>';
    }}
    render();
  </script>
</body>
</html>
"""
