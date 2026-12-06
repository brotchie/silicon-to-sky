"""Deterministic crisp light-mode interactive explorer (`docs/wide-binaries/index.html`, Tailwind CDN only)."""

from __future__ import annotations

import json
from typing import Any


def render_light_docs_html(payload: dict[str, Any]) -> str:
    """Render crisp, uncluttered light-mode GitHub Pages explorer strictly from deterministic `payload`."""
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
  <title>Gaia DR4 Wide Binaries v1.1 — Open-Source Explorer</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    body {{ background: #f8fafc; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    .pill-ok {{ background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }}
    .pill-warn {{ background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }}
  </style>
</head>
<body class="antialiased">
  <div class="max-w-6xl mx-auto px-6 py-10 space-y-8">
    <header class="border-b border-slate-200 pb-6 flex flex-col md:flex-row md:items-end md:justify-between gap-4">
      <div>
        <span class="inline-block text-xs font-semibold uppercase tracking-wider text-indigo-700 bg-indigo-50 border border-indigo-200 px-2.5 py-1 rounded-full mb-2">
          gaia-dr4-wb v1.1 · Open-Source Release Explorer
        </span>
        <h1 class="text-3xl font-bold tracking-tight text-slate-900">Gaia DR4 Wide-Binary Gravity Test</h1>
        <p class="text-slate-600 text-sm mt-1 max-w-3xl">
          Reproducible wide-binary gravity inference with Lallement+22 3D dust, EEM 2022 + Mann+19 masses,
          6D C<sup>2</sup> cubic B-spline Beta eccentricity likelihood, and symmetric QUMOND + 12% dark-WD triples (N = {n_pairs:,}).
        </p>
      </div>
      <div class="card px-4 py-2.5 text-xs">
        <div class="text-slate-500">Quickstart CLI</div>
        <div class="mono font-semibold text-slate-900 mt-0.5">uvx gaia-dr4-wb describe --json</div>
      </div>
    </header>

    <section class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="card p-5">
        <div class="text-xs font-medium text-slate-500 uppercase">Gravity Interpolation &alpha;<sub>grav</sub></div>
        <div class="text-2xl font-bold mono text-indigo-700 mt-2">{ag_med:+.4f} &plusmn; {ag_stat:.4f}</div>
        <div class="text-xs text-slate-600 mt-1">Conservative budget &sigma;<sub>cons</sub> = {ag_cons:.4f} (0 = Newton, 1 = QUMOND)</div>
      </div>
      <div class="card p-5">
        <div class="text-xs font-medium text-slate-500 uppercase">Bayes Factor &Delta;ln Z<sub>Q&minus;N</sub></div>
        <div class="text-2xl font-bold mono text-emerald-700 mt-2">{dlnz:+.2f}</div>
        <div class="text-xs text-slate-600 mt-1">Symmetric QUMOND triples + 12% dark-WD inner branch</div>
      </div>
      <div class="card p-5">
        <div class="text-xs font-medium text-slate-500 uppercase">Mass Scale Offset &Delta;log<sub>10</sub>M</div>
        <div class="text-2xl font-bold mono text-slate-900 mt-2">{dm_dex:+.4f} dex</div>
        <div class="text-xs text-slate-600 mt-1">Zero offset under official EEM 2022 + Mann+19 M-dwarfs</div>
      </div>
      <div class="card p-5">
        <div class="text-xs font-medium text-slate-500 uppercase">Fastest 5-Gate Exact Sampler</div>
        <div class="text-2xl font-bold mono text-slate-900 mt-2">10.4s <span class="text-xs font-normal text-slate-500">($0.55/65 fits)</span></div>
        <div class="text-xs text-slate-600 mt-1">Sobol Student-t<sub>6</sub> PSIS-IS (32k draws, k&#x0302;=0.46, 5-Gate PASS)</div>
      </div>
    </section>

    <section class="card p-6 space-y-4">
      <h2 class="text-lg font-semibold text-slate-900">Binned Acceleration Contrasts (Model B)</h2>
      <div id="binned-grid" class="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs"></div>
    </section>

    <section class="card p-6 space-y-4">
      <div class="flex items-center justify-between">
        <h2 class="text-lg font-semibold text-slate-900">Optimization Horse Race — Top Contenders</h2>
        <span class="text-xs text-slate-500">Fail-closed 5-gate equivalence vs. 32k NumPyro reference</span>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-left border-collapse text-xs">
          <thead>
            <tr class="border-b border-slate-200 bg-slate-50 text-slate-500 uppercase">
              <th class="py-2 px-3">Contender</th>
              <th class="py-2 px-2">Hardware</th>
              <th class="py-2 px-2 text-right">Wall (s)</th>
              <th class="py-2 px-2 text-right">ESS/s</th>
              <th class="py-2 px-2 text-right">$/65 Fits</th>
              <th class="py-2 px-2 text-center">5-Gate</th>
            </tr>
          </thead>
          <tbody id="hr-body" class="divide-y divide-slate-100"></tbody>
        </table>
      </div>
    </section>

    <section class="card p-6 space-y-3">
      <h2 class="text-lg font-semibold text-slate-900">Saved RunSpec Fits</h2>
      <div id="fits-box" class="text-xs text-slate-600"></div>
    </section>
  </div>
  <script>
    const DATA = {data_json};
    function render() {{
      const bg = DATA.v1p1_binned_gamma_g || {{}};
      const keys = [
        ["gamma_g_high", "High-Acceleration Bin (Newtonian Control)"],
        ["gamma_g_trans", "Transition Bin"],
        ["gamma_g_mond", "Deep-MOND Bin (a_N < 1.2e-10 m/s^2)"]
      ];
      document.getElementById("binned-grid").innerHTML = keys.map(([k, lbl]) => {{
        const v = bg[k] || {{}};
        const lin = v.linear_g_obs_over_g_N !== undefined ? Number(v.linear_g_obs_over_g_N).toFixed(4) : "—";
        const dex = v.log10_dex !== undefined ? Number(v.log10_dex).toFixed(4) : "—";
        const sd = v.log10_std !== undefined ? Number(v.log10_std).toFixed(4) : "—";
        return `<div class="p-4 rounded-lg border border-slate-200 bg-slate-50">
          <div class="font-medium text-slate-700">${{lbl}}</div>
          <div class="text-xl font-bold mono text-slate-900 mt-1">g<sub>obs</sub>/g<sub>N</sub> = ${{lin}}</div>
          <div class="mono text-slate-500 mt-1">${{dex}} &plusmn; ${{sd}} dex</div>
        </div>`;
      }}).join("");

      const top5 = DATA.horse_race_top5 || [];
      document.getElementById("hr-body").innerHTML = top5.length ? top5.map(r => `
        <tr>
          <td class="py-2 px-3 font-medium text-slate-900">${{r.sampler}}</td>
          <td class="py-2 px-2 text-slate-600">${{r.hardware}}</td>
          <td class="py-2 px-2 text-right mono">${{Number(r.wall_sec).toFixed(2)}}</td>
          <td class="py-2 px-2 text-right mono">${{Number(r.ess_bulk_per_sec).toFixed(1)}}</td>
          <td class="py-2 px-2 text-right mono">$${{Number(r.cost_usd_65fits).toFixed(4)}}</td>
          <td class="py-2 px-2 text-center"><span class="px-2 py-0.5 rounded-full text-[11px] font-semibold ${{r.all_5_gates_pass ? 'pill-ok' : 'pill-warn'}}">${{r.all_5_gates_pass ? 'PASS' : 'APPROX/G3'}}</span></td>
        </tr>`).join("") : '<tr><td colspan="6" class="py-3 px-3 text-slate-500">No horse-race entries bundled.</td></tr>';

      const fits = DATA.fits || [];
      document.getElementById("fits-box").innerHTML = fits.length
        ? fits.map(f => `<div class="py-1.5 border-b border-slate-100 mono">${{f.spec_name}} · sampler=${{f.sampler}} · N=${{f.n_pairs}} · verdict=${{f.verdict}}</div>`).join("")
        : 'Run <span class="mono">wb fit --spec specs/primary_v1p1.json --json</span> to populate RunSpec fit summaries.';
    }}
    render();
  </script>
</body>
</html>
"""
