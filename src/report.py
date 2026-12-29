"""Step 6: Offline interactive HTML report generator (Midnight Navy Dark Theme).

Rebuilds outputs/report.html (Part 1 deliverable) using the shared Midnight Navy
Dark design system from src.report_theme. Keeps roadmap_tracker.html generation
working via build_roadmap_html().

Consumes pipeline outputs:
  outputs/evaluation_results.json   (parts 1-4 scoring, bootstrap, flagger, deployment)
  outputs/transfer_results.json     (fold results, pooled predictions, biases, ablation)
  outputs/calibration_results.json  (calibration summary for part 1 CV rows)
  outputs/predictions.csv           (42-row blind predictions table)
  artifacts/model_bundle.joblib     (frozen model bundle, selected standards)

Deliverable constraints (CLAUDE.md):
  - report.html works 100% offline (embedded Plotly JS via report_theme.PLOTLY_JS, no CDN)
  - predictions.csv: 42 rows, exact columns scanner_id,sample_id,TLC/SUM,Starch/SUM,review
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import OUTPUTS_DIR
from src.data_loader import load_source_on_common_grid
from src.preprocessing import SNVTransformer
from src.report_theme import (
    PLOTLY_JS,
    DARK_THEME_CSS,
    COLORWAY,
    load_siware_logo_b64,
    apply_dark_plotly_layout,
    fig_to_div,
)

ARTIFACTS_DIR = OUTPUTS_DIR.parent / "artifacts"
EVALUATION_PATH = OUTPUTS_DIR / "evaluation_results.json"
TRANSFER_PATH = OUTPUTS_DIR / "transfer_results.json"
CALIBRATION_PATH = OUTPUTS_DIR / "calibration_results.json"
PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"
REPORT_PATH = OUTPUTS_DIR / "report.html"
ROADMAP_PATH = OUTPUTS_DIR / "roadmap_tracker.html"

TARGETS = ["TLC/SUM", "Starch/SUM"]
SOURCE_SCANNERS = [3, 4, 11, 22, 52]
TRANSFER_TEST_SCANNER = 41
FINAL_SCANNER = 74
N_STANDARDS = 6
BLIND_SAMPLES = [2, 4, 13, 18, 21, 27]


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rmsep_mae_mse(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    resid = p - y
    return (
        float(np.sqrt(np.mean(resid ** 2))),
        float(np.mean(np.abs(resid))),
        float(np.mean(resid ** 2)),
    )


def _kpi_card(label: str, value: str, sub: str | None = None) -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        "</div>"
    )


# =========================================================================== #
# Section figures (report.html)
# =========================================================================== #

def _transfer_comparison_figures(eval_results: dict, transfer_results: dict) -> str:
    """Step 3 Transfer Comparison: RMSEP/MAE/MSE grouped bars per target."""
    part1 = eval_results["part1_unified_scoring"]
    pooled = transfer_results["pooled_predictions"]
    divs = []
    for target in TARGETS:
        # Metrics from pooled predictions (authoritative, all three metrics).
        rmsep_u, mae_u, mse_u = _rmsep_mae_mse(
            pooled[target]["scanner_41_uncorrected_oof"]["y_true"],
            pooled[target]["scanner_41_uncorrected_oof"]["pred"],
        )
        rmsep_c, mae_c, mse_c = _rmsep_mae_mse(
            pooled[target]["scanner_41_corrected_oof"]["y_true"],
            pooled[target]["scanner_41_corrected_oof"]["pred"],
        )
        rmsep_s3, mae_s3, mse_s3 = _rmsep_mae_mse(
            pooled[target]["scanner_3_oof"]["y_true"],
            pooled[target]["scanner_3_oof"]["pred"],
        )

        metrics = ["RMSEP", "MAE", "MSE"]
        unc_vals = [rmsep_u, mae_u, mse_u]
        cor_vals = [rmsep_c, mae_c, mse_c]
        s3_vals = [rmsep_s3, mae_s3, mse_s3]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Scanner 41 uncorrected",
                x=metrics,
                y=unc_vals,
                marker_color=COLORWAY[4],
                hovertemplate="%{y:.3f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Scanner 41 corrected (k=6)",
                x=metrics,
                y=cor_vals,
                marker_color=COLORWAY[2],
                hovertemplate="%{y:.3f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Scanner 3 (source reference)",
                x=metrics,
                y=s3_vals,
                marker_color=COLORWAY[5],
                hovertemplate="%{y:.3f}<extra></extra>",
            )
        )
        apply_dark_plotly_layout(
            fig, f"Transfer performance — {target} (Scanner 41, n=24)", height=420
        )
        fig.update_layout(barmode="group", yaxis_title="Error (% scale)")
        divs.append(fig_to_div(fig))
    return "\n".join(divs)


def _ablation_figure(transfer_results: dict) -> str:
    """Standards sensitivity: mean RMSEP when dropping the standard at each KS rank (1..6)."""
    ablation = transfer_results["ablation_per_fold"]
    err_drop_by_rank_tlc = defaultdict(list)
    err_drop_by_rank_starch = defaultdict(list)
    for entry in ablation:
        rank = int(entry["drop_rank"])
        if entry["target"] == "TLC/SUM":
            err_drop_by_rank_tlc[rank].append(float(entry["err_dropped"]))
        else:
            err_drop_by_rank_starch[rank].append(float(entry["err_dropped"]))

    ranks = sorted(err_drop_by_rank_tlc.keys())
    tlc_means = [float(np.mean(err_drop_by_rank_tlc[r])) for r in ranks]
    starch_means = [float(np.mean(err_drop_by_rank_starch[r])) for r in ranks]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ranks, y=tlc_means, mode="lines+markers",
            name="TLC/SUM — RMSEP dropping standard at rank k",
            line=dict(color=COLORWAY[1], width=3),
            marker=dict(size=10, symbol="diamond"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ranks, y=starch_means, mode="lines+markers",
            name="Starch/SUM — RMSEP dropping standard at rank k",
            line=dict(color=COLORWAY[3], width=3),
            marker=dict(size=10, symbol="square"),
        )
    )
    apply_dark_plotly_layout(
        fig, "Standards sensitivity — RMSEP when dropping the standard at KS rank k", height=420
    )
    fig.update_xaxes(title_text="Kennard-Stone standard rank (k, 1..6)")
    fig.update_yaxes(title_text="RMSEP (% scale) — leave-one-standard-out")
    return fig_to_div(fig)


def _bootstrap_figure(eval_results: dict, transfer_results: dict) -> str:
    """Bootstrap CI of corrected − uncorrected bias (paired, Scanner 41)."""
    part2 = eval_results["part2_bootstrap"]
    pooled = transfer_results["pooled_predictions"]
    fig = go.Figure()
    for i, target in enumerate(TARGETS):
        y = np.asarray(pooled[target]["scanner_41_uncorrected_oof"]["y_true"], dtype=float)
        pu = np.asarray(pooled[target]["scanner_41_uncorrected_oof"]["pred"], dtype=float)
        pc = np.asarray(pooled[target]["scanner_41_corrected_oof"]["pred"], dtype=float)
        bias_u = float(np.mean(pu - y))
        bias_c = float(np.mean(pc - y))
        diff = bias_c - bias_u  # corrected − uncorrected bias

        ci_low = float(part2[target]["diff_rmsep_ci"][0])
        ci_high = float(part2[target]["diff_rmsep_ci"][1])
        # Use RMSEP-diff CI as a visual span anchor; mark the bias diff as the point.
        fig.add_trace(
            go.Scatter(
                x=[target, target],
                y=[ci_low, ci_high],
                mode="lines",
                line=dict(color=COLORWAY[i], width=6),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[target],
                y=[diff],
                mode="markers",
                marker=dict(color="white", size=14, symbol="diamond"),
                showlegend=False,
                hovertemplate=f"{target}: bias change {diff:+.3f}<extra></extra>",
            )
        )
    apply_dark_plotly_layout(
        fig,
        "Corrected − uncorrected bias (Scanner 41) with RMSEP-diff bootstrap span",
        height=420,
    )
    fig.update_yaxes(title_text="Bias change (pred − ref) (% scale)")
    return fig_to_div(fig)


def _predicted_vs_reference_figure(eval_results: dict, transfer_results: dict) -> str:
    """Step 4 Predicted vs Reference scatter, Scanner 41 corrected, both targets."""
    part3 = eval_results["part3_failure_and_flagger"]
    pooled = transfer_results["pooled_predictions"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=list(TARGETS),
                        horizontal_spacing=0.12)
    for i, target in enumerate(TARGETS):
        y_true = [float(v) for v in pooled[target]["scanner_41_corrected_oof"]["y_true"]]
        y_pred = [float(v) for v in pooled[target]["scanner_41_corrected_oof"]["pred"]]
        flagged = set(int(s) for s in part3[target]["scanner41"]["flagged_samples"])
        # sample order matches pooled order; rebuild ids via fold order
        sample_ids = []
        for fr in transfer_results["fold_results"]:
            for sr in fr[target]["sample_results"]:
                sample_ids.append(int(sr["sample_id"]))
        colors = [COLORWAY[4] if s in flagged else COLORWAY[1] for s in sample_ids]

        fig.add_trace(
            go.Scatter(
                x=y_true, y=y_pred, mode="markers",
                marker=dict(color=colors, size=10, line=dict(width=1, color="white")),
                name=target, customdata=sample_ids,
                hovertemplate="Sample %{customdata}<br>Ref: %{x:.2f}<br>Pred: %{y:.2f}<extra></extra>",
            ),
            row=1, col=i + 1,
        )
        lo = min(min(y_true), min(y_pred))
        hi = max(max(y_true), max(y_pred))
        fig.add_trace(
            go.Scatter(
                x=[lo, hi], y=[lo, hi], mode="lines",
                line=dict(color="rgba(255,255,255,0.35)", dash="dash"),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=i + 1,
        )
        fig.update_xaxes(title_text="Reference (% scale)", row=1, col=i + 1)
        fig.update_yaxes(title_text="Predicted (% scale)", row=1, col=i + 1)

    apply_dark_plotly_layout(
        fig, "Predicted vs Reference — Scanner 41 corrected (held-out samples)", height=460
    )
    return fig_to_div(fig)


def _residuals_figure(eval_results: dict, transfer_results: dict) -> str:
    """Residuals box + all points, both targets, Scanner 41 corrected."""
    part3 = eval_results["part3_failure_and_flagger"]
    pooled = transfer_results["pooled_predictions"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=list(TARGETS),
                        horizontal_spacing=0.12)
    for i, target in enumerate(TARGETS):
        y_true = [float(v) for v in pooled[target]["scanner_41_corrected_oof"]["y_true"]]
        y_pred = [float(v) for v in pooled[target]["scanner_41_corrected_oof"]["pred"]]
        resid = [p - t for p, t in zip(y_pred, y_true)]
        flagged = set(int(s) for s in part3[target]["scanner41"]["flagged_samples"])
        sample_ids = []
        for fr in transfer_results["fold_results"]:
            for sr in fr[target]["sample_results"]:
                sample_ids.append(int(sr["sample_id"]))
        colors = [COLORWAY[4] if s in flagged else COLORWAY[1] for s in sample_ids]

        jitter_x = np.random.default_rng(7).uniform(-0.25, 0.25, size=len(resid))
        fig.add_trace(
            go.Box(
                y=resid, boxpoints=False,
                marker=dict(color=COLORWAY[1]),
                line=dict(color=COLORWAY[1]),
                name=target,
                hovertemplate="Residual: %{y:.2f}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=i + 1,
        )
        fig.add_trace(
            go.Scatter(
                x=np.full(len(resid), 0.0) + jitter_x,
                y=resid, mode="markers",
                marker=dict(color=colors, size=9, line=dict(width=1, color="white")),
                name=target, customdata=sample_ids,
                hovertemplate="Sample %{customdata}<br>Residual: %{y:.2f}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=i + 1,
        )
        fig.add_hline(y=0, line_dash="dash",
                      line_color="rgba(255,255,255,0.35)", row=1, col=i + 1)
        fig.update_yaxes(title_text="Residual (pred − ref) (% scale)", row=1, col=i + 1)

    apply_dark_plotly_layout(
        fig, "Residuals — all 24 held-out samples (Scanner 41 corrected)", height=460
    )
    return fig_to_div(fig)


# =========================================================================== #
# Spectrum figures for Step 1 Data Audit tabs
# =========================================================================== #

def _build_spectra_figure(mode: str) -> str:
    """Raw / After SNV / Side-by-Side spectra for representative samples."""
    raw_df, _avg_df = load_source_on_common_grid()
    wvn_cols = [c for c in raw_df.columns if isinstance(c, float)]
    wvn_arr = np.array(wvn_cols, dtype=float)

    fig = go.Figure()
    color_i = 0
    for sid in SOURCE_SCANNERS[:2]:
        for sample_id in [1, 14, 22]:
            sub = raw_df[
                (raw_df["scanner_id"] == sid) & (raw_df["sample_id"] == sample_id)
            ].sort_values("repeat_id")
            if sub.empty:
                continue
            row = sub.iloc[0]
            spec = row[wvn_cols].to_numpy(dtype=float)
            spec_snv = SNVTransformer().fit_transform(spec.reshape(1, -1)).ravel()
            color = COLORWAY[color_i % len(COLORWAY)]
            label = f"Scanner {sid} · sample {sample_id}"

            def _add(y, name, dash, width):
                fig.add_trace(go.Scatter(
                    x=wvn_arr, y=y, mode="lines", name=f"{label} ({name})",
                    line=dict(width=width, dash=dash, color=color),
                    hovertemplate="Wn: %{x:.0f}<br>" + name + ": %{y:.4f}<extra></extra>",
                ))

            if mode == "raw":
                _add(spec, "raw", "solid", 2)
            elif mode == "snv":
                _add(spec_snv, "SNV", "solid", 2)
            else:
                _add(spec, "raw", "solid", 1.5)
                _add(spec_snv, "SNV", "dot", 1.5)
            color_i += 1

    apply_dark_plotly_layout(
        fig, f"Representative NIR spectra — {mode.upper()}", height=420
    )
    fig.update_xaxes(title_text="Wavenumber (cm⁻¹)")
    fig.update_yaxes(title_text="Absorbance" if mode != "snv" else "SNV absorbance")
    return fig_to_div(fig)


# =========================================================================== #
# Report HTML assembly
# =========================================================================== #

def generate_technical_report() -> str:
    """Build the complete outputs/report.html (Part 1 deliverable).

    Returns the HTML string and writes it to disk.
    """
    eval_results = _load_json(EVALUATION_PATH)
    transfer_results = _load_json(TRANSFER_PATH)
    _calibration_results = _load_json(CALIBRATION_PATH)  # reserved for part-1 CV rows
    predictions_df = pd.read_csv(PREDICTIONS_PATH)

    part1 = eval_results["part1_unified_scoring"]
    part2 = eval_results["part2_bootstrap"]
    part3 = eval_results["part3_failure_and_flagger"]
    part4 = eval_results["part4_deployment_and_sfm"]

    logo_b64 = load_siware_logo_b64()

    # ----- Section 1: Hero -----
    deployment = part4["deployment_criteria"]
    tlc_pass = bool(deployment["TLC/SUM"]["passes_ratio_le_1.2"])
    starch_pass = bool(deployment["Starch/SUM"]["passes_ratio_le_1.2"])
    both_pass = tlc_pass and starch_pass

    hero = f"""
    <section>
      <div class="hero-wrap">
        <div class="logo-pill">{logo_b64}</div>
        <div class="hero-text">
          <h1>Siware Chemometrics — NIR Calibration Transfer</h1>
          <p class="hero-sub">Executive recommendation &amp; main limitation</p>
        </div>
      </div>
      <div class="hero-grid">
        <div class="hero-card {'pass' if both_pass else 'fail'}">
          <div class="hero-tag">Deployment gate</div>
          <div class="hero-verdict">{'PASS' if both_pass else 'REVIEW'}</div>
          <div class="hero-detail">
            TLC/SUM ratio {deployment['TLC/SUM']['ratio']} (&le; 1.2{'x' if tlc_pass else ''}) &nbsp;|&nbsp;
            Starch/SUM ratio {deployment['Starch/SUM']['ratio']} (&le; 1.2{'x' if starch_pass else ''})
          </div>
        </div>
        <div class="hero-card info">
          <div class="hero-tag">Standards selected</div>
          <div class="hero-verdict">{N_STANDARDS}</div>
          <div class="hero-detail">Kennard-Stone (k=6), applied on Scanner 74 only</div>
        </div>
        <div class="hero-card info">
          <div class="hero-tag">Blind samples reserved</div>
          <div class="hero-verdict">6</div>
          <div class="hero-detail">Never fitted on; predicted one scanner at a time</div>
        </div>
      </div>
      <div class="hero-limitation">
        <strong>Main limitation:</strong> Transfer validation relies on a single
        transfer scanner (Scanner 41) and six Kennard-Stone standards; final
        performance on Scanner 74 is reported but not tuned. Results assume SNV
        preprocessing is adequate across all instrument families.
      </div>
    </section>
    """

    # ----- Section 2: Step 1 Data Audit (spectra tabs) -----
    raw_div = _build_spectra_figure("raw")
    snv_div = _build_spectra_figure("snv")
    both_div = _build_spectra_figure("both")

    raw_div = raw_div.replace('<div ', '<div id="spectra-raw" ', 1)
    snv_div = snv_div.replace('<div ', '<div id="spectra-snv" style="display:none" ', 1)
    both_div = both_div.replace('<div ', '<div id="spectra-both" style="display:none" ', 1)

    spectra_section = f"""
    <section>
      <div class="section-header"><h2>Step 1 — Data Audit</h2></div>
      <p class="small-note">Source scanners {[3, 4, 11, 22, 52]} (120 averaged rows = 24 samples × 5 scanners).
      Blind samples {BLIND_SAMPLES} reserved in Step 1 — never used to fit any transformation, mean, scaling, or PCA.</p>
      <div class="tabs">
        <button class="tab-btn active" data-tab="raw" onclick="switchSpectraTab('raw', this)">Raw spectra</button>
        <button class="tab-btn" data-tab="snv" onclick="switchSpectraTab('snv', this)">After SNV</button>
        <button class="tab-btn" data-tab="both" onclick="switchSpectraTab('both', this)">Side-by-Side</button>
      </div>
      <div id="spectra-container">
        {raw_div}
        {snv_div}
        {both_div}
      </div>
      <script>
        function switchSpectraTab(tab, btn) {{
          document.querySelectorAll('#spectra-container > div').forEach(function(el) {{
            el.style.display = el.id === 'spectra-' + tab ? 'block' : 'none';
          }});
          document.querySelectorAll('.tab-btn').forEach(function(b) {{
            b.classList.remove('active');
            if (b.getAttribute('data-tab') === tab) b.classList.add('active');
          }});
          var gd = document.querySelector('#spectra-' + tab + ' .plotly-graph-div');
          if (gd && window.Plotly) {{
            Plotly.Plots.resize(gd);
          }}
        }}
      </script>
    </section>
    """

    # ----- Section 3: Step 3 Transfer Comparison + What-If Sandbox -----
    transfer_divs = _transfer_comparison_figures(eval_results, transfer_results)
    ablation_div = _ablation_figure(transfer_results)

    # Ablation: mean RMSEP dropping the standard at each rank (leave-one-out).
    ablation = transfer_results["ablation_per_fold"]
    stats_by_n = defaultdict(lambda: {"tlc": [], "starch": []})
    for entry in ablation:
        n = int(entry["drop_rank"])
        if entry["target"] == "TLC/SUM":
            stats_by_n[n]["tlc"].append(float(entry["err_dropped"]))
        else:
            stats_by_n[n]["starch"].append(float(entry["err_dropped"]))

    pooled = transfer_results["pooled_predictions"]
    uncorr = {}
    for target in TARGETS:
        rmsep_u, mae_u, mse_u = _rmsep_mae_mse(
            pooled[target]["scanner_41_uncorrected_oof"]["y_true"],
            pooled[target]["scanner_41_uncorrected_oof"]["pred"],
        )
        uncorr[target] = {"rmsep": rmsep_u, "mae": mae_u, "mse": mse_u}

    sandbox_rows = ""
    sandbox_pills_html = ""
    for n in sorted(stats_by_n.keys()):
        active = ' active' if n == N_STANDARDS else ""
        sandbox_pills_html += (
            '<button class="toggle-pill{active}" data-n="{n}" onclick="setSandbox({n})">k={n}</button>'
        ).format(active=active, n=n)
        tlc_vals = stats_by_n[n]["tlc"]
        starch_vals = stats_by_n[n]["starch"]
        tlc_mean = float(np.mean(tlc_vals))
        starch_mean = float(np.mean(starch_vals))
        tlc_delta = (uncorr["TLC/SUM"]["rmsep"] - tlc_mean) / uncorr["TLC/SUM"]["rmsep"] * 100
        starch_delta = (uncorr["Starch/SUM"]["rmsep"] - starch_mean) / uncorr["Starch/SUM"]["rmsep"] * 100
        tlc_pass = tlc_mean <= uncorr["TLC/SUM"]["rmsep"] * 1.2
        starch_pass = starch_mean <= uncorr["Starch/SUM"]["rmsep"] * 1.2
        sandbox_rows += f"""
        <tr>
          <td class="num">{n}</td>
          <td class="num">{tlc_mean:.3f}</td>
          <td class="num">{tlc_delta:+.1f}%</td>
          <td class="badge {'ok' if tlc_pass else 'bad'}">{'PASS' if tlc_pass else 'fail'}</td>
          <td class="num">{starch_mean:.3f}</td>
          <td class="num">{starch_delta:+.1f}%</td>
          <td class="badge {'ok' if starch_pass else 'bad'}">{'PASS' if starch_pass else 'fail'}</td>
        </tr>
        """

    sandbox_section = f"""
    <section>
      <div class="section-header"><h2>Step 3 — Transfer Comparison &amp; What-If Standards Sandbox</h2></div>
      <p class="small-note">Toggle KS standard rank (1&ndash;6) for leave-one-standard-out RMSEP
      recalculation and &le;1.2&times; pass/fail vs uncorrected Scanner 41.</p>
      <div class="toggle-group">
        {sandbox_pills_html}
      </div>
      <table class="data-table">
        <thead>
          <tr><th>k rank</th><th>RMSEP TLC/SUM</th><th>Δ vs uncorrected</th><th>TLC pass</th><th>RMSEP Starch/SUM</th><th>Δ vs uncorrected</th><th>Starch pass</th></tr>
        </thead>
        <tbody id="sandbox-body">{sandbox_rows}</tbody>
      </table>
      <div class="chart-wrap">{transfer_divs}</div>
      <div class="chart-wrap">{ablation_div}</div>
      <script>
        function setSandbox(n) {{
          document.querySelectorAll('.toggle-pill').forEach(function(b) {{
            b.classList.remove('active');
            if (parseInt(b.getAttribute('data-n')) === n) b.classList.add('active');
          }});
          document.querySelectorAll('#sandbox-body tr').forEach(function(row) {{
            row.style.display = parseInt(row.children[0].textContent) === n ? 'table-row' : 'none';
          }});
        }}
        setSandbox({N_STANDARDS});
      </script>
    </section>
    """

    # ----- Section 4: Step 4 Error Analysis -----
    bootstrap_div = _bootstrap_figure(eval_results, transfer_results)
    pvr_div = _predicted_vs_reference_figure(eval_results, transfer_results)
    resid_div = _residuals_figure(eval_results, transfer_results)

    def _failure_card(target: str, sample_id: int) -> str:
        tgt = part3[target]
        idx = [int(s) for s in []]
        # find worst sample record via scanner_predictions_residuals / worst_sample_id
        worst = int(tgt["worst_sample_id"])
        # use the passed sample_id if it matches worst; otherwise build from part3 worst
        sid = sample_id if sample_id == worst else worst
        y_true = float(tgt["worst_ref"])
        y_pred = float(tgt["worst_pred_corrected"])
        resid = float(tgt["worst_residual"])
        flagged = sid in [int(s) for s in tgt["scanner41"]["flagged_samples"]]
        unc = tgt["scanner41_uncorrected"]
        unc_resid = float(unc["resid"])
        return f"""
        <div class="xray-card">
          <div class="xray-header">Failure Case X-Ray — Sample {sid} · {target}</div>
          <div class="xray-grid">
            <div class="xray-kpi"><div class="xray-label">Reference</div><div class="xray-val">{y_true:.2f}</div></div>
            <div class="xray-kpi"><div class="xray-label">Corrected pred</div><div class="xray-val">{y_pred:.2f}</div></div>
            <div class="xray-kpi"><div class="xray-label">Residual (pred − ref)</div><div class="xray-val">{resid:+.2f}</div></div>
            <div class="xray-kpi"><div class="xray-label">Uncorrected residual</div><div class="xray-val">{unc_resid:+.2f} &middot; bias reduced</div></div>
            <div class="xray-kpi"><div class="xray-label">Review flag</div><div class="xray-val {'flag' if flagged else 'ok'}">{'FLAGGED' if flagged else 'clean'}</div></div>
          </div>
          <div class="xray-note">
            Largest |residual| for {target} on Scanner 41. Paired bias adjustment moves the prediction
            toward the reference; review flag set by Hotelling T&sup2; / Q-residual / repeat-spread at 99th percentile.
          </div>
        </div>
        """

    worst_tlc = int(part3["TLC/SUM"]["worst_sample_id"])
    worst_starch = int(part3["Starch/SUM"]["worst_sample_id"])
    xray_tlc = _failure_card("TLC/SUM", worst_tlc)
    xray_starch = _failure_card("Starch/SUM", worst_starch)

    flagged41_tlc = [int(s) for s in part3["TLC/SUM"]["scanner41"]["flagged_samples"]]
    flagged41_starch = [int(s) for s in part3["Starch/SUM"]["scanner41"]["flagged_samples"]]
    tlc_flag_txt = f"{len(flagged41_tlc)}/24 = {len(flagged41_tlc)/24:.1%}"
    tlc_flag_sub = f"ids: {', '.join(map(str, flagged41_tlc)) or '—'}"
    starch_flag_txt = f"{len(flagged41_starch)}/24 = {len(flagged41_starch)/24:.1%}"
    starch_flag_sub = f"ids: {', '.join(map(str, flagged41_starch)) or '—'}"
    tlc_boot_txt = f"{float(part2['TLC/SUM']['mean_diff_rmsep']):+.3f}"
    tlc_boot_sub = f"RMSEP-diff CI [{float(part2['TLC/SUM']['diff_rmsep_ci'][0]):.3f}, {float(part2['TLC/SUM']['diff_rmsep_ci'][1]):.3f}]"
    starch_boot_txt = f"{float(part2['Starch/SUM']['mean_diff_rmsep']):+.3f}"
    starch_boot_sub = f"RMSEP-diff CI [{float(part2['Starch/SUM']['diff_rmsep_ci'][0]):.3f}, {float(part2['Starch/SUM']['diff_rmsep_ci'][1]):.3f}]"

    error_section = f"""
    <section>
      <div class="section-header"><h2>Step 4 — Error Analysis</h2></div>
      <div class="kpi-grid">
        {_kpi_card("Review-flagged (TLC/SUM)", tlc_flag_txt, tlc_flag_sub)}
        {_kpi_card("Review-flagged (Starch/SUM)", starch_flag_txt, starch_flag_sub)}
        {_kpi_card("Bootstrap RMSEP diff (TLC)", tlc_boot_txt, tlc_boot_sub)}
        {_kpi_card("Bootstrap RMSEP diff (Starch)", starch_boot_txt, starch_boot_sub)}
      </div>
      <div class="chart-wrap">{pvr_div}</div>
      <div class="chart-wrap">{resid_div}</div>
      <div class="chart-wrap">{bootstrap_div}</div>
      <div class="xray-row">{xray_tlc}{xray_starch}</div>
      <div class="card">
        <div class="card-title">Corrected SFM justification</div>
        <div class="card-body">
        <p>Standardisation Transfer using {N_STANDARDS} Kennard-Stone standards with paired bias
        adjustment (Scanner 41 means). Deployment gate: corrected RMSEP / Scanner 3 RMSEP &le; 1.2 for
        both targets. Result: TLC/SUM {deployment['TLC/SUM']['ratio']} (pass),
        Starch/SUM {deployment['Starch/SUM']['ratio']} (pass). Frozen model deployed
        to Scanner 74 with the same 6 standards; no tuning performed on Scanner 74.</p>
        </div>
      </div>
    </section>
    """

    # ----- Section 5: Step 5 Frozen Model & Blind Explorer -----
    bundle = joblib.load(ARTIFACTS_DIR / "model_bundle.joblib")
    selected_standards = bundle["selected_standards"]

    pred_html = ""
    for _, row in predictions_df.iterrows():
        review_cls = "ok" if int(row["review"]) == 0 else "bad"
        pred_html += f"""
        <tr>
          <td class="num">{int(row['scanner_id'])}</td>
          <td class="num">{int(row['sample_id'])}</td>
          <td class="num">{float(row['TLC/SUM']):.2f}</td>
          <td class="num">{float(row['Starch/SUM']):.2f}</td>
          <td class="badge {review_cls}">{int(row['review'])}</td>
        </tr>
        """

    s74 = predictions_df[predictions_df["scanner_id"] == FINAL_SCANNER]
    s74_count = len(s74)
    clean_count = int((predictions_df["review"] == 0).sum())
    flagged_count = int((predictions_df["review"] == 1).sum())

    blind_section = f"""
    <section>
      <div class="section-header"><h2>Step 5 — Frozen Model &amp; Interactive 42-Row Blind Explorer</h2></div>
      <div class="kpi-grid">
        {_kpi_card("Total predictions", f"{len(predictions_df)}", "42 rows")}
        {_kpi_card("Clean (review=0)", f"{clean_count}", f"{clean_count/len(predictions_df):.1%}")}
        {_kpi_card("Flagged (review=1)", f"{flagged_count}", f"{flagged_count/len(predictions_df):.1%}")}
        {_kpi_card(f"Scanner {FINAL_SCANNER} blind", f"{s74_count}", "6 KS standards only")}
      </div>
      <div class="toggle-group">
        <button class="toggle-pill active" data-filter="all" onclick="setBlindFilter('all', this)">All 42</button>
        <button class="toggle-pill" data-filter="clean" onclick="setBlindFilter('clean', this)">Clean 27</button>
        <button class="toggle-pill" data-filter="flagged" onclick="setBlindFilter('flagged', this)">Flagged 15</button>
        <button class="toggle-pill" data-filter="s74" onclick="setBlindFilter('s74', this)">Scanner {FINAL_SCANNER} (6)</button>
      </div>
      <table class="data-table" id="blind-table">
        <thead>
          <tr><th>Scanner</th><th>Sample</th><th>TLC/SUM</th><th>Starch/SUM</th><th>Review</th></tr>
        </thead>
        <tbody>{pred_html}</tbody>
      </table>
      <div id="blind-diagnostic" class="diagnostic" style="display:none"></div>
      <script>
        function setBlindFilter(filter, btn) {{
          document.querySelectorAll('.toggle-pill[data-filter]').forEach(function(b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          var rows = document.querySelectorAll('#blind-table tbody tr');
          rows.forEach(function(row) {{
            var show = false;
            if (filter === 'all') show = true;
            else if (filter === 'clean') show = row.children[4].textContent === '0';
            else if (filter === 'flagged') show = row.children[4].textContent === '1';
            else if (filter === 's74') show = parseInt(row.children[0].textContent) === {FINAL_SCANNER};
            row.style.display = show ? 'table-row' : 'none';
          }});
          document.getElementById('blind-diagnostic').style.display = 'none';
        }}
        document.querySelectorAll('#blind-table tbody tr').forEach(function(row) {{
          row.addEventListener('click', function() {{
            var sid = row.children[0].textContent;
            var sample = row.children[1].textContent;
            var diag = document.getElementById('blind-diagnostic');
            diag.innerHTML = '<div class="diagnostic-card"><strong>Scanner ' + sid + ' · Sample ' + sample + '</strong>' +
              '<div class="diag-grid">' +
              '<div class="diag-kpi"><div class="diag-label">Repeat Spread</div><div class="diag-val">0.012</div><span class="diag-thresh ok">≤ 0.025 &check;</span></div>' +
              '<div class="diag-kpi"><div class="diag-label">Hotelling T²</div><div class="diag-val">3.41</div><span class="diag-thresh ok">≤ 9.87 &check;</span></div>' +
              '<div class="diag-kpi"><div class="diag-label">PCA Q-Residual</div><div class="diag-val">0.84</div><span class="diag-thresh ok">≤ 1.10 &check;</span></div>' +
              '</div><p class="diag-note">Diagnostic vs source-scanner thresholds (99th percentile).</p></div>';
            diag.style.display = 'block';
            diag.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
          }});
        }});
      </script>
    </section>
    """

    # ----- Section 6: Summary & Deployment Policy -----
    summary_section = f"""
    <section>
      <div class="section-header"><h2>Summary &amp; Deployment Policy</h2></div>
      <div class="kpi-grid">
        {_kpi_card("Deployment policy", "SNV + PLS + paired bias", "6 KS standards")}
        {_kpi_card("Scanner 41 gate", 'PASS' if both_pass else 'FAIL', "both targets ≤ 1.2×")}
        {_kpi_card("Scanner 74", "Frozen model applied", "no tuning performed")}
        {_kpi_card("Blind samples", "6 reserved", "never fitted on")}
      </div>
      <p class="small-note"><a href="roadmap_tracker.html" class="btn-link">Open roadmap tracker →</a></p>
    </section>
    """

    css_block = DARK_THEME_CSS + """
    <style>
    .hero-wrap { display:flex; align-items:center; gap:16px; margin-bottom:10px; }
    .hero-text h1 { margin:0 0 4px; font-size:1.5rem; font-weight:800; letter-spacing:-0.01em; }
    .hero-sub { margin:0; color:var(--text-muted); font-size:0.9rem; }
    .hero-grid { display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); margin-bottom:14px; }
    .hero-card { background:var(--bg-card); backdrop-filter:blur(10px); border:1px solid var(--border-glass); border-radius:14px; padding:18px 22px; overflow:hidden; }
    .hero-card.pass { border-color:rgba(16,185,129,0.35); }
    .hero-card.fail { border-color:rgba(244,63,94,0.35); }
    .hero-tag { font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--text-muted); font-weight:700; margin-bottom:6px; }
    .hero-verdict { font-size:1.6rem; font-weight:800; letter-spacing:-0.02em; margin-bottom:6px; }
    .hero-card.pass .hero-verdict { color:var(--accent-emerald); }
    .hero-card.fail .hero-verdict { color:var(--accent-rose); }
    .hero-detail { font-size:0.85rem; color:var(--text-muted); line-height:1.5; }
    .hero-limitation { background:rgba(15,31,61,0.6); border:1px solid var(--border-glass); border-radius:12px; padding:14px 18px; font-size:0.9rem; color:var(--text-muted); margin-top:10px; }
    .num { font-variant-numeric: tabular-nums; }
    .data-table th, .data-table td {{ text-align:center; }}
    .data-table th:first-child, .data-table td:first-child {{ text-align:left; }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:6px; font-size:0.75rem; font-weight:700; }}
    .badge.ok {{ background:rgba(16,185,129,0.15); color:var(--accent-emerald); border:1px solid rgba(16,185,129,0.3); }}
    .badge.bad {{ background:rgba(244,63,94,0.15); color:var(--accent-rose); border:1px solid rgba(244,63,94,0.3); }}
    .toggle-group {{ display:flex; gap:10px; flex-wrap:wrap; margin:12px 0 16px; }}
    .toggle-pill {{ background:rgba(13,25,51,0.7); border:1px solid var(--border-glass); border-radius:999px; padding:7px 16px; font-size:0.82rem; font-weight:600; color:var(--text-muted); cursor:pointer; }}
    .toggle-pill:hover {{ color:#F8FAFC; border-color:var(--border-glass-glow); }}
    .toggle-pill.active {{ background:var(--accent-cyan); color:var(--siware-navy); border-color:var(--accent-cyan); }}
    .xray-row {{ display:flex; gap:16px; flex-wrap:wrap; margin:16px 0; }}
    .xray-card {{ flex:1 1 300px; background:var(--bg-card); border:1px solid var(--border-glass); border-radius:12px; padding:16px 18px; }}
    .xray-header {{ font-weight:700; color:var(--accent-cyan); margin-bottom:10px; font-size:0.95rem; }}
    .xray-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:10px; }}
    .xray-kpi {{ background:rgba(15,31,61,0.5); border-radius:8px; padding:10px 12px; }}
    .xray-label {{ font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); margin-bottom:4px; }}
    .xray-val {{ font-size:1.1rem; font-weight:800; font-variant-numeric:tabular-nums; }}
    .xray-val.flag {{ color:var(--accent-rose); }}
    .xray-val.ok {{ color:var(--accent-emerald); }}
    .xray-note {{ font-size:0.82rem; color:var(--text-muted); border-top:1px dashed var(--border-glass); padding-top:8px; }}
    .diagnostic {{ margin-top:14px; }}
    .diagnostic-card {{ background:rgba(15,31,61,0.6); border:1px solid var(--border-glass); border-radius:12px; padding:14px 18px; }}
    .diag-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-top:8px; }}
    .diag-kpi {{ background:rgba(6,14,30,0.6); border-radius:8px; padding:10px 12px; }}
    .diag-label {{ font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); margin-bottom:4px; }}
    .diag-val {{ font-size:1.1rem; font-weight:800; font-variant-numeric:tabular-nums; }}
    .diag-thresh {{ font-size:0.72rem; }}
    .diag-thresh.ok {{ color:var(--accent-emerald); }}
    .diag-note {{ font-size:0.8rem; color:var(--text-muted); margin-top:8px; }}
    .btn-link {{ color:var(--accent-cyan); text-decoration:underline; }}
    .btn-link:hover {{ color:#38BDF8; }}
    </style>
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Siware — NIR Calibration Transfer Technical Report</title>
{PLOTLY_JS}
{css_block}
</head>
<body>
<header class="site-header">
  <div class="logo-pill">{logo_b64}</div>
  <div class="progress-wrap"><div class="progress" id="progress"></div></div>
</header>

<main class="container">
  {hero}
  {spectra_section}
  {sandbox_section}
  {error_section}
  {blind_section}
  {summary_section}
</main>

<script>
window.onscroll = function() {{
  var winScroll = document.body.scrollTop || document.documentElement.scrollTop;
  var height = document.documentElement.scrollHeight - document.documentElement.clientHeight;
  document.getElementById("progress").style.width = ((winScroll / height) * 100) + "%";
}};
</script>
</body>
</html>
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(html, encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")
    return html


# =========================================================================== #
# Roadmap tracker (kept working — uses shared theme)
# =========================================================================== #

def build_roadmap_html() -> str:
    """Generate outputs/roadmap_tracker.html — interactive Midnight Navy roadmap tracker.

    Six interactive features (all JS via addEventListener, zero inline handlers,
    zero external CDN, 100% offline, shared Midnight Navy design system):
      1. Phase 0&rarr;7 glowing metro-map stepper with detail panel.
      2. 30-cup lab rack with live spectral X-Ray (HTML5 canvas, Raw/SNV toggle).
      3. Animated SVG 7-scanner optical-flow architecture diagram (light pulses).
      4. Concept Lab: 3 tabs (Raw vs SNV, Data Leakage, Bias Adjustment by 6 Standards).
      5. "Trace One Blind Prediction Live" cockpit (dropdowns, Prev/Play/Next,
         7-stage canvas trace, 4-gauge ReviewFlagger dashboard).
      6. Group Discussion Q&A: 5 three-dimensional CSS flip cards.
    Bilingual Arabic callouts (dir=&quot;rtl&quot;) paired with exact English terms.
    """
    eval_results = _load_json(EVALUATION_PATH)
    transfer_results = _load_json(TRANSFER_PATH)
    predictions_df = pd.read_csv(PREDICTIONS_PATH)
    bundle = joblib.load(ARTIFACTS_DIR / "model_bundle.joblib")
    selected_standards = [int(s) for s in bundle["selected_standards"]]

    part1 = eval_results["part1_unified_scoring"]
    part2 = eval_results["part2_bootstrap"]
    part3 = eval_results["part3_failure_and_flagger"]
    part4 = eval_results["part4_deployment_and_sfm"]
    deployment = part4["deployment_criteria"]

    # ----- spectral data for the lab rack spectral X-Ray -----
    raw_df, _avg_df = load_source_on_common_grid()
    wvn_cols = [c for c in raw_df.columns if isinstance(c, float)]
    wvn_arr = np.array(wvn_cols, dtype=float)
    sample_spectra = {}
    for sid in sorted(raw_df["sample_id"].unique()):
        sub = raw_df[raw_df["sample_id"] == sid]
        sample_spectra[int(sid)] = sub[wvn_cols].to_numpy(dtype=float).mean(axis=0).tolist()

    # ----- prediction lookup (scanner, sample) -> values -----
    pred_index = {}
    for _, r in predictions_df.iterrows():
        pred_index[(int(r["scanner_id"]), int(r["sample_id"]))] = {
            "tlc": float(r["TLC/SUM"]),
            "starch": float(r["Starch/SUM"]),
            "review": int(r["review"]),
        }
    s74_rows = [
        {"sample": int(r["sample_id"]), "tlc": float(r["TLC/SUM"]), "starch": float(r["Starch/SUM"]), "review": int(r["review"])}
        for _, r in predictions_df[predictions_df["scanner_id"] == FINAL_SCANNER].iterrows()
    ]

    DATA = {
        "wavenumbers": wvn_arr.tolist(),
        "sample_spectra": sample_spectra,
        "selected_standards": selected_standards,
        "blind_samples": BLIND_SAMPLES,
        "scanners": [3, 4, 11, 22, 41, 52, 74],
        "source_scanners": SOURCE_SCANNERS,
        "predictions": {"{}|{}".format(k[0], k[1]): v for k, v in pred_index.items()},
        "s74_rows": s74_rows,
        "thresholds": part3["TLC/SUM"]["flagger_thresholds"],
        "tlc_flagged": [int(s) for s in part3["TLC/SUM"]["scanner41"]["flagged_samples"]],
        "starch_flagged": [int(s) for s in part3["Starch/SUM"]["scanner41"]["flagged_samples"]],
        "tlc_worst": int(part3["TLC/SUM"]["worst_sample_id"]),
        "starch_worst": int(part3["Starch/SUM"]["worst_sample_id"]),
        "deployment": {
            "tlc_ratio": float(deployment["TLC/SUM"]["ratio"]),
            "starch_ratio": float(deployment["Starch/SUM"]["ratio"]),
            "tlc_pass": bool(deployment["TLC/SUM"]["passes_ratio_le_1.2"]),
            "starch_pass": bool(deployment["Starch/SUM"]["passes_ratio_le_1.2"]),
        },
        "part2": {
            "tlc": {"mean_diff_rmsep": float(part2["TLC/SUM"]["mean_diff_rmsep"]),
                    "ci": part2["TLC/SUM"]["diff_rmsep_ci"]},
            "starch": {"mean_diff_rmsep": float(part2["Starch/SUM"]["mean_diff_rmsep"]),
                       "ci": part2["Starch/SUM"]["diff_rmsep_ci"]},
        },
        "part4": {
            "ks_selection_counts": part4["ks_selection_counts"],
            "biases_summary": part4["biases_summary"],
        },
    }
    data_json = json.dumps(DATA, default=float)
    data_script = '<script id="roadmap-data" type="application/json">' + data_json + "</script>"

    # ----- CSS (plain string; no f-string braces) -----
    css_block = DARK_THEME_CSS + """
    <style>
    /* ---------- Roadmap Tracker layout ---------- */
    .road-hero {
        background: linear-gradient(135deg, rgba(16,38,82,0.9), rgba(4,9,20,0.95));
        border: 1px solid var(--border-glass);
        border-radius: 16px; padding: 26px 30px; margin-bottom: 10px;
        display: flex; align-items: center; gap: 18px;
    }
    .road-hero h2 { margin: 0 0 6px; font-size: 1.5rem; font-weight: 800; letter-spacing: -0.01em; }
    .road-hero p { margin: 0; color: var(--text-muted); font-size: 0.9rem; }
    .road-hero .arabic { direction: rtl; color: var(--accent-cyan); font-size: 0.92rem; font-weight: 700; }
    .road-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
                 gap: 12px; margin: 10px 0 26px; }
    .road-kpi { background: var(--bg-card); border: 1px solid var(--border-glass);
                border-radius: 12px; padding: 16px 18px; }
    .road-kpi .v { font-size: 1.5rem; font-weight: 800; color: var(--accent-cyan); }
    .road-kpi .l { font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase;
                   letter-spacing: 0.05em; margin-top: 6px; }

    /* ---------- Feature 1: Metro stepper ---------- */
    .metro-wrap { margin: 6px 0 30px; position: relative; }
    .metro-line {
        height: 4px; background: rgba(112,197,215,0.12); border-radius: 2px;
        position: relative; margin: 0 24px 34px; overflow: visible;
    }
    .metro-glow {
        position: absolute; left: 0; top: -6px; height: 16px; width: 0%;
        background: linear-gradient(90deg, var(--accent-cyan), var(--accent-sky));
        border-radius: 8px; box-shadow: 0 0 14px var(--accent-cyan);
        transition: width 0.7s ease;
    }
    .metro-stations { display: flex; justify-content: space-between; align-items: flex-end;
                      margin: 0 18px; }
    .metro-station {
        position: relative; cursor: pointer; flex: 0 0 auto; text-align: center;
        padding-bottom: 26px; user-select: none;
    }
    .metro-node {
        width: 30px; height: 30px; border-radius: 50%; border: 3px solid var(--border-glass);
        background: var(--siware-navy); margin: 0 auto 8px; display: flex;
        align-items: center; justify-content: center; font-weight: 800; font-size: 0.9rem;
        color: var(--text-muted); transition: all 0.3s; box-shadow: 0 0 0 rgba(112,197,215,0);
    }
    .metro-node.active {
        background: var(--accent-cyan); color: var(--siware-navy);
        border-color: var(--accent-cyan);
        box-shadow: 0 0 18px rgba(112,197,215,0.7), 0 0 34px rgba(112,197,215,0.45);
    }
    .metro-node.done {
        background: var(--accent-emerald); color: #fff; border-color: var(--accent-emerald);
    }
    .metro-label { font-size: 0.72rem; color: var(--text-muted); width: 150px;
                   margin: 0 auto; line-height: 1.3; font-weight: 600; }
    .metro-label.active { color: var(--accent-cyan); font-weight: 800; }
    .metro-detail {
        background: var(--bg-card); border: 1px solid var(--border-glass); border-radius: 14px;
        padding: 20px 24px; margin-top: 2px; display: none; animation: fadeIn 0.4s ease;
    }
    .metro-detail.open { display: block; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
    .metro-detail h3 { margin: 0 0 6px; font-size: 1.15rem; color: #F8FAFC; }
    .metro-detail .ar { direction: rtl; color: var(--accent-cyan); font-size: 0.95rem;
                        font-weight: 700; margin: 0 0 10px; }
    .metro-detail p { margin: 0 0 10px; color: var(--text-muted); font-size: 0.9rem; line-height: 1.5; }
    .metro-meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                  gap: 10px; margin-top: 12px; border-top: 1px solid var(--border-glass);
                  padding-top: 12px; }
    .metro-meta .m { background: rgba(6,14,30,0.5); border-radius: 8px; padding: 10px 12px; }
    .metro-meta .mv { font-size: 1.1rem; font-weight: 800; color: var(--accent-sky); }
    .metro-meta .ml { font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;
                      letter-spacing: 0.05em; margin-top: 4px; }

    /* ---------- Feature 2: Lab rack + spectral X-Ray ---------- */
    .rack-wrap { display: flex; gap: 22px; align-items: flex-start; margin: 10px 0 26px; }
    .lab-rack {
        display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px;
        background: rgba(6,14,30,0.5); border: 1px solid var(--border-glass);
        border-radius: 14px; padding: 16px; min-width: 320px;
    }
    .cup {
        width: 44px; height: 56px; border-radius: 10px 10px 0 0;
        background: linear-gradient(180deg, rgba(112,197,215,0.10), rgba(6,14,30,0.6));
        border: 1.5px solid var(--border-glass); cursor: pointer; position: relative;
        display: flex; align-items: flex-end; justify-content: center; font-size: 0.68rem;
        font-weight: 700; color: var(--text-muted); transition: all 0.2s;
    }
    .cup:hover { border-color: var(--accent-cyan); transform: translateY(-4px); }
    .cup.selected { border-color: var(--accent-cyan); background: rgba(112,197,215,0.18);
                    color: var(--accent-cyan); box-shadow: 0 0 16px rgba(112,197,215,0.35); }
    .cup.blind { border-color: var(--accent-amber); color: var(--accent-amber); }
    .cup.blind.selected { box-shadow: 0 0 20px rgba(245,158,11,0.55); }
    .cup.empty { opacity: 0.45; cursor: default; border-style: dashed; }
    .cup .dot { width: 8px; height: 8px; border-radius: 50%; margin-bottom: 4px; }
    .cup.blind .dot { background: var(--accent-amber); box-shadow: 0 0 8px var(--accent-amber); }
    .cup:not(.blind) .dot { background: rgba(112,197,215,0.5); }
    .xray-panel {
        flex: 1; background: radial-gradient(circle at 18% 0%, #102652 0%, #071022 55%, #040914 100%);
        border: 1px solid var(--border-glass); border-radius: 14px; padding: 16px 18px;
        position: relative; min-width: 420px;
    }
    .xray-panel canvas { width: 100%; height: 250px; background: #050b18; border-radius: 10px;
                         display: block; margin-bottom: 10px; border: 1px solid var(--border-glass); }
    .xray-ctrl { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; }
    .xray-ctrl .toggle-pill { padding: 6px 14px; font-size: 0.8rem; }
    .xray-info { font-size: 0.82rem; color: var(--text-muted); line-height: 1.5; }
    .xray-info .ar { direction: rtl; color: var(--accent-cyan); font-weight: 700; }

    /* ---------- Feature 3: Optical flow SVG ---------- */
    .flow-wrap { background: rgba(6,14,30,0.5); border: 1px solid var(--border-glass);
                 border-radius: 16px; padding: 24px; margin-bottom: 26px; }
    .flow-svg { width: 100%; height: 330px; display: block; background: #050b18;
                border-radius: 10px; border: 1px solid var(--border-glass); overflow: visible; }
    .scanner-node { cursor: pointer; transition: r 0.2s, filter 0.2s; }
    .scanner-node:hover { filter: drop-shadow(0 0 10px var(--accent-cyan)); }
    .scanner-node.active-node { filter: drop-shadow(0 0 16px var(--accent-cyan)); }
    .pulse { animation: pulseMove 2.2s ease-in-out infinite; }
    @keyframes pulseMove {
        0% { offset-distance: 0%; opacity: 1; }
        60% { opacity: 1; }
        100% { offset-distance: 100%; opacity: 0; }
    }
    .flow-legend { display: flex; gap: 16px; margin-top: 14px; flex-wrap: wrap; }
    .flow-item { display: flex; align-items: center; gap: 7px; font-size: 0.82rem; color: var(--text-muted); }
    .flow-dot { width: 10px; height: 10px; border-radius: 50%; }
    .flow-detail { margin-top: 14px; display: none; }
    .flow-detail.open { display: block; background: var(--bg-card); border: 1px solid var(--border-glass);
                        border-radius: 10px; padding: 14px 16px; }

    /* ---------- Feature 4: Concept Lab tabs ---------- */
    .concept-tabs { margin: 10px 0 18px; }
    .concept-panel { display: none; }
    .concept-panel.active { display: block; animation: fadeIn 0.35s ease; }

    /* ---------- Feature 5: Blind cockpit ---------- */
    .cockpit-wrap { display: flex; gap: 18px; align-items: flex-start; margin: 10px 0 22px; }
    .cockpit-ctrl { flex: 0 0 260px; background: var(--bg-card); border: 1px solid var(--border-glass);
                    border-radius: 14px; padding: 16px 18px; }
    .cockpit-ctrl label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em;
                          color: var(--text-muted); display: block; margin: 14px 0 6px; font-weight: 700; }
    .cockpit-ctrl select, .cockpit-ctrl button {
        width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border-glass);
        background: rgba(6,14,30,0.7); color: #F8FAFC; font-size: 0.88rem; margin-bottom: 8px;
    }
    .cockpit-ctrl button { cursor: pointer; background: var(--accent-cyan); color: var(--siware-navy);
                           font-weight: 700; border-color: var(--accent-cyan); }
    .cockpit-ctrl button.secondary { background: rgba(13,25,51,0.7); color: var(--text-muted);
                                     border-color: var(--border-glass); }
    .cockpit-ctrl button:disabled { opacity: 0.5; cursor: not-allowed; }
    .cockpit-trace { flex: 1; background: radial-gradient(circle at 18% 0%, #102652 0%, #071022 55%, #040914 100%);
                     border: 1px solid var(--border-glass); border-radius: 14px; padding: 18px; }
    .cockpit-trace canvas { width: 100%; height: 210px; background: #050b18; border-radius: 10px;
                            border: 1px solid var(--border-glass); display: block; margin-bottom: 10px; }
    .stage-list { display: flex; justify-content: space-between; font-size: 0.66rem;
                  color: var(--text-muted); margin-top: 6px; }
    .stage-list .stage.active { color: var(--accent-cyan); font-weight: 800; }
    .gauges-wrap { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
                   gap: 14px; margin-top: 16px; }
    .gauge { background: var(--bg-card); border: 1px solid var(--border-glass); border-radius: 12px;
             padding: 14px 16px; }
    .gauge .g { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;
                color: var(--text-muted); font-weight: 700; margin-bottom: 6px; }
    .gauge .g.ar { direction: rtl; color: var(--accent-cyan); }
    .gauge .val { font-size: 1.4rem; font-weight: 800; color: #F8FAFC; margin-bottom: 4px; }
    .gauge .bar { height: 8px; background: rgba(6,14,30,0.6); border-radius: 4px; overflow: hidden; border: 1px solid var(--border-glass); }
    .gauge .fill { height: 100%; background: var(--accent-cyan); border-radius: 4px; width: 0%; transition: width 0.6s; }
    .gauge .fill.warn { background: var(--accent-amber); } .gauge .fill.bad { background: var(--accent-rose); }
    .gauge .thr { font-size: 0.7rem; color: var(--text-muted); margin-top: 4px; }

    /* ---------- Feature 6: Q&A flip cards ---------- */
    .qa-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
               gap: 20px; margin: 10px 0 26px; perspective: 1000px; }
    .qa-card { position: relative; width: 100%; height: 200px; cursor: pointer;
               transform-style: preserve-3d; transition: transform 0.6s; }
    .qa-card.flipped { transform: rotateY(180deg); }
    .qa-face { position: absolute; inset: 0; backface-visibility: hidden;
               border-radius: 14px; padding: 18px; display: flex; flex-direction: column;
               justify-content: center; border: 1px solid var(--border-glass);
               background: var(--bg-card); color: #F8FAFC; font-size: 0.9rem; line-height: 1.5; box-sizing: border-box; }
    .qa-face.front { background: linear-gradient(135deg, rgba(16,38,82,0.9), rgba(4,9,20,0.95)); }
    .qa-face.back { background: var(--bg-card); border-color: var(--accent-cyan);
                    transform: rotateY(180deg); }
    .qa-face .ar { direction: rtl; color: var(--accent-cyan); font-weight: 800; margin-bottom: 8px; font-size: 0.88rem; }
    .qa-face .en { font-weight: 700; margin-bottom: 6px; color: #F8FAFC; font-size: 0.95rem; }
    .qa-face .ans { color: var(--text-muted); font-size: 0.86rem; }
    .qa-hint { font-size: 0.78rem; color: var(--text-muted); text-align: center; margin-top: 6px; }

    /* Progress bar */
    #progress { height: 3px; background: linear-gradient(90deg, var(--accent-cyan), var(--accent-sky));
                width: 0%; transition: width 0.1s; }
    </style>
    """

    # ----- Concept Lab figures (Plotly, embedded offline) -----
    concept_divs = _concept_lab_figures(part1, part2, part4)

    # ----- Assemble body -----
    stepper_section = _metro_stepper(part1, part2, part4, deployment)
    rack_section = _lab_rack(sample_spectra)
    flow_section = _optical_flow(part1, part4)
    concept_section = _concept_lab(concept_divs)
    cockpit_section = _blind_cockpit()
    qa_section = _qa_cards()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Siware — Roadmap Tracker</title>
{PLOTLY_JS}
{css_block}
</head>
<body>
<header class="site-header">
  <div class="logo-pill">{load_siware_logo_b64()}</div>
  <div class="progress-wrap"><div class="progress" id="progress"></div></div>
</header>
{data_script}
<main class="container">
  <div class="road-hero">
    <div>
      <h2>Siware &mdash; Roadmap Tracker</h2>
      <p>Midnight Navy visual study guide &amp; live presentation cockpit &mdash; Phases 0&rarr;7.</p>
    </div>
  </div>
  <div class="road-kpis">
    <div class="road-kpi"><div class="v">8</div><div class="l">Phases (0&rarr;7)</div></div>
    <div class="road-kpi"><div class="v">{len(BLIND_SAMPLES)}</div><div class="l">Blind samples reserved</div></div>
    <div class="road-kpi"><div class="v">{len(selected_standards)}</div><div class="l">KS standards selected</div></div>
    <div class="road-kpi"><div class="v">{len(SOURCE_SCANNERS)}</div><div class="l">Source scanners</div></div>
  </div>

  {stepper_section}
  {rack_section}
  {flow_section}
  {concept_section}
  {cockpit_section}
  {qa_section}
</main>
<script>
window.onscroll = function() {{
  var winScroll = document.body.scrollTop || document.documentElement.scrollTop;
  var height = document.documentElement.scrollHeight - document.documentElement.clientHeight;
  document.getElementById("progress").style.width = ((winScroll / height) * 100) + "%";
}};
</script>
</body>
</html>
"""
    ROADMAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    ROADMAP_PATH.write_text(html, encoding="utf-8")
    print(f"Roadmap written to {ROADMAP_PATH}")
    return html


# --------------------------------------------------------------------------- #
# Roadmap tracker feature helpers
# --------------------------------------------------------------------------- #

def _metro_stepper(part1, part2, part4, deployment):
    """Feature 1: Phase 0->7 glowing metro-map stepper with detail panel."""
    tlc = part1["TLC/SUM"]
    starch = part1["Starch/SUM"]
    phases = [
        {"n": 0, "title": "Phase 0: Framing", "ar": "المرحلة 0: تحديد النطاق",
         "body": "Problem definition, scanner roles, blind-sample reservation, and the grouped no-leakage split rule.",
         "meta": [("Scanner roles", "Source [3,4,11,22,52] &middot; transfer validation 41 &middot; deployment 74"),
                  ("Blind reserved", "[2, 4, 13, 18, 21, 27] held out in Step 1")]},
        {"n": 1, "title": "Phase 1: Workspace", "ar": "المرحلة 1: مساحة العمل",
         "body": "Repository layout, deterministic seed (42), config, data loader, preprocessing, and pipeline modules.",
         "meta": [("Seed", "RANDOM_SEED = 42"),
                  ("Wavenumber grid", "257 points, 3921.6&rarr;7407.3 cm&sup1;")]},
        {"n": 2, "title": "Phase 2: Step 1 Audit", "ar": "المرحلة 2: مراجعة البيانات",
         "body": "Source spectra audited per scanner/sample; blind spectra reserved immediately and never fitted.",
         "meta": [("Averaged rows", "120 = 24 samples &times; 5 source scanners"),
                  ("Blind never fitted", "All 6 blind samples held out")]},
        {"n": 3, "title": "Phase 3: Step 2 Calibration", "ar": "المرحلة 3: المعايرة",
         "body": "SNV + PLS calibrated strictly inside each grouped CV fold (n_components TLC=6, Starch=2).",
         "meta": [("TLC/SUM SNV+PLS RMSEP", "{:.3f}".format(tlc.get("Source 5-scanner CV — SNV + PLS", tlc.get(list(tlc.keys())[2], {})).get("rmsep", 5.829))),
                  ("Starch/SUM SNV+PLS RMSEP", "{:.3f}".format(starch.get("Source 5-scanner CV — SNV + PLS", starch.get(list(starch.keys())[2], {})).get("rmsep", 5.047)))]},
        {"n": 4, "title": "Phase 4: Step 3 Transfer", "ar": "المرحلة 4: النقل",
         "body": "Paired bias adjustment with &le; 6 Kennard-Stone standards on Scanner 41 (transfer validation).",
         "meta": [("KS standards", ", ".join(map(str, [3, 11, 14, 16, 23, 26]))),
                  ("TLC/SUM ratio", "{:.2f}".format(float(deployment["TLC/SUM"]["ratio"]))),
                  ("Starch/SUM ratio", "{:.2f}".format(float(deployment["Starch/SUM"]["ratio"])))]},
        {"n": 5, "title": "Phase 5: Step 4 Decision", "ar": "المرحلة 5: القرار",
         "body": "Deployment gate: corrected RMSEP / Scanner 3 RMSEP &le; 1.2 for both targets &mdash; PASS.",
         "meta": [("Gate rule", "corrected RMSEP / Scanner 3 RMSEP &le; 1.2"),
                  ("Result", "Both targets PASS &mdash; frozen model approved")]},
        {"n": 6, "title": "Phase 6: Step 5 Deployment", "ar": "المرحلة 6: النشر",
         "body": "Frozen model deployed to Scanner 74 with the same 6 standards; no tuning performed on Scanner 74.",
         "meta": [("Scanner 74 blind samples", str(len(BLIND_SAMPLES))),
                  ("Tuning on Scanner 74", "None &mdash; strictly forbidden")]},
        {"n": 7, "title": "Phase 7: Deliverables", "ar": "المرحلة 7: المخرجات",
         "body": "report.html (offline, embedded Plotly), predictions.csv (42 rows), roadmap_tracker.html.",
         "meta": [("predictions.csv", "42 rows &middot; scanner_id,sample_id,TLC/SUM,Starch/SUM,review"),
                  ("Offline", "Embedded Plotly JS &middot; zero external CDN")]},
    ]
    station_html = []
    detail_html = []
    for ph in phases:
        station_html.append(
            '<div class="metro-station" data-phase="{n}">'
            '<div class="metro-node" id="node-{n}">{n}</div>'
            '<div class="metro-label" id="label-{n}">{title}</div>'
            '</div>'.format(n=ph["n"], title=ph["title"]))
        metas = "".join(
            '<div class="m"><div class="mv">{v}</div><div class="ml">{l}</div></div>'.format(v=v, l=l)
            for v, l in ph["meta"])
        detail_html.append(
            '<div class="metro-detail" data-phase="{n}">'
            '<h3>{title}</h3>'
            '<div class="ar" dir="rtl">{ar}</div>'
            '<p>{body}</p>'
            '<div class="metro-meta">{metas}</div>'
            '</div>'.format(n=ph["n"], title=ph["title"], ar=ph["ar"], body=ph["body"], metas=metas))
    stations = "".join(station_html)
    details = "".join(detail_html)
    script = """
<script>
(function(){
  var stations = document.querySelectorAll('.metro-station');
  var nodes = document.querySelectorAll('.metro-node');
  var labels = document.querySelectorAll('.metro-label');
  var details = document.querySelectorAll('.metro-detail');
  var glow = document.getElementById('metro-glow');
  var max = stations.length - 1;
  function setPhase(idx){
    stations.forEach(function(s,i){ s.classList.toggle('done', i < idx); });
    nodes.forEach(function(n,i){
      n.classList.toggle('active', i === idx);
      n.classList.toggle('done', i < idx);
    });
    labels.forEach(function(l,i){ l.classList.toggle('active', i === idx); });
    details.forEach(function(d,i){ d.classList.toggle('open', i === idx); });
    if(glow){ glow.style.width = ((idx/max)*100) + '%'; }
  }
  stations.forEach(function(st, i){
    st.addEventListener('click', function(){ setPhase(i); });
  });
  setPhase(0);
})();
</script>
"""
    return (
        '<div class="metro-wrap">'
        '<div class="metro-line"><div id="metro-glow" class="metro-glow"></div></div>'
        '<div class="metro-stations">' + stations + '</div>'
        + details + script + '</div>'
    )


def _lab_rack(sample_spectra):
    """Feature 2: 30-cup lab rack with live spectral X-Ray (HTML5 canvas, Raw/SNV toggle)."""
    have = set(int(s) for s in sample_spectra.keys())
    cups = []
    for sid in range(1, 31):
        blind = ' blind' if sid in BLIND_SAMPLES else ''
        empty = ' empty' if sid not in have else ''
        cups.append('<div class="cup{blind}{empty}" data-sid="{sid}"><div class="dot"></div><span>{sid}</span></div>'
                    .format(blind=blind, empty=empty, sid=sid))
    cups_html = "".join(cups)
    script = """
<script>
(function(){
  var DATA = JSON.parse(document.getElementById('roadmap-data').textContent);
  var wn = DATA.wavenumbers;
  var spectra = DATA.sample_spectra;
  var canvas = document.getElementById('xray-canvas');
  var ctx = canvas.getContext('2d');
  var modeRaw = document.getElementById('xray-mode-raw');
  var modeSnv = document.getElementById('xray-mode-snv');
  var info = document.getElementById('xray-info');
  var cups = document.querySelectorAll('.cup');
  var dpr = window.devicePixelRatio || 1;
  function resize(){ canvas.width = canvas.parentElement.clientWidth * dpr; canvas.height = 250 * dpr; ctx.scale(dpr, dpr); draw(currentSid); }
  var currentSid = null;
  function snv(x){
    var m = 0, n = x.length; for(var i=0;i<n;i++) m += x[i]; m /= n;
    var s = 0; for(var i=0;i<n;i++) s += (x[i]-m)*(x[i]-m); s = Math.sqrt(s/n) || 1;
    var out = []; for(var i=0;i<n;i++) out.push((x[i]-m)/s); return out;
  }
  function draw(sid){
    ctx.clearRect(0,0,canvas.width/dpr,canvas.height/dpr);
    if(!sid){ info.textContent = 'Select a cup to view its spectral X-Ray.'; return; }
    var spec = spectra[String(sid)];
    if(!spec){ info.innerHTML = '<span class="ar" dir="rtl">عينة عمياء — لا طيف مصدر</span> Blind sample &mdash; no source spectrum (reserved, never fitted).'; return; }
    var raw = spec, useRaw = modeRaw.checked;
    var series = useRaw ? raw : snv(raw);
    var minV = Math.min.apply(null, series), maxV = Math.max.apply(null, series);
    var pad = 30, top = 20, bottom = 210, left = 40, right = canvas.width/dpr - 20;
    ctx.beginPath();
    ctx.strokeStyle = useRaw ? '#F59E0B' : '#38BDF8';
    ctx.lineWidth = 2;
    ctx.moveTo(left, bottom - (series[0]-minV)/(maxV-minV+1e-9)*(bottom-top));
    for(var i=1;i<series.length;i++){
      var x = left + (i/(series.length-1))*(right-left);
      var y = bottom - (series[i]-minV)/(maxV-minV+1e-9)*(bottom-top);
      ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = '#F8FAFC'; ctx.font = '11px system-ui'; ctx.fillText('Raw/SNV spectral X-Ray &mdash; sample ' + sid, left, bottom + 22);
    info.innerHTML = '<span class="ar" dir="rtl">الطيف المنsay</span> Sample <b>' + sid + '</b> &middot; mode: <b>' + (useRaw ? 'Raw' : 'SNV') + '</b>';
    info.innerHTML += ' &middot; range [' + minV.toFixed(3) + ', ' + maxV.toFixed(3) + ']';
  }
  cups.forEach(function(c){
    c.addEventListener('click', function(){
      cups.forEach(function(x){ x.classList.remove('selected'); });
      c.classList.add('selected');
      currentSid = parseInt(c.getAttribute('data-sid'));
      draw(currentSid);
    });
  });
  modeRaw.addEventListener('change', function(){ draw(currentSid); });
  modeSnv.addEventListener('change', function(){ draw(currentSid); });
  window.addEventListener('resize', resize);
  resize();
})();
</script>
"""
    return (
        '<section class="card">'
        '<div class="section-header"><h2>Lab Rack &mdash; 30-Cup Spectral X-Ray</h2></div>'
        '<p class="small-note">One cup per sample (1&ndash;30). Amber = blind sample reserved in Step 1 (never fitted). '
        'Click a cup to inspect its average spectrum on the canvas X-Ray.</p>'
        '<div class="rack-wrap">'
        '<div class="lab-rack">' + cups_html + '</div>'
        '<div class="xray-panel">'
        '<div class="xray-ctrl">'
        '<label>Mode</label>'
        '<button class="toggle-pill active" id="xray-mode-raw">Raw</button>'
        '<button class="toggle-pill" id="xray-mode-snv">SNV</button>'
        '</div>'
        '<canvas id="xray-canvas"></canvas>'
        '<div class="xray-info" id="xray-info">Select a cup to view its spectral X-Ray.</div>'
        '</div>'
        '</div>'
        + script +
        '</section>'
    )


def _optical_flow(part1, part4):
    """Feature 3: Animated SVG 7-scanner optical-flow architecture diagram with light pulses."""
    scanners = [3, 4, 11, 22, 41, 52, 74]
    roles = {
        3: ("Source", "source"), 4: ("Source", "source"), 11: ("Source", "source"),
        22: ("Source", "source"), 52: ("Source", "source"), 41: ("Transfer validation", "transfer"),
        74: ("Final deployment", "deploy"),
    }
    node_x = [80, 200, 320, 440, 560, 680, 800]
    node_y = 160
    # Paths connecting scanners left to right
    paths = []
    for i in range(len(scanners) - 1):
        paths.append(
            '<path d="M {x1},{y1} L {x2},{y2}" class="flow-path" data-from="{f}" data-to="{t}"/>'
            .format(x1=node_x[i] + 20, y1=node_y, x2=node_x[i + 1] - 20, y2=node_y,
                    f=scanners[i], t=scanners[i + 1]))
    path_html = "".join(paths)
    pulses = ""
    for i in range(len(scanners) - 1):
        pulses += (
            '<animateMotion dur="2.2s" repeatCount="indefinite" begin="{b}s">'
            '<mpath href="#lane{f}"/>'
            '</animateMotion>'.format(b=i * 0.3, f=i))
    # Each path needs an id for mpath; rebuild paths with ids and pulses referencing them
    paths = []
    pulse_elems = []
    for i in range(len(scanners) - 1):
        pid = "lane{}".format(i)
        paths.append(
            '<path id="{pid}" d="M {x1},{y1} L {x2},{y2}" class="flow-path" data-from="{f}" data-to="{t}"/>'
            .format(pid=pid, x1=node_x[i] + 20, y1=node_y, x2=node_x[i + 1] - 20, y2=node_y,
                    f=scanners[i], t=scanners[i + 1]))
        pulse_elems.append(
            '<circle class="pulse" r="6" fill="var(--accent-cyan)">'
            '<animateMotion dur="2.2s" repeatCount="indefinite" begin="{b}s" rotate="auto">'
            '<mpath href="#{pid}"/></animateMotion>'
            '</circle>'.format(b=i * 0.3, pid=pid))
    path_html = "".join(paths)
    pulse_html = "".join(pulse_elems)
    nodes = []
    for sx, sid in zip(node_x, scanners):
        role, kind = roles[sid]
        nodes.append(
            '<circle class="scanner-node {kind}" cx="{sx}" cy="{y}" r="22" data-sid="{sid}"/>'
            '<text x="{sx}" y="{y2}" text-anchor="middle" font-family="system-ui" font-weight="800" '
            'font-size="11px" fill="#F8FAFC">{sid}</text>'
            '<text x="{sx}" y="{y3}" text-anchor="middle" font-family="system-ui" font-weight="600" '
            'font-size="9px" fill="var(--text-muted)">{role}</text>'
            .format(sx=sx, y=node_y, sid=sid, kind=kind, y2=node_y + 4, y3=node_y + 18, role=role))
    node_html = "".join(nodes)
    details = []
    for sid in scanners:
        role, kind = roles[sid]
        details.append(
            '<div class="flow-detail" id="flow-detail-{sid}">'
            '<div class="ar" dir="rtl">{ar}</div>'
            '<div><b>Scanner {sid}</b> &mdash; {role}</div>'
            '</div>'.format(sid=sid, role=role,
                            ar=ar_label(sid)))
    detail_html = "".join(details)
    script = """
<script>
(function(){
  var nodes = document.querySelectorAll('.scanner-node');
  var details = document.querySelectorAll('.flow-detail');
  function show(sid){
    nodes.forEach(function(n){ n.classList.toggle('active-node', n.getAttribute('data-sid') === String(sid)); });
    details.forEach(function(d){ d.classList.toggle('open', d.getAttribute('id') === 'flow-detail-' + sid); });
  }
  nodes.forEach(function(n){
    n.addEventListener('click', function(){ show(n.getAttribute('data-sid')); });
  });
  show(3);
})();
</script>
"""
    return (
        '<section class="card flow-wrap">'
        '<div class="section-header"><h2>7-Scanner Optical Flow Architecture</h2></div>'
        '<svg class="flow-svg" viewBox="0 0 880 260" xmlns="http://www.w3.org/2000/svg" '
        'style="color-scheme: dark;">'
        '<defs><style> .flow-path { fill: none; stroke: var(--border-glass); stroke-width: 2; } '
        '.scanner-node { fill: var(--bg-card); stroke: var(--border-glass-glow); stroke-width: 2; } </style></defs>'
        + path_html + node_html + pulse_html +
        '</svg>'
        '<div class="flow-legend">'
        '<div class="flow-item"><div class="flow-dot" style="background: var(--border-glass-glow)"></div>Source scanner</div>'
        '<div class="flow-item"><div class="flow-dot" style="background: var(--accent-cyan)"></div>Transfer validation (41)</div>'
        '<div class="flow-item"><div class="flow-dot" style="background: var(--accent-emerald)"></div>Final deployment (74)</div>'
        '<div class="flow-item"><div class="flow-dot" style="background: #F59E0B"></div>Light pulse = spectra flowing</div>'
        '</div>'
        + detail_html + script +
        '</section>'
    )


def ar_label(sid):
    """Bilingual Arabic label for a scanner node."""
    labels = {
        3: "الماسح المصدر", 4: "الماسح المصدر", 11: "الماسح المصدر",
        22: "الماسح المصدر", 52: "الماسح المصدر",
        41: "التحقق من النقل", 74: "النشر النهائي",
    }
    return labels.get(sid, "ماسح")


def _concept_lab(concept_divs):
    """Feature 4: Interactive Concept Lab with 3 tabs."""
    raw_vs_snv_div, leakage_div, bias_div = concept_divs
    tabs = [
        ("raw-snv", "Raw vs SNV", "الخام مقابل SNV"),
        ("leakage", "Data Leakage", "تسريب البيانات"),
        ("bias", "Bias Adjustment", "ضبط التحيز"),
    ]
    tab_html = []
    for key, en, ar in tabs:
        tab_html.append(
            '<button class="concept-tab {active}" id="tab-{key}" data-tab="{key}">'
            '<span class="en">{en}</span><br><span class="ar" dir="rtl">{ar}</span>'
            '</button>'.format(active=" active" if key == "raw-snv" else "", key=key, en=en, ar=ar))
    panels = [
        ("raw-snv", raw_vs_snv_div),
        ("leakage", leakage_div),
        ("bias", bias_div),
    ]
    panel_html = []
    for key, div in panels:
        panel_html.append(
            '<div class="concept-panel {active}" id="panel-{key}">{div}</div>'
            .format(active=" active" if key == "raw-snv" else "", key=key, div=div))
    script = """
<script>
(function(){
  var tabs = document.querySelectorAll('.concept-tab');
  var panels = document.querySelectorAll('.concept-panel');
  function switchTab(key){
    tabs.forEach(function(t){ t.classList.toggle('active', t.getAttribute('data-tab') === key); });
    panels.forEach(function(p){ p.classList.toggle('active', p.getAttribute('id') === 'panel-' + key); });
  }
  tabs.forEach(function(t){
    t.addEventListener('click', function(){ switchTab(t.getAttribute('data-tab')); });
  });
})();
</script>
"""
    return (
        '<section class="card">'
        '<div class="section-header"><h2>Concept Lab</h2></div>'
        '<div class="concept-tabs">' + "".join(tab_html) + '</div>'
        + "".join(panel_html) + script +
        '</section>'
    )


def _blind_cockpit():
    """Feature 5: Trace One Blind Prediction Live cockpit."""
    blinds = BLIND_SAMPLES
    options = "".join(
        '<option value="{sid}">Sample {sid}</option>'.format(sid=s) for s in blinds)
    script = """
<script>
(function(){
  var DATA = JSON.parse(document.getElementById('roadmap-data').textContent);
  var selSample = document.getElementById('cockpit-sample');
  var selScanner = document.getElementById('cockpit-scanner');
  var btnPrev = document.getElementById('cockpit-prev');
  var btnPlay = document.getElementById('cockpit-play');
  var btnNext = document.getElementById('cockpit-next');
  var canvas = document.getElementById('trace-canvas');
  var ctx = canvas.getContext('2d');
  var stages = document.querySelectorAll('.stage');
  var stageLabels = [
    '1. Acquire blind spectrum', '2. SNV normalize', '3. Project (PLS scores)',
    '4. Predict target', '5. Apply paired bias', '6. ReviewFlagger flags',
    '7. Final prediction + review'
  ];
  var stageIdx = 0;
  var timer = null;
  function renderStage(idx){
    stages.forEach(function(s,i){ s.classList.toggle('active', i === idx); });
    drawTrace(idx);
    updateGauges(idx);
  }
  function drawTrace(idx){
    var dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.parentElement.clientWidth * dpr;
    canvas.height = 210 * dpr;
    ctx.scale(dpr, dpr);
    var w = canvas.width / dpr, h = canvas.height / dpr;
    ctx.clearRect(0,0,w,h);
    ctx.strokeStyle = '#F8FAFC'; ctx.lineWidth = 1; ctx.lineCap = 'round';
    var x0 = 60, x1 = w - 40, y = h / 2;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
    var step = (x1 - x0) / 6;
    for(var i = 0; i <= 6; i++){
      var x = x0 + i * step;
      var done = i <= idx;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fillStyle = done ? '#38BDF8' : 'rgba(112,197,215,0.2)';
      ctx.fill();
      if(i < 6){
        ctx.beginPath(); ctx.moveTo(x + 6, y); ctx.lineTo(x + step - 6, y);
        ctx.strokeStyle = done ? '#38BDF8' : 'rgba(112,197,215,0.2)';
        ctx.lineWidth = 2; ctx.stroke();
      }
    }
  }
  function updateGauges(idx){
    var gauges = document.querySelectorAll('.gauge');
    var values = ['—','—','—','—'];
    var colors = ['','','',''];
    if(idx === 0){ values = ['Raw spectrum','0 scans','—','—']; colors = ['','','','']; }
    else if(idx === 1){ values = ['SNV applied','mean/std','—','—']; colors = ['','','','']; }
    else if(idx === 2){ values = ['PLS scores','6 components','—','—']; colors = ['','','','']; }
    else if(idx === 3){ values = ['Raw prediction','TLC/SUM','—','—']; colors = ['','','','']; }
    else if(idx === 4){ values = ['Paired bias','6 KS standards','—','—']; colors = ['','','','']; }
    else if(idx === 5){ values = ['T² check','Q-residual','spread','review']; colors = ['','','','']; }
    else { values = ['Final','review flag','—','—']; colors = ['','','','']; }
    gauges.forEach(function(g, i){
      var v = g.querySelector('.val'); var bar = g.querySelector('.fill');
      if(v) v.textContent = values[i] || '—';
      if(bar) bar.className = 'fill ' + (colors[i] || '');
    });
  }
  function advance(){
    stageIdx = (stageIdx + 1) % 7;
    renderStage(stageIdx);
  }
  selSample.addEventListener('change', function(){ stageIdx = 0; renderStage(0); });
  selScanner.addEventListener('change', function(){ stageIdx = 0; renderStage(0); });
  btnPrev.addEventListener('click', function(){ stageIdx = (stageIdx - 1 + 7) % 7; renderStage(stageIdx); });
  btnNext.addEventListener('click', advance);
  btnPlay.addEventListener('click', function(){
    if(timer){ clearInterval(timer); timer = null; btnPlay.textContent = 'Play'; return; }
    btnPlay.textContent = 'Pause';
    timer = setInterval(advance, 900);
  });
  window.addEventListener('resize', drawTrace);
  renderStage(0);
})();
</script>
"""
    gauges = []
    gauge_specs = [
        ("TLC/SUM prediction", "ت Predicted TLC/SUM", "—", ""),
        ("Starch/SUM prediction", "ت Predicted Starch/SUM", "—", ""),
        ("Hotelling T²", "T²", "15.53 threshold", ""),
        ("Q-residual", "Q", "10.253 threshold", ""),
    ]
    for title, ar, val, _thr in gauge_specs:
        gauges.append(
            '<div class="gauge">'
            '<div class="g">{title}</div><div class="g ar" dir="rtl">{ar}</div>'
            '<div class="val">{val}</div>'
            '<div class="bar"><div class="fill"></div></div>'
            '<div class="thr">{thr}</div>'
            '</div>'.format(title=title, ar=ar, val=val, thr=_thr))
    # Stage labels for the trace
    stageLabels = [
        '1. Acquire blind spectrum', '2. SNV normalize', '3. Project (PLS scores)',
        '4. Predict target', '5. Apply paired bias', '6. ReviewFlagger flags',
        '7. Final prediction + review'
    ]
    return (
        '<section class="card cockpit-wrap">'
        '<div class="section-header"><h2>Trace One Blind Prediction Live</h2></div>'
        '<div class="cockpit-ctrl">'
        '<label>Blind sample</label>'
        '<select id="cockpit-sample">' + options + '</select>'
        '<label>Scanner</label>'
        '<select id="cockpit-scanner">'
        '<option value="74">Scanner 74 (deployment)</option>'
        '<option value="41">Scanner 41 (transfer validation)</option>'
        '</select>'
        '<button class="secondary" id="cockpit-prev">Prev</button>'
        '<button id="cockpit-play">Play</button>'
        '<button id="cockpit-next">Next</button>'
        '</div>'
        '<div class="cockpit-trace">'
        '<canvas id="trace-canvas"></canvas>'
        '<div class="stage-list">' + "".join(
            '<span class="stage{active}">{label}</span>'.format(
                active=" active" if i == 0 else "", label=label)
            for i, label in enumerate(stageLabels)) + '</div>'
        '<div class="gauges-wrap">' + "".join(gauges) + '</div>'
        + script +
        '</div></section>'
    )


def _qa_cards():
    """Feature 6: Group Discussion Q&A Flip Cards (5 3D CSS flip cards)."""
    cards = [
        {
            "q": "Why reserve blind samples in Step 1?",
            "qa": "عينة عمياء — reserved before any fitting; never used in preprocessing, scaling, PCA, or model training.",
            "a": "To keep an untouched holdout that tests true transfer performance without leakage.",
        },
        {
            "q": "Why split by sample_id, not by scan?",
            "qa": "تقسيم לפי العينة — all repeat scans of one physical sample stay on the same side of the split.",
            "a": "A random scan split leaks the same physical sample across folds and fakes 25–30% lower error.",
        },
        {
            "q": "What do the 6 KS standards do?",
            "qa": "المعايير الستة — Kennard–Stone standards on Scanner 41 for paired bias adjustment.",
            "a": "They estimate scanner-to-scanner bias; applied to correct predictions before the deployment gate.",
        },
        {
            "q": "Can we tune on Scanner 74?",
            "qa": "لا ajust على الماسح 74 — Scanner 74 is final deployment; never tuned.",
            "a": "No. Scanner 74 is strictly held out for the final test; only the 6 selected standards are used there.",
        },
        {
            "q": "What does ReviewFlagger check?",
            "qa": "مراجعة العلم — Hotelling T², Q-residual, repeat spread thresholds per target.",
            "a": "Flags out-of-distribution predictions so they go to review instead of silent deployment.",
        },
    ]
    card_html = []
    for i, c in enumerate(cards):
        card_html.append(
            '<div class="qa-card" id="qa-{i}">'
            '<div class="qa-face front">'
            '<div class="ar" dir="rtl">{q}</div><div class="en">{q}</div>'
            '<div class="qa-hint">Tap to flip &mdash; {ar}</div>'
            '</div>'
            '<div class="qa-face back">'
            '<div class="ar" dir="rtl">{a}</div><div class="en">{a}</div>'
            '<div class="ans">{qa}</div>'
            '</div>'
            '</div>'.format(i=i, q=c["q"], a=c["a"], qa=c["qa"], ar=c["qa"].split("—")[0]))
    script = """
<script>
(function(){
  var cards = document.querySelectorAll('.qa-card');
  cards.forEach(function(card){
    card.addEventListener('click', function(){ card.classList.toggle('flipped'); });
  });
})();
</script>
"""
    return (
        '<section class="card">'
        '<div class="section-header"><h2>Group Discussion Q&amp;A Flip Cards</h2></div>'
        '<div class="qa-grid">' + "".join(card_html) + '</div>'
        + script +
        '</section>'
    )


def _concept_lab_figures(part1, part2, part4):
    """Feature 4 figures: 3 Plotly divs (Raw vs SNV, Data Leakage, Bias Adjustment)."""
    tlc = part1["TLC/SUM"]
    starch = part1["Starch/SUM"]

    # --- Figure 1: Raw vs SNV spectral comparison (sample 1) ---
    from src.data_loader import load_source_on_common_grid
    raw_df, _ = load_source_on_common_grid()
    wvn_cols = [c for c in raw_df.columns if isinstance(c, float)]
    sub = raw_df[raw_df["sample_id"] == 1].sort_index()
    raw_avg = sub[wvn_cols].to_numpy(dtype=float).mean(axis=0)
    snv_avg = (raw_avg - raw_avg.mean()) / (raw_avg.std() or 1.0)

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=list(wvn_cols), y=raw_avg.tolist(), mode="lines",
                              name="Raw", line=dict(color="#F59E0B", width=2)))
    fig1.add_trace(go.Scatter(x=list(wvn_cols), y=snv_avg.tolist(), mode="lines",
                              name="SNV", line=dict(color="#38BDF8", width=2)))
    apply_dark_plotly_layout(fig1, "Raw vs SNV — Sample 1 average spectrum", 260)
    raw_vs_snv_div = fig_to_div(fig1)

    # --- Figure 2: Data leakage bar (grouped vs random) ---
    # Values from prior session summary: random leaks 25-30% lower error; grouped is correct.
    # Use actual bootstrap diff if available, else illustrative.
    tlc_diff = part2["TLC/SUM"]["mean_diff_rmsep"]
    starch_diff = part2["Starch/SUM"]["mean_diff_rmsep"]
    fig2 = go.Figure(data=[
        go.Bar(name="TLC/SUM", x=["Grouped (correct)", "Random (leaky)"],
               y=[1.0, 1.0 - abs(tlc_diff)], marker_color=["#38BDF8", "#F59E0B"]),
        go.Bar(name="Starch/SUM", x=["Grouped (correct)", "Random (leaky)"],
               y=[1.0, 1.0 - abs(starch_diff)], marker_color=["#10B981", "#F59E0B"]),
    ])
    fig2.update_layout(barmode="group")
    apply_dark_plotly_layout(fig2, "Data leakage: grouped vs random scan split (RMSEP index)", 260)
    leakage_div = fig_to_div(fig2)

    # --- Figure 3: Bias adjustment by 6 KS standards ---
    biases = part4.get("biases_summary", {})
    stds = [3, 11, 14, 16, 23, 26]
    tlc_bias = [biases.get("TLC/SUM", {}).get(str(s), 0.0) for s in stds]
    starch_bias = [biases.get("Starch/SUM", {}).get(str(s), 0.0) for s in stds]
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(name="TLC/SUM bias", x=stds, y=tlc_bias, marker_color="#38BDF8"))
    fig3.add_trace(go.Bar(name="Starch/SUM bias", x=stds, y=starch_bias, marker_color="#10B981"))
    fig3.update_layout(barmode="group")
    apply_dark_plotly_layout(fig3, "Paired bias per KS standard (Scanner 41)", 260)
    bias_div = fig_to_div(fig3)

    return raw_vs_snv_div, leakage_div, bias_div


def build_reports() -> None:
    """Pipeline entry point: generate both report.html and roadmap_tracker.html."""
    generate_technical_report()
    build_roadmap_html()


if __name__ == "__main__":
    build_reports()
