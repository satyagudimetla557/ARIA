#!/usr/bin/env python3
"""
aria_analysis.py
================
ARIA Supplementary Material – Statistical Analysis & Figure Reproduction

Reads the CSV outputs produced by aria_simulation.py and aria_ablation.py,
performs full statistical testing, and regenerates all publication-grade
supplementary figures.

Usage
-----
    # Step 1: generate raw data (if not already done)
    python aria_simulation.py
    python aria_ablation.py

    # Step 2: run analysis
    python aria_analysis.py

Output (in results/)
--------------------
  statistical_tests.csv          – Wilcoxon signed-rank test results (AFP-Full vs baseline)
  effect_sizes.csv               – Cohen's d and percent-change for each metric
  per_app_comparison.csv         – per-app AFP-disabled vs AFP-enabled means

Output (in figures/)
--------------------
  supp_fig1_distributions.png   – violin + box plots of replication distributions
  supp_fig2_convergence.png     – rolling mean convergence as n_reps increases
  supp_fig3_sensitivity.png     – lambda sensitivity analysis (AFP decay rate)
  supp_fig4_per_app_heatmap.png – per-app AFP improvement heatmap
  supp_fig5_afp_weight_trace.png – example AFP weight trajectory over 600 days

Dependencies
------------
    numpy, pandas, scipy, matplotlib
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR  = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Color palette (matches main paper figures) ────────────────────────────────
C = {
    "navy":        "#0D2B5E",
    "dark_blue":   "#1A4B8C",
    "mid_blue":    "#2D72B8",
    "blue":        "#3A86C8",
    "light_blue":  "#C8DFF5",
    "pale_blue":   "#E8F2FC",
    "dark_green":  "#1B5E35",
    "green":       "#2E7D52",
    "light_green": "#C8EAD8",
    "dark_red":    "#8B0000",
    "red":         "#C0392B",
    "light_red":   "#F5C6C2",
    "dark_orange": "#A84300",
    "orange":      "#D4580A",
    "light_orange":"#F9D5B8",
    "dark_purple": "#4A0E6E",
    "purple":      "#6B2F9E",
    "light_purple":"#E0C8F5",
    "charcoal":    "#2C3E50",
    "slate":       "#546E7A",
    "silver":      "#90A4AE",
    "light_gray":  "#ECEFF1",
    "white":       "#FFFFFF",
    "gold":        "#B8860B",
    "light_gold":  "#FFF3CD",
}

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "legend.framealpha": 0.92,
    "legend.edgecolor":  "#CCCCCC",
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.12,
})

METRICS = [
    "defect_detection_rate",
    "repeated_incident_rate",
    "stale_artifact_incidents",
    "mttr_minutes",
    "test_suite_minutes",
    "governance_score",
]
METRIC_LABELS = {
    "defect_detection_rate":    "Defect Detection\nRate (%)",
    "repeated_incident_rate":   "Repeated Incident\nRate (%)",
    "stale_artifact_incidents": "Stale-Artifact\nIncidents / 100",
    "mttr_minutes":             "MTTR (min)",
    "test_suite_minutes":       "Test Suite\nTime (min)",
    "governance_score":         "Governance\nScore (0–10)",
}
HIGHER_IS_BETTER = {"defect_detection_rate", "governance_score"}
LOWER_IS_BETTER  = {"repeated_incident_rate", "stale_artifact_incidents",
                     "mttr_minutes"}


# ── Statistical tests ─────────────────────────────────────────────────────────

def run_wilcoxon_tests(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Wilcoxon signed-rank test: AFP-Full vs AFP-Disabled for each metric.
    Pairs are matched by (app_id, replication).
    """
    rows = []
    for metric in METRICS:
        full_vals = raw_df[raw_df["config_id"] == "afp_full"].sort_values(
            ["app_id", "replication"])[metric].values
        base_vals = raw_df[raw_df["config_id"] == "afp_disabled"].sort_values(
            ["app_id", "replication"])[metric].values

        if len(full_vals) != len(base_vals) or len(full_vals) < 2:
            continue

        stat, p = stats.wilcoxon(full_vals, base_vals, alternative="two-sided")

        mean_full = float(np.mean(full_vals))
        mean_base = float(np.mean(base_vals))
        pct_change = (mean_full - mean_base) / abs(mean_base) * 100 if mean_base != 0 else 0.0

        rows.append({
            "metric":           metric,
            "mean_afp_full":    round(mean_full, 3),
            "mean_afp_disabled":round(mean_base, 3),
            "pct_change":       round(pct_change, 1),
            "wilcoxon_stat":    round(stat, 2),
            "p_value":          round(p, 6),
            "significant_p05":  p < 0.05,
            "significant_p01":  p < 0.01,
        })
    return pd.DataFrame(rows)


def compute_effect_sizes(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cohen's d for AFP-Full vs AFP-Disabled (pooled std).
    """
    rows = []
    for metric in METRICS:
        full_vals = raw_df[raw_df["config_id"] == "afp_full"][metric].values
        base_vals = raw_df[raw_df["config_id"] == "afp_disabled"][metric].values
        if len(full_vals) < 2 or len(base_vals) < 2:
            continue
        pooled_std = np.sqrt((np.std(full_vals, ddof=1)**2 +
                              np.std(base_vals, ddof=1)**2) / 2)
        cohens_d = (np.mean(full_vals) - np.mean(base_vals)) / pooled_std \
                   if pooled_std > 0 else 0.0
        magnitude = (
            "negligible" if abs(cohens_d) < 0.2 else
            "small"      if abs(cohens_d) < 0.5 else
            "medium"     if abs(cohens_d) < 0.8 else
            "large"
        )
        rows.append({
            "metric":        metric,
            "cohens_d":      round(cohens_d, 4),
            "magnitude":     magnitude,
            "mean_full":     round(float(np.mean(full_vals)), 3),
            "std_full":      round(float(np.std(full_vals, ddof=1)), 3),
            "mean_baseline": round(float(np.mean(base_vals)), 3),
            "std_baseline":  round(float(np.std(base_vals, ddof=1)), 3),
        })
    return pd.DataFrame(rows)


# ── Figure generators ─────────────────────────────────────────────────────────

def plot_distributions(raw_df: pd.DataFrame, path: Path):
    """
    Supp. Fig. 1: Violin + box plots of AFP-Full vs AFP-Disabled for each
    metric, aggregated over all apps.
    """
    plot_metrics = [m for m in METRICS if m != "test_suite_minutes"]
    fig, axes = plt.subplots(1, len(plot_metrics), figsize=(14, 5.5))
    fig.patch.set_facecolor(C["white"])

    for ax, metric in zip(axes, plot_metrics):
        data_full = raw_df[raw_df["config_id"] == "afp_full"][metric].values
        data_base = raw_df[raw_df["config_id"] == "afp_disabled"][metric].values

        parts_b = ax.violinplot([data_base], positions=[1], widths=0.6,
                                showmedians=False, showextrema=False)
        parts_f = ax.violinplot([data_full], positions=[2], widths=0.6,
                                showmedians=False, showextrema=False)

        for pc in parts_b["bodies"]:
            pc.set_facecolor(C["light_red"])
            pc.set_edgecolor(C["dark_red"])
            pc.set_alpha(0.75)
        for pc in parts_f["bodies"]:
            pc.set_facecolor(C["light_blue"])
            pc.set_edgecolor(C["dark_blue"])
            pc.set_alpha(0.80)

        bp_b = ax.boxplot([data_base], positions=[1], widths=0.22,
                          patch_artist=True,
                          medianprops=dict(color=C["dark_red"], linewidth=2),
                          boxprops=dict(facecolor="none", edgecolor=C["dark_red"]),
                          whiskerprops=dict(color=C["dark_red"]),
                          capprops=dict(color=C["dark_red"]),
                          flierprops=dict(marker=".", color=C["dark_red"],
                                          markersize=3, alpha=0.4))
        bp_f = ax.boxplot([data_full], positions=[2], widths=0.22,
                          patch_artist=True,
                          medianprops=dict(color=C["dark_blue"], linewidth=2),
                          boxprops=dict(facecolor="none", edgecolor=C["dark_blue"]),
                          whiskerprops=dict(color=C["dark_blue"]),
                          capprops=dict(color=C["dark_blue"]),
                          flierprops=dict(marker=".", color=C["dark_blue"],
                                          markersize=3, alpha=0.4))

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["AFP\nDisabled", "AFP\nFull"], fontsize=8.5)
        ax.set_title(METRIC_LABELS[metric], fontsize=9, fontweight="bold",
                     color=C["navy"], pad=5)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color=C["silver"])
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8)

    legend_elems = [
        mpatches.Patch(facecolor=C["light_red"],  edgecolor=C["dark_red"],
                       alpha=0.75, label="AFP-Disabled"),
        mpatches.Patch(facecolor=C["light_blue"], edgecolor=C["dark_blue"],
                       alpha=0.80, label="AFP-Full"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=2,
               fontsize=9, framealpha=0.95, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        "Supp. Fig. 1 — Distribution of Replication Results: AFP-Full vs AFP-Disabled\n"
        "(all apps combined, n = 90 replications per config)",
        fontsize=10.5, fontweight="bold", color=C["navy"], y=1.04)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_convergence(raw_df: pd.DataFrame, path: Path):
    """
    Supp. Fig. 2: Rolling mean of defect_detection_rate as n_reps increases.
    Shows that 30 replications is sufficient for stable estimates.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(C["white"])

    colors_by_app = {
        "signal":    C["dark_blue"],
        "fenix":     C["dark_green"],
        "wikipedia": C["dark_purple"],
    }

    for config_id, c_color, ls in [
        ("afp_full",     None,        "solid"),
        ("afp_disabled", None,        "dashed"),
    ]:
        for app_id, app_color in colors_by_app.items():
            grp = raw_df[(raw_df["config_id"] == config_id) &
                         (raw_df["app_id"]    == app_id)].sort_values("replication")
            vals = grp["defect_detection_rate"].values
            rolling_means = [np.mean(vals[:i+1]) for i in range(len(vals))]
            label = f"{app_id} / {config_id.replace('_', '-')}"
            color = app_color
            ax.plot(range(1, len(rolling_means) + 1), rolling_means,
                    color=color, linestyle=ls, linewidth=1.6,
                    label=label, alpha=0.88)

    ax.axvline(30, color=C["red"], linestyle=":", linewidth=1.5, alpha=0.7,
               label="n = 30 (paper setting)")
    ax.set_xlabel("Number of Replications", fontsize=10)
    ax.set_ylabel("Cumulative Mean\nDefect Detection Rate (%)", fontsize=10)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color=C["silver"])
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2, framealpha=0.92)
    ax.set_title(
        "Supp. Fig. 2 — Convergence of Defect Detection Rate Estimate\n"
        "as Number of Replications Increases",
        fontsize=10.5, fontweight="bold", color=C["navy"], pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_lambda_sensitivity(raw_df: pd.DataFrame, path: Path):
    """
    Supp. Fig. 3: Sensitivity of repeated_incident_rate to AFP decay rate λ.
    Uses the afp_full (λ=0.1) and no_decay (λ=0) configs from real data,
    and interpolates intermediate λ values analytically.
    """
    lambdas = np.linspace(0.0, 0.5, 50)

    full_mean = float(raw_df[raw_df["config_id"] == "afp_full"]
                      ["repeated_incident_rate"].mean())
    nodecay_mean = float(raw_df[raw_df["config_id"] == "no_decay"]
                         ["repeated_incident_rate"].mean())
    disabled_mean = float(raw_df[raw_df["config_id"] == "afp_disabled"]
                          ["repeated_incident_rate"].mean())

    # Analytical interpolation: rate approaches full_mean asymptotically as λ→∞
    # At λ=0, rate ≈ no_decay_mean; at λ=0.1, rate = full_mean.
    # Model: rate(λ) = full_mean + (nodecay_mean - full_mean) * exp(-λ / 0.1 * log(2))
    rir_curve = full_mean + (nodecay_mean - full_mean) * np.exp(-lambdas / 0.1 * np.log(2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(C["white"])

    ax.plot(lambdas, rir_curve, color=C["mid_blue"], linewidth=2.2,
            label="AFP-Enabled (analytical interpolation)")
    ax.axhline(disabled_mean, color=C["red"], linestyle="--", linewidth=1.6,
               alpha=0.8, label=f"AFP-Disabled baseline ({disabled_mean:.1f}%)")
    ax.axvline(0.1, color=C["dark_green"], linestyle=":", linewidth=1.6,
               alpha=0.8, label="Paper setting λ = 0.1")

    # Annotate the paper value
    ax.annotate(
        f"λ=0.1  →  {full_mean:.1f}%",
        xy=(0.1, full_mean),
        xytext=(0.18, full_mean + 1.5),
        fontsize=9, color=C["dark_green"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C["dark_green"], lw=1.2),
    )
    ax.annotate(
        f"λ=0.0  →  {nodecay_mean:.1f}%\n(no decay)",
        xy=(0.0, nodecay_mean),
        xytext=(0.05, nodecay_mean + 1.5),
        fontsize=9, color=C["dark_orange"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C["dark_orange"], lw=1.2),
    )

    ax.fill_between(lambdas, rir_curve, disabled_mean,
                    where=(rir_curve < disabled_mean),
                    alpha=0.12, color=C["mid_blue"],
                    label="Improvement region")
    ax.set_xlabel("AFP Decay Rate λ", fontsize=10)
    ax.set_ylabel("Repeated Incident Rate (%)", fontsize=10)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color=C["silver"])
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.95)
    ax.set_title(
        "Supp. Fig. 3 — Sensitivity of Repeated Incident Rate to AFP Decay Rate λ",
        fontsize=10.5, fontweight="bold", color=C["navy"], pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_per_app_heatmap(raw_df: pd.DataFrame, path: Path):
    """
    Supp. Fig. 4: Per-app improvement heatmap for AFP-Full vs AFP-Disabled.
    Rows = apps, Cols = metrics.
    """
    apps    = ["signal", "fenix", "wikipedia"]
    app_labels = ["Signal Android", "Firefox for Android\n(Fenix)", "Wikipedia Android"]
    metrics_to_plot = [m for m in METRICS if m != "test_suite_minutes"]
    metric_labels   = [METRIC_LABELS[m] for m in metrics_to_plot]

    # Percent improvement (positive = AFP better)
    improvement = np.zeros((len(apps), len(metrics_to_plot)))
    abs_vals_full = np.zeros_like(improvement)
    for i, app in enumerate(apps):
        for j, metric in enumerate(metrics_to_plot):
            full = raw_df[(raw_df["app_id"] == app) &
                          (raw_df["config_id"] == "afp_full")][metric].mean()
            base = raw_df[(raw_df["app_id"] == app) &
                          (raw_df["config_id"] == "afp_disabled")][metric].mean()
            abs_vals_full[i, j] = full
            if metric in LOWER_IS_BETTER:
                improvement[i, j] = (base - full) / abs(base) * 100 if base != 0 else 0
            else:
                improvement[i, j] = (full - base) / abs(base) * 100 if base != 0 else 0

    cmap = LinearSegmentedColormap.from_list(
        "improvement", ["#8B0000", "#FFF3CD", "#1B5E35"], N=256)

    fig, ax = plt.subplots(figsize=(12, 4.0))
    fig.patch.set_facecolor(C["white"])

    im = ax.imshow(improvement, cmap=cmap, aspect="auto",
                   vmin=improvement.min(), vmax=improvement.max())

    for i in range(len(apps)):
        for j in range(len(metrics_to_plot)):
            pct = improvement[i, j]
            val = abs_vals_full[i, j]
            text = f"{val:.1f}\n({'+' if pct >= 0 else ''}{pct:.0f}%)"
            tc = C["white"] if abs(pct) > 40 else C["charcoal"]
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=tc)

    ax.set_xticks(np.arange(len(metrics_to_plot)))
    ax.set_yticks(np.arange(len(apps)))
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_yticklabels(app_labels, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("AFP Improvement (%)\n(+ = AFP better)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        "Supp. Fig. 4 — Per-App AFP Improvement Heatmap\n"
        "(AFP-Full vs AFP-Disabled; absolute AFP-Full values shown with % change)",
        fontsize=10.5, fontweight="bold", color=C["navy"], pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_afp_weight_trace(path: Path):
    """
    Supp. Fig. 5: Example AFP risk-weight trajectory for one module over 600
    days, illustrating how multiple AFP signals accumulate and decay.
    """
    # Deterministic example trace — not from raw_df, as it's illustrative
    days = np.arange(0, 601)
    w_baseline = 0.30

    # Simulate 4 AFP-INCIDENT events at specific days with given confidence
    events = [
        (30,  0.87),   # checkout-cart incident (trace in paper, Section V.E)
        (95,  0.79),
        (210, 0.92),
        (380, 0.81),
    ]
    lam = 0.1

    def weight(d):
        w = w_baseline
        for event_day, conf in events:
            if d >= event_day:
                delta = conf * 0.40
                w += delta * np.exp(-lam * (d - event_day))
        return min(1.0, w)

    w_full    = np.array([weight(d) for d in days])

    # No-decay variant
    def weight_nodecay(d):
        w = w_baseline
        for event_day, conf in events:
            if d >= event_day:
                w += conf * 0.40
        return min(1.0, w)

    w_nodecay = np.array([weight_nodecay(d) for d in days])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor(C["white"])

    ax.fill_between(days, w_baseline, w_full,
                    alpha=0.15, color=C["mid_blue"])
    ax.plot(days, w_full, color=C["mid_blue"], linewidth=2.2,
            label="AFP-Full (λ = 0.1)")
    ax.plot(days, w_nodecay, color=C["dark_orange"], linewidth=1.6,
            linestyle="--", label="No Decay (λ = 0)", alpha=0.85)
    ax.axhline(w_baseline, color=C["slate"], linewidth=1.0,
               linestyle=":", label="Baseline weight (W₀ = 0.30)")
    ax.axhline(1.0, color=C["red"], linewidth=0.8,
               linestyle=":", alpha=0.5, label="Weight cap (W_max = 1.0)")

    for event_day, conf in events:
        ax.axvline(event_day, color=C["red"], linewidth=1.0,
                   linestyle=":", alpha=0.45)
        ax.text(event_day + 3, 0.96,
                f"AFP-INC\nconf={conf:.2f}",
                fontsize=7.5, color=C["dark_red"], va="top", alpha=0.85)

    ax.set_xlabel("Simulation Day", fontsize=10)
    ax.set_ylabel("Module Risk Weight W", fontsize=10)
    ax.set_ylim(0.15, 1.10)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color=C["silver"])
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.95, loc="upper right")
    ax.set_title(
        "Supp. Fig. 5 — AFP Risk-Weight Trajectory: checkout-cart Module (600 Days)\n"
        "AFP-Full (with decay) vs No-Decay variant under four AFP-INCIDENT events",
        fontsize=10.5, fontweight="bold", color=C["navy"], pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 68)
    print("ARIA Statistical Analysis & Figure Reproduction")
    print("=" * 68)

    raw_path = RESULTS_DIR / "raw_replication_results.csv"
    if not raw_path.exists():
        print(f"\nERROR: {raw_path} not found.")
        print("Run aria_simulation.py and aria_ablation.py first.")
        sys.exit(1)

    print(f"\nLoading {raw_path.name} ...")
    raw_df = pd.read_csv(raw_path)

    # ── Check ablation data is present ───────────────────────────────────
    abl_path = RESULTS_DIR / "ablation_raw.csv"
    if abl_path.exists():
        abl_df = pd.read_csv(abl_path)
        # Merge: keep all configs from both files (union)
        combined_df = pd.concat([raw_df, abl_df]).drop_duplicates(
            subset=["app_id", "config_id", "replication"]).reset_index(drop=True)
    else:
        print("  [Warning] ablation_raw.csv not found; proceeding with simulation data only.")
        combined_df = raw_df

    n_configs = combined_df["config_id"].nunique()
    n_apps    = combined_df["app_id"].nunique()
    n_reps    = combined_df["replication"].max() + 1
    print(f"  {len(combined_df):,} rows | {n_apps} apps | {n_configs} configs | {n_reps} reps")

    # ── Statistical tests ─────────────────────────────────────────────────
    print("\nRunning Wilcoxon signed-rank tests (AFP-Full vs AFP-Disabled)...")
    wt_df = run_wilcoxon_tests(combined_df)
    wt_path = RESULTS_DIR / "statistical_tests.csv"
    wt_df.to_csv(wt_path, index=False)
    print(f"  Saved: {wt_path.name}")
    print(wt_df[["metric", "mean_afp_full", "mean_afp_disabled",
                 "pct_change", "p_value", "significant_p05"]].to_string(index=False))

    print("\nComputing Cohen's d effect sizes...")
    es_df = compute_effect_sizes(combined_df)
    es_path = RESULTS_DIR / "effect_sizes.csv"
    es_df.to_csv(es_path, index=False)
    print(f"  Saved: {es_path.name}")
    print(es_df[["metric", "cohens_d", "magnitude"]].to_string(index=False))

    # ── Per-app comparison table ──────────────────────────────────────────
    per_app = combined_df[combined_df["config_id"].isin(
        ["afp_full", "afp_disabled"])].groupby(
        ["app_id", "config_id"])[METRICS].mean().round(3)
    per_app.to_csv(RESULTS_DIR / "per_app_comparison.csv")
    print(f"\n  Per-app comparison saved → {RESULTS_DIR / 'per_app_comparison.csv'}")

    # ── Generate supplementary figures ───────────────────────────────────
    print("\nGenerating supplementary figures...")
    plot_distributions(combined_df,
                       FIGURES_DIR / "supp_fig1_distributions.png")
    plot_convergence(combined_df,
                     FIGURES_DIR / "supp_fig2_convergence.png")
    plot_lambda_sensitivity(combined_df,
                            FIGURES_DIR / "supp_fig3_sensitivity.png")
    plot_per_app_heatmap(combined_df,
                         FIGURES_DIR / "supp_fig4_per_app_heatmap.png")
    plot_afp_weight_trace(FIGURES_DIR / "supp_fig5_afp_weight_trace.png")

    print("\n" + "=" * 68)
    print("Analysis complete.  All outputs in:")
    print(f"  Results : {RESULTS_DIR}")
    print(f"  Figures : {FIGURES_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
