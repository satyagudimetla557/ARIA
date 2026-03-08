#!/usr/bin/env python3
"""
aria_ablation.py
================
ARIA Supplementary Material – Ablation Study Runner

Runs the simulation engine (aria_simulation.py) across all five AFP
configurations defined in seed_data/afp_configs.csv and writes per-config
and per-app-per-config summary tables.

Usage
-----
    python aria_ablation.py                 # run all apps × all 5 configs
    python aria_ablation.py --reps 30       # override replication count
    python aria_ablation.py --seed 0

Output (in results/)
--------------------
  ablation_raw.csv              – raw replication data for all ablated configs
  ablation_summary_per_app.csv  – per-app mean ± 95% CI for each config
  ablation_summary_agg.csv      – aggregated (all-app) mean ± 95% CI (TABLE VI in paper)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ── Import simulation engine ──────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from aria_simulation import (
    load_app_profiles,
    load_afp_configs,
    run_simulation,
    summarise,
    aggregate_over_apps,
    METRICS,
    RESULTS_DIR,
)

# Configuration IDs to include in the ablation
ABLATION_CONFIGS = [
    "afp_full",
    "no_decay",
    "no_threshold",
    "no_audit",
    "afp_disabled",
]


def compute_relative_improvement(agg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute normalized improvement score (0 = baseline, 1 = best) for each
    metric × config combination, as used in Figure 8 of the paper.

    For metrics where higher is better (defect_detection_rate, governance_score):
        score = (val - baseline) / (best - baseline)

    For metrics where lower is better (repeated_incident_rate,
    stale_artifact_incidents, mttr_minutes):
        score = (baseline - val) / (baseline - best)
    """
    higher_is_better = {"defect_detection_rate", "governance_score",
                        "test_suite_minutes"}   # overhead — neutral, not used in norm
    lower_is_better  = {"repeated_incident_rate", "stale_artifact_incidents",
                        "mttr_minutes"}

    baseline_row = agg_df[agg_df["config_id"] == "afp_disabled"].iloc[0]
    rows = []
    for _, row in agg_df.iterrows():
        new_row = {"config_id": row["config_id"]}
        for metric in METRICS:
            mean_col = f"{metric}_mean"
            val      = row[metric + "_mean"]
            baseline = baseline_row[metric + "_mean"]
            if metric in higher_is_better:
                best = agg_df[mean_col].max()
                denom = best - baseline
                score = (val - baseline) / denom if denom != 0 else 0.0
            elif metric in lower_is_better:
                best  = agg_df[mean_col].min()
                denom = baseline - best
                score = (baseline - val) / denom if denom != 0 else 0.0
            else:
                score = 0.0
            new_row[f"{metric}_norm_score"] = round(float(np.clip(score, 0, 1)), 4)
        rows.append(new_row)
    return pd.DataFrame(rows)


def print_ablation_table(agg_df: pd.DataFrame):
    """Print the core ablation table to stdout (matches TABLE VI in the paper)."""
    print("\n── Ablation Study: Aggregated Results (TABLE VI equivalent) ─────────")
    print(f"{'Config':<28} {'DDR%':>7} {'RIR%':>7} {'SAI':>7} {'MTTR':>7} {'Gov':>7}")
    print("─" * 68)
    order = ["afp_full", "no_decay", "no_threshold", "no_audit", "afp_disabled"]
    for cid in order:
        row = agg_df[agg_df["config_id"] == cid]
        if row.empty:
            continue
        r = row.iloc[0]
        print(f"{cid:<28} "
              f"{r['defect_detection_rate_mean']:>7.1f} "
              f"{r['repeated_incident_rate_mean']:>7.1f} "
              f"{r['stale_artifact_incidents_mean']:>7.2f} "
              f"{r['mttr_minutes_mean']:>7.1f} "
              f"{r['governance_score_mean']:>7.2f}")
    print("─" * 68)
    print("DDR = Defect Detection Rate (%) | RIR = Repeated Incident Rate (%)")
    print("SAI = Stale-Artifact Incidents per 100 deploys | MTTR in minutes")
    print("Gov = Governance Score (0–10)")


def main():
    parser = argparse.ArgumentParser(description="ARIA Ablation Study Runner")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 68)
    print("ARIA Ablation Study — Supplementary Material")
    print("Paper: ARIA: Agentic Release Intelligence Architecture")
    print("=" * 68)

    apps    = load_app_profiles()
    configs = load_afp_configs()
    configs = [c for c in configs if c.config_id in ABLATION_CONFIGS]

    print(f"\nConfigs : {[c.config_id for c in configs]}")
    print(f"Apps    : {[a.app_id for a in apps]}")
    print(f"Reps    : {args.reps}\n")

    print("Running ablation simulation...")
    raw_df = run_simulation(apps, configs, args.reps, args.seed)

    raw_path = RESULTS_DIR / "ablation_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    print(f"\nAblation raw results  → {raw_path}")

    per_app_df = summarise(raw_df)
    per_app_path = RESULTS_DIR / "ablation_summary_per_app.csv"
    per_app_df.to_csv(per_app_path, index=False)
    print(f"Per-app summary       → {per_app_path}")

    agg_df = aggregate_over_apps(raw_df)
    agg_path = RESULTS_DIR / "ablation_summary_agg.csv"
    agg_df.to_csv(agg_path, index=False)
    print(f"Aggregated summary    → {agg_path}")

    norm_df = compute_relative_improvement(agg_df)
    norm_path = RESULTS_DIR / "ablation_normalized_scores.csv"
    norm_df.to_csv(norm_path, index=False)
    print(f"Normalized scores     → {norm_path}")

    print_ablation_table(agg_df)
    print("\nAblation study complete.")


if __name__ == "__main__":
    main()
