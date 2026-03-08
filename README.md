# ARIA Simulation — Supplementary Material

**Paper:** ARIA: An Agentic Release Intelligence Architecture for Autonomous End-to-End Mobile DevOps — From Build Prediction to Incident Resolution

**Authors:** Satyanarayana Gudimetla · Suresh Gangula · Chandrakanth Challa

---

## Overview

This supplementary package contains the full simulation code, seed data, and
analysis scripts used to produce all quantitative results reported in
**Section VI-D (Empirical Simulation Study)** and **Section VI-E (Ablation Study)**
of the paper.  Running the three scripts in order reproduces every table and
figure in those sections.

---

## Directory Structure

```
supplementary/
│
├── aria_simulation.py        # Core simulation engine (Section VI-D)
├── aria_ablation.py          # Ablation study runner (Section VI-E)
├── aria_analysis.py          # Statistical analysis + supplementary figures
│
├── seed_data/
│   ├── app_profiles.csv      # Open-source app parameters (Table VII)
│   └── afp_configs.csv       # AFP variant configurations (Table VI)
│
├── results/                  # Generated outputs (created on first run)
│   ├── raw_replication_results.csv
│   ├── summary_statistics.csv
│   ├── aggregated_stats.csv
│   ├── ablation_raw.csv
│   ├── ablation_summary_per_app.csv
│   ├── ablation_summary_agg.csv
│   ├── ablation_normalized_scores.csv
│   ├── statistical_tests.csv
│   ├── effect_sizes.csv
│   └── per_app_comparison.csv
│
└── figures/                  # Supplementary figures (created on first run)
    ├── supp_fig1_distributions.png
    ├── supp_fig2_convergence.png
    ├── supp_fig3_sensitivity.png
    ├── supp_fig4_per_app_heatmap.png
    └── supp_fig5_afp_weight_trace.png
```

---

## Requirements

Python 3.9+ with:
```
numpy>=1.24
pandas>=2.0
scipy>=1.11
matplotlib>=3.7
```

Install with:
```bash
pip install numpy pandas scipy matplotlib
```

---

## Reproduction Steps

### Step 1 — Run the main simulation

```bash
cd supplementary/
python aria_simulation.py
```

Runs 30 replications × 3 apps × 2 configs (AFP-Full and AFP-Disabled) = **180
simulation runs** of 600 days each.  Expected runtime: ~2–5 min on a modern
laptop.

**Outputs:**
- `results/raw_replication_results.csv` — one row per replication
- `results/summary_statistics.csv` — per-app, per-config means + 95% CIs
- `results/aggregated_stats.csv` — all-app aggregate (reproduces **Table V**)

### Step 2 — Run the ablation study

```bash
python aria_ablation.py
```

Runs 30 replications × 3 apps × 5 AFP configs = **450 simulation runs**.
Expected runtime: ~5–12 min.

**Outputs:**
- `results/ablation_raw.csv`
- `results/ablation_summary_per_app.csv`
- `results/ablation_summary_agg.csv` — reproduces **Table VI**
- `results/ablation_normalized_scores.csv` — normalized scores used in Fig. 8

### Step 3 — Run statistical analysis and generate figures

```bash
python aria_analysis.py
```

**Outputs:**
- `results/statistical_tests.csv` — Wilcoxon signed-rank p-values
- `results/effect_sizes.csv` — Cohen's d with magnitude classification
- `results/per_app_comparison.csv` — per-app AFP-Full vs AFP-Disabled table
- `figures/supp_fig1_distributions.png` — violin + box distribution plots
- `figures/supp_fig2_convergence.png` — replication convergence analysis
- `figures/supp_fig3_sensitivity.png` — λ sensitivity curve
- `figures/supp_fig4_per_app_heatmap.png` — per-app improvement heatmap
- `figures/supp_fig5_afp_weight_trace.png` — AFP weight trajectory trace

---

## Reproducing Specific Paper Values

| Paper Value | Where to find it | CSV column |
|---|---|---|
| Defect Detection Rate: 83.7% (AFP-Full) | `aggregated_stats.csv` | `defect_detection_rate_mean` where `config_id=afp_full` |
| Repeated Incident Rate: 4.1% (AFP-Full) | `aggregated_stats.csv` | `repeated_incident_rate_mean` where `config_id=afp_full` |
| Stale-Artifact Incidents: 0.7 (AFP-Full) | `aggregated_stats.csv` | `stale_artifact_incidents_mean` |
| MTTR: 29.3 min (AFP-Full) | `aggregated_stats.csv` | `mttr_minutes_mean` |
| Test Overhead: 107.1 min (AFP-Full) | `aggregated_stats.csv` | `test_suite_minutes_mean` |
| 95% CI for DDR: [81.1, 86.3] | `aggregated_stats.csv` | `defect_detection_rate_ci95` |
| Ablation — No Decay RIR: 9.8% | `ablation_summary_agg.csv` | config `no_decay` |
| Ablation — No Audit Gov: 4.1 | `ablation_summary_agg.csv` | config `no_audit` |
| Fenix DDR: 85.2% | `per_app_comparison.csv` | app `fenix`, config `afp_full` |
| Signal RIR: 4.8% | `per_app_comparison.csv` | app `signal`, config `afp_full` |

---

## Design Decisions and Parameters

### AFP Update Rule (Section V.C)
```
Δw = causal_confidence × AFP_ALPHA   (AFP_ALPHA = 0.40)
W_new = min(W_max, W_old + Δw)       (W_max = 1.0)
```

### Exponential Decay (Section V.C)
```
W(d) = W_baseline + Σ_k [ Δw_k × exp(−λ × (d − d_k)) ]
λ = 0.1  →  half-life ≈ 6.9 days
```

### Defect Detection Probability
```
P(detect | W) = 0.30 + (W − 0.30) × (0.65 / 0.70)
              = linear interpolation from P=0.30 at W=0.30 to P=0.95 at W=1.0
```

### MTTR Reduction from AFP Context
```
reduction = max(0, (W − 0.30) / 0.70) × 0.45
MTTR_effective = MTTR_base × (1 − reduction)    [capped at minimum 5 min]
```

### Governance Score Components (max 10)
| Component | Max | Description |
|---|---|---|
| Audit completeness | 3 | Fraction of AFP actions logged |
| Signal precision | 3 | 1 − (rejected / total) AFP signals |
| Human-oversight compliance | 2 | Fraction of Level-4 actions flagged for human review |
| Decay effectiveness | 2 | Penalized when λ=0 (accumulation risk) |

---

## Seed and Reproducibility

The simulation is fully deterministic given the same `--seed` argument.
Each (app_index, config_index, replication) triple maps to a unique integer seed:

```python
seed = base_seed + app_index × 10_000 + config_index × 1_000 + replication
```

Default base seed: **42**.  All results in the paper use `--seed 42`.

To verify:
```bash
python aria_simulation.py --seed 42 --reps 30
```
The `aggregated_stats.csv` should match the values in Table V of the paper
within ±0.5 percentage points (minor deviations may occur across NumPy
versions due to floating-point differences in `default_rng`).

---

## Open-Source App Profiles

Parameters are derived from public GitHub repositories as of Q1 2025.
No proprietary data was used.

| App | Repository | Accessed |
|---|---|---|
| Signal Android | github.com/signalapp/Signal-Android | Q1 2025 |
| Firefox for Android (Fenix) | github.com/mozilla-mobile/fenix | Q1 2025 |
| Wikipedia Android | github.com/wikimedia/apps-android-wikipedia | Q1 2025 |

Gradle module counts: obtained from `settings.gradle` files.
CI failure rates: estimated from public GitHub Actions workflow run summaries.
Deployment cadence: inferred from public release tags and changelog history.
Known failure patterns: classified from public issue tracker labels
(`stale-dependency`, `regression`, `crash`, etc.).

---

## License

This supplementary code is released under the **Apache License 2.0**.
See the main paper for citation information.

---

*Generated as supplementary material for the ARIA paper submission.*
