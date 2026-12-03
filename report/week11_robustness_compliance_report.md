# Week 11 — Robustness, Generalization, ECH Neutrality & Privacy Compliance Report

- **Generated (UTC):** `2026-12-03T02:55:26Z` | **Seed:** `42` | **Allow-Missing Mode:** `False`
- **Runtime:** Python `3.13.14`, scikit-learn `1.8.0`, PyTorch `2.14.1+cpu`
- **Overall Gates:** `CR-03 ECH Neutrality = True` | `Privacy/No-L7 Audit = True` | `L7=0`, `IP=0`, `Secrets=0`, `OS-FW=0`

---

## Executive Summary

This report evaluates the Topic 04 metadata-only TLS/SSH threat detection and response pipeline across four required Week 11 axes (Spec Sections 11, 14, 16, 20, 22, 23, 24):
1. **Temporal Generalization & Drift:** Evaluates causal Week 8B full checkpoints on `zeek_lab_metadata_v1.parquet` and Weeks 5–8A checkpoints on `NF-UQ-NIDS-v2` across ordered `early`, `middle`, and `late` temporal buckets.
2. **Cross-Dataset Transfer (`NF-UQ-NIDS-v2 -> Zeek Lab`):** Measures zero-L7, zero-GT-leakage domain shift before and after `zeek_val` threshold re-calibration.
3. **ECH Neutrality (`CR-03`) & Missing-Feature Degradation (`SR-09`):** Verifies `0.00%` FPR increase under `ech_observed=True` across all 4 system layers and compares `100%` L5/L6 masking against the explicit Week 8B `L3/L4-only` fallback regime.
4. **Full Repository Privacy & No-OS-Firewall Audit (`SR-01`, `CR-06`, `SR-06`, `SR-07`):** Audits datasets, `report/*.json` (including Week 11 itself), `src/agent/`, and `src/response/`.

---

## Table 1 — Experiment 1A: Zeek Lab Temporal Generalization & Drift (`zeek_lab_metadata_v1.parquet`)

### 1A-1. Stratified-by-Label Chronological Tertiles (Calibrated Fusion, `thr = 0.5400`)

_Note: Within-class tertile splitting preserves label balance (`n_pos >= 40`, `n_neg = 84` per bucket) at the cost of overlapping wall-clock `ts_epoch` / `window_id` spans (`middle` spans `window_id` 144–882 because positives are absent in the raw middle campaign); see Table 1A-2 for strictly disjoint time windows._

| Bucket | Rows (`pos`/`neg`) | `tls_cert_renewal` | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | FPR `tls_cert_renewal` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `early` | 125 (`41`/`84`) | 16 | 0.9820 | 0.9652 | 0.8817 | 0.7885 | 1.0000 | 13.10% | 0.00% |
| `middle` | 124 (`40`/`84`) | 22 | 0.9970 | 0.9950 | 0.9873 | 1.0000 | 0.9750 | 0.00% | 0.00% |
| `late` | 124 (`40`/`84`) | 7 | 0.9997 | 0.9994 | 0.9877 | 0.9756 | 1.0000 | 1.19% | 0.00% |
| **Drift (`late - early`)** | — | — | 0.0177 | 0.0342 | 0.1059 | 0.1871 | 0.0000 | -11.90% | 0.00% |

### 1A-2. Raw Global Chronological Tertiles (Audit Transparency — Middle Campaign is Benign-Only)

| Bucket | Rows (`pos`/`neg`) | `tls_cert_renewal` | ROC-AUC | PR-AUC | F1 | FPR | FPR `tls_cert_renewal` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `early` | 125 (`45`/`80`) | 15 | 0.9742 | 0.9557 | 0.8911 | 13.75% | 0.00% |
| `middle` | 124 (`0`/`124`) | 30 | N/A (single-class) | N/A (single-class) | N/A (single-class) | 0.00% | 0.00% |
| `late` | 124 (`76`/`48`) | 0 | 0.9984 | 0.9990 | 0.9868 | 2.08% | N/A (single-class) |

---

## Table 2 — Experiment 1B: `NF-UQ-NIDS-v2` Temporal Generalization & Drift

- **Split Evaluated:** `D:\Crypto\DoAn\NF-UQ-NIDS-v2\test\flows_tabular.parquet` (`mode=local_full`, `rows=135108`, `thr=0.4500`)

| `flow_order_id` Tertile | Rows (`pos`/`neg`) | Fusion ROC-AUC | Fusion PR-AUC | Fusion F1 | Fusion FPR | RF ROC-AUC | LSTM ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `early` | 45036 (`31632`/`13404`) | 1.0000 | 1.0000 | 0.9989 | 0.47% | 0.9999 | 0.9784 |
| `middle` | 45036 (`30107`/`14929`) | 1.0000 | 1.0000 | 0.9978 | 0.76% | 0.9999 | 0.9884 |
| `late` | 45036 (`40081`/`4955`) | 0.9998 | 1.0000 | 0.9955 | 0.91% | 0.9989 | 0.9769 |
| **Drift (`late - early`)** | — | -0.0002 | 0.0000 | -0.0034 | 0.44% | — | — |

---

## Table 3 — Experiment 2: Cross-Dataset Generalization (`NF-UQ-NIDS-v2 -> Zeek Lab Test`)

| Mapping Variant | Model | Calibration Regime | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | FPR `tls_cert_renewal` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `overlap_plus_l3l4_derived` | RF (`week5_rf_binary`) | Pre-recalibration (NF-UQ thr) | 0.5000 | 0.5532 | 0.3849 | 0.4899 | 0.3244 | 1.0000 | 100.00% | 100.00% |
| `overlap_plus_l3l4_derived` | RF (`week5_rf_binary`) | Post-recalibration (`zeek_val` F1-opt) | 0.7100 | 0.5532 | 0.3849 | 0.4909 | 0.3253 | 1.0000 | 99.60% | 100.00% |
| `overlap_plus_l3l4_derived` | RF (`week5_rf_binary`) | Post-recalibration (`zeek_val` FPR<=10%) | 0.8550 | 0.5532 | 0.3849 | 0.2484 | 0.5000 | 0.1653 | 7.94% | 0.00% |
| `overlap_plus_l3l4_derived` | IsoForest (`week6`) | Pre-recalibration (NF-UQ thr) | 0.5000 | 0.5316 | 0.3377 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 0.00% |
| `overlap_plus_l3l4_derived` | IsoForest (`week6`) | Post-recalibration (`zeek_val` F1-opt) | 0.1400 | 0.5316 | 0.3377 | 0.5067 | 0.3477 | 0.9339 | 84.13% | 44.44% |
| `overlap_plus_l3l4_derived` | IsoForest (`week6`) | Post-recalibration (`zeek_val` FPR<=10%) | 0.2300 | 0.5316 | 0.3377 | 0.1000 | 0.2051 | 0.0661 | 12.30% | 0.00% |
| `overlap_plus_l3l4_derived` | LSTM (`week7`) | Pre-recalibration (NF-UQ thr) | 0.5000 | 0.4068 | 0.3202 | 0.3812 | 0.2955 | 0.5372 | 61.51% | 100.00% |
| `overlap_plus_l3l4_derived` | LSTM (`week7`) | Post-recalibration (`zeek_val` F1-opt) | 0.5000 | 0.4068 | 0.3202 | 0.3812 | 0.2955 | 0.5372 | 61.51% | 100.00% |
| `overlap_plus_l3l4_derived` | LSTM (`week7`) | Post-recalibration (`zeek_val` FPR<=10%) | 0.9961 | 0.4068 | 0.3202 | 0.2367 | 0.4167 | 0.1653 | 11.11% | 6.67% |
| `overlap_plus_l3l4_derived` | **Fusion (`week8`)** | Pre-recalibration (NF-UQ thr) | 0.4500 | 0.4016 | 0.3158 | 0.4870 | 0.3304 | 0.9256 | 90.08% | 100.00% |
| `overlap_plus_l3l4_derived` | **Fusion (`week8`)** | Post-recalibration (`zeek_val` F1-opt) | 0.4250 | 0.4016 | 0.3158 | 0.4899 | 0.3244 | 1.0000 | 100.00% | 100.00% |
| `overlap_plus_l3l4_derived` | **Fusion (`week8`)** | Post-recalibration (`zeek_val` FPR<=10%) | 0.8100 | 0.4016 | 0.3158 | 0.2469 | 0.4878 | 0.1653 | 8.33% | 0.00% |
| `overlap_only` | RF (`week5_rf_binary`) | Pre-recalibration (NF-UQ thr) | 0.5000 | 0.5251 | 0.3754 | 0.4899 | 0.3244 | 1.0000 | 100.00% | 100.00% |
| `overlap_only` | RF (`week5_rf_binary`) | Post-recalibration (`zeek_val` F1-opt) | 0.7750 | 0.5251 | 0.3754 | 0.5035 | 0.4364 | 0.5950 | 36.90% | 0.00% |
| `overlap_only` | RF (`week5_rf_binary`) | Post-recalibration (`zeek_val` FPR<=10%) | 0.8400 | 0.5251 | 0.3754 | 0.2484 | 0.5000 | 0.1653 | 7.94% | 0.00% |
| `overlap_only` | IsoForest (`week6`) | Pre-recalibration (NF-UQ thr) | 0.5000 | 0.4260 | 0.3083 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 0.00% |
| `overlap_only` | IsoForest (`week6`) | Post-recalibration (`zeek_val` F1-opt) | 0.1300 | 0.4260 | 0.3083 | 0.4899 | 0.3244 | 1.0000 | 100.00% | 100.00% |
| `overlap_only` | IsoForest (`week6`) | Post-recalibration (`zeek_val` FPR<=10%) | 0.2250 | 0.4260 | 0.3083 | 0.0875 | 0.1795 | 0.0579 | 12.70% | 0.00% |
| `overlap_only` | LSTM (`week7`) | Pre-recalibration (NF-UQ thr) | 0.5000 | 0.4074 | 0.3205 | 0.3812 | 0.2955 | 0.5372 | 61.51% | 100.00% |
| `overlap_only` | LSTM (`week7`) | Post-recalibration (`zeek_val` F1-opt) | 0.5000 | 0.4074 | 0.3205 | 0.3812 | 0.2955 | 0.5372 | 61.51% | 100.00% |
| `overlap_only` | LSTM (`week7`) | Post-recalibration (`zeek_val` FPR<=10%) | 0.9953 | 0.4074 | 0.3205 | 0.2367 | 0.4167 | 0.1653 | 11.11% | 6.67% |
| `overlap_only` | **Fusion (`week8`)** | Pre-recalibration (NF-UQ thr) | 0.4500 | 0.3982 | 0.3037 | 0.4948 | 0.3297 | 0.9917 | 96.83% | 100.00% |
| `overlap_only` | **Fusion (`week8`)** | Post-recalibration (`zeek_val` F1-opt) | 0.4600 | 0.3982 | 0.3037 | 0.5033 | 0.3434 | 0.9421 | 86.51% | 100.00% |
| `overlap_only` | **Fusion (`week8`)** | Post-recalibration (`zeek_val` FPR<=10%) | 0.8150 | 0.3982 | 0.3037 | 0.2484 | 0.5000 | 0.1653 | 7.94% | 0.00% |

---

## Table 4 — Experiment 3A: `CR-03` ECH Neutrality Verification (`ech_observed=False` vs `True`)

| Component | Cases / Flows | FPR (`ech=False`) | FPR (`ech=True`) | Delta FPR | Gate Status |
|---|---:|---:|---:|---:|---|
| `ZeekRulesBaseline_l3_l4_only` | 252 | 22.62% | 22.62% | 0.00% | `PASS` |
| `ZeekRulesBaseline_l5_l6_only` | 252 | 15.87% | 15.87% | 0.00% | `PASS` |
| `ZeekRulesBaseline_full_l3_l4_l5_l6` | 252 | 38.49% | 38.49% | 0.00% | `PASS` |
| `RulesBaselineModel` | 252 | 0.00% | 0.00% | 0.00% | `PASS` |
| `ScopePolicyGuard` | 252 | 0.00% | 0.00% | 0.00% | `PASS` |
| `ThreatHuntingAgent` (24 TLS low-signal, Stage 2/4/5) | 7 clusters | 0.00% | 0.00% | 0.00% | `PASS` |
| `ThreatHuntingAgent` (252 real benign, Stage 2/4/5) | 82 clusters | 4.88% | 4.88% | 0.00% | `PASS` |
| `ResponsePlanner` (`R0` + `R2`/`R3` denial) | 2 adv + 7 | 0.00% | 0.00% | 0.00% | `PASS` |

## Table 5 — Experiment 3B: Missing-Feature Degradation & `L3/L4-only` Fallback Comparison

| Regime | Masked Cols | Cell Mask % | Fusion ROC-AUC | Fusion PR-AUC | Fusion F1 | Fusion FPR | FPR `tls_cert_renewal` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_full` | 0 | 0.0% | 0.9948 | 0.9902 | 0.9486 | 4.76% | 0.00% |
| `tls_ech_masked` | 7 | 23.3% | 0.9870 | 0.9759 | 0.8806 | 11.51% | 0.00% |
| `x509_cert_masked` | 8 | 26.7% | 0.9117 | 0.8729 | 0.8035 | 6.35% | 0.00% |
| `ssh_algo_masked` | 9 | 30.0% | 0.9815 | 0.9557 | 0.8856 | 11.90% | 0.00% |
| `random_l5_l6_25pct` | 30 | 25.3% | 0.9608 | 0.9299 | 0.8750 | 9.13% | 0.00% |
| `random_l5_l6_50pct` | 30 | 49.2% | 0.9450 | 0.8788 | 0.8226 | 13.89% | 0.00% |
| `random_l5_l6_100pct` | 30 | 100.0% | 0.8936 | 0.7641 | 0.7647 | 18.65% | 0.00% |
| **`explicit_l3_l4_only_fallback`** | N/A (dedicated L3/L4 model) | 100.0% L5/L6 excluded | **0.9774** | **0.9502** | **0.9213** | **6.35%** | **0.00%** |

---

## Table 6 — Experiment 4: Full Repository Privacy, No-L7 & No-OS-Firewall Audit

| Audit Target | Category | Raw L7 Fields | Raw IP Leaks | Secret Leaks | OS Firewall Cmds | Status |
|---|---|---:|---:|---:|---:|---|
| `zeek_lab_metadata_v1` | Dataset | 0 | 0 | 0 | 0 | `PASS` |
| `nfuq_sample_1500` | Dataset | 0 | 0 | 0 | 0 | `PASS` |
| `week10_response_policy_test_results.json` | Report JSON | 0 | 0 | 0 | 0 | `PASS` |
| `week8_ablation_l34_vs_l56_fusion.json` | Report JSON | 0 | 0 | 0 | 0 | `PASS` |
| `week9_incident_evidence_graphs.json` | Report JSON | 0 | 0 | 0 | 0 | `PASS` |
| `week11_robustness_compliance_report.json` | Report JSON | 0 | 0 | 0 | 0 | `PASS` |
| `src/agent` | Source AST + Probes | 0 | 0 | 0 | 0 | `PASS` |
| `src/response` | Source AST + Probes | 0 | 0 | 0 | 0 | `PASS` |

---

## Honest Limitations & Re-Calibration Recommendations (Sections 16 & 24)

### Honest Limitations
- Zeek Lab `test` raw global chronological tertiles have 0 positive samples in the middle campaign (`ts_epoch` contiguous benign maintenance block including 30 `tls_cert_renewal` flows); therefore, Table 1A-1 reports `stratified_chronological_tertiles` (which preserves label balance across within-class tertiles at the cost of overlapping wall-clock `ts_epoch` / `window_id` spans — e.g. `middle` spans `window_id` 144..882) alongside Table 1A-2 `raw_chronological_tertiles` (which preserves strictly disjoint chronological time partitioning and emits JSON `null` (`None`) for undefined positive-class metrics).
- Cross-dataset transfer (`NF-UQ-NIDS-v2 -> Zeek Lab`) faces genuine covariate and prior shift: 28 of 40 NetFlow L3/L4 features (including TTLs, TCP window sizes, packet-length histograms, and retransmissions) do not exist in Zeek conn logs and fall back to NF-UQ Train medians, while Zeek L5/L6 attacks lack volumetric L3/L4 anomalies.
- Week 8B exported `full_l3_l4_l5_l6` weights only; the explicit `L3/L4-only` fallback regime is reconstructed cleanly from `zeek_*_scores.parquet` (`score_l3_l4`) + `ZeekRulesBaseline('l3_l4_only')` and cross-checked against `report/week8_ablation_l34_vs_l56_fusion.json`.
- `zeek_lab_metadata_v1.parquet` does not contain an `ech_observed` column natively; CR-03 neutrality is therefore tested via paired counterfactual injection (`ech_observed=False` vs `True`) across real benign Zeek flows and all 4 pipeline layers.

### Target-Domain Re-Calibration & Operational Recommendations
- Per Section 10 & Section 16, never deploy source-domain NF-UQ fusion thresholds (`0.45`) onto a target Zeek environment without target-domain validation calibration (`zeek_val`) and separate response-policy validation.
- Per Section 24, maintain dual model regimes: use `full_l3_l4_l5_l6` when TLS/X.509/SSH metadata is available, and route flows with 100% masked/unavailable L5/L6 metadata to an explicit `L3/L4-only` fallback model rather than feeding all-NaN L5/L6 vectors into the full-regime model.
- Preserve human-in-the-loop approval (`SR-07`), deny-by-default tier boundaries (`SR-06`), and continuous `FPR_on_tls_cert_renewal` (`CR-02`) monitoring across temporal drift windows.
