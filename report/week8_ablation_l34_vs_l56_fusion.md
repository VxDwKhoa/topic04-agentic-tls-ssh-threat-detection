# Week 8B — Ablation Study (`L3/L4` vs `L5/L6` vs `Fusion`) & Metadata Robustness Report

- **Generated (UTC):** `2026-12-02T23:55:34Z` | **Seed:** `42`
- **Dataset:** `zeek_lab_metadata_v1.parquet` (`2847` rows: `train=2072`, `val=402`, `test=373`)
- **Split Strategy:** Stratified Campaign Temporal + src_host_token Holdout (0% src_host_token overlap)
- **Saved Fusion Checkpoint:** `D:\Crypto\DoAn\Notebook\Checkpoint\week8b\zeek_calibrated_fusion.joblib`

---

## Table 1 — Overall Test Performance (`L3/L4-only` vs `L5/L6-only` vs `L3/L4 + L5/L6 Fusion`)

| Feature Regime | Model | Test ROC-AUC | Test PR-AUC | Test F1 | Test Precision | Test Recall | Test FPR | FPR `tls_cert_renewal` (CR-02) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1. L3/L4-only (19 feats) | Rules Baseline | 0.4753 | 0.3598 | 0.1929 | 0.2500 | 0.1570 | 22.62% | 33.33% |
|  | Random Forest (Kaggle) | 0.9807 | 0.9550 | 0.9143 | 0.9032 | 0.9256 | 4.76% | 0.00% |
|  | Isolation Forest (Benign-only, Kaggle) | 0.8244 | 0.6687 | 0.3396 | 0.7105 | 0.2231 | 4.37% | 0.00% |
|  | PyTorch LSTM (Causal, Kaggle) | 0.9773 | 0.9498 | 0.9255 | 0.8806 | 0.9752 | 6.35% | 0.00% |
|  | **Calibrated Fusion** | **0.9774** | **0.9502** | **0.9213** | **0.8797** | **0.9669** | **6.35%** | **0.00%** |
| 2. L5/L6-only (25 feats) | Rules Baseline | 0.7693 | 0.6441 | 0.6749 | 0.6721 | 0.6777 | 15.87% | 0.00% |
|  | Random Forest (Kaggle) | 0.9663 | 0.9287 | 0.8561 | 0.7902 | 0.9339 | 11.90% | 0.00% |
|  | Isolation Forest (Benign-only, Kaggle) | 0.7844 | 0.5473 | 0.3394 | 0.6364 | 0.2314 | 6.35% | 0.00% |
|  | PyTorch LSTM (Causal, Kaggle) | 0.9836 | 0.9692 | 0.8988 | 0.8810 | 0.9174 | 5.95% | 0.00% |
|  | **Calibrated Fusion** | **0.9827** | **0.9690** | **0.9032** | **0.8819** | **0.9256** | **5.95%** | **0.00%** |
| 3. Full L3/L4 + L5/L6 (44 feats) | Rules Baseline | 0.7129 | 0.6159 | 0.5919 | 0.6471 | 0.5455 | 14.29% | 0.00% |
|  | Random Forest (Kaggle) | 0.9881 | 0.9738 | 0.9398 | 0.9141 | 0.9669 | 4.37% | 0.00% |
|  | Isolation Forest (Benign-only, Kaggle) | 0.8300 | 0.6370 | 0.2840 | 0.5610 | 0.1901 | 7.14% | 0.00% |
|  | PyTorch LSTM (Causal, Kaggle) | 0.9947 | 0.9891 | 0.9412 | 0.8955 | 0.9917 | 5.56% | 0.00% |
|  | **Calibrated Fusion** | **0.9948** | **0.9902** | **0.9486** | **0.9091** | **0.9917** | **4.76%** | **0.00%** |

### Calibrated Fusion Weights (Optimized Strictly on Validation Split)

| Feature Regime | `w_rule` | `w_classifier` (RF) | `w_anomaly` (IF) | `w_sequence` (LSTM) | Calibrated Threshold | Val F1 | Val FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `l3_l4_only` | 0.0500 | 0.0000 | 0.0500 | 0.9000 | 0.5800 | 0.9386 | 5.56% |
| `l5_l6_only` | 0.0500 | 0.0000 | 0.0500 | 0.9000 | 0.4300 | 0.9446 | 4.07% |
| `full_l3_l4_l5_l6` | 0.0500 | 0.0000 | 0.0500 | 0.9000 | 0.5400 | 0.9668 | 2.96% |

---

## Table 2 — Per-Layer Recall Breakdown (`attack_layers`) for Calibrated Fusion

| Attack Layer (`attack_layers`) | Fusion `L3/L4-only` | Fusion `L5/L6-only` | Fusion `Full L3/L4 + L5/L6` |
|---|---:|---:|---:|
| `L3/L4` | 100.00% | 100.00% | **100.00%** |
| `L3/L4|L5/L6` | 91.67% | 81.25% | **97.92%** |
| `L5/L6` | 100.00% | 100.00% | **100.00%** |

## Table 3 — Per-Scenario Attack Recall (`attack_label`) for Calibrated Fusion

| Attack Label | Fusion `L3/L4-only` | Fusion `L5/L6-only` | Fusion `Full L3/L4 + L5/L6` |
|---|---:|---:|---:|
| `aitm_fixture` | 100.00% | 100.00% | **100.00%** |
| `cert_identity_anomaly` | 100.00% | 100.00% | **100.00%** |
| `encrypted_beacon` | 100.00% | 80.00% | **100.00%** |
| `scan/dos_context` | 100.00% | 100.00% | **100.00%** |
| `ssh_bruteforce_behavior` | 100.00% | 86.67% | **100.00%** |
| `ssh_crypto_policy_violation` | 100.00% | 100.00% | **100.00%** |
| `ssh_new_path` | 77.78% | 77.78% | **94.44%** |
| `tls_policy_violation` | 100.00% | 100.00% | **100.00%** |

---

## Table 4 — Fingerprint, Crypto & Missing-Metadata Robustness (Reloaded Kaggle Full Checkpoints)

| Perturbation Scenario | Masked Columns | Fusion Test ROC-AUC | Fusion Test PR-AUC | Fusion Test F1 | Fusion Test FPR | FPR `tls_cert_renewal` |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_full` (Unperturbed full L3/L4 + L5/L6 Test split) | 0 | 0.9948 | 0.9902 | 0.9486 | 4.76% | 0.00% |
| `tls_ech_masked` (Simulated TLS 1.3/ECH reduction (mask TLS version/cipher/curve/resumption)) | 7 | 0.9870 | 0.9759 | 0.8806 | 11.51% | 0.00% |
| `x509_cert_masked` (Mask all X.509 certificate metadata fields) | 8 | 0.9117 | 0.8729 | 0.8035 | 6.35% | 0.00% |
| `ssh_algo_masked` (Mask SSH KEX/cipher/MAC/host-key algorithm fields (CR-04/CR-05)) | 8 | 0.9820 | 0.9570 | 0.8856 | 11.90% | 0.00% |
| `all_l5_l6_masked` (Mask ALL L5/L6 metadata (worst-case fallback to L3/L4)) | 25 | 0.9017 | 0.7779 | 0.7744 | 16.67% | 0.00% |
