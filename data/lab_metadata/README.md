# Zeek Lab Metadata Dataset (`zeek_lab_metadata_v1`) — Weeks 3–4 Pipeline

Documentation for the packaged Zeek Lab metadata dataset, privacy audit, canonical Topic 04 schema mapping, and leak-free Temporal + Host Holdout split under **Topic 04 (NT219 / NT2205)**.

> **Sensor Configuration Status (`sensors/local.zeek`):** `sensors/local.zeek` is **pending teammate handoff** (`sensors/` currently contains only `.gitkeep`). No sensor capture configuration has been fabricated in this repository; once the teammate provides `local.zeek`, it will be placed in `sensors/local.zeek`.

---

## 1. Dataset Provenance & Raw Log / Join Integrity Audit

All 5 raw source artifacts were copied unmodified from `D:\Crypto\dataset\dataset\` into the Section 22 repository layout and verified byte-for-byte via SHA-256:

| Artifact | Repo Path | Size (bytes) | Records | SHA-256 |
|---|---|---:|---:|---|
| `conn.json` | `data/lab_metadata/conn.json` | 767,907 | 2,848 | `4bfe94824444d0f38f892a88ef9dc2f31b855f696c3b2e836fbdd7a190ab395b` |
| `ssl.json` | `data/lab_metadata/ssl.json` | 391,709 | 1,669 | `54406e20e36feb0135d5e4310bf209b0d5462ca0e706c29437b763acbf798650` |
| `x509.json` | `data/lab_metadata/x509.json` | 128,059 | 480 | `7719cceffc21dd749f1d4004d695bf78265c7b1ef12444f9be56dcca71c0610c` |
| `ssh.json` | `data/lab_metadata/ssh.json` | 179,731 | 873 | `3317fd592eea1d94d614ca6ab08bfe5e1c555b3ddbd450a89ac1700286736762` |
| `scenario_manifest.csv` | `data/manifests/scenario_manifest.csv` | 1,382,012 | 2,847 (× 54 cols) | `9e9539a6a5f511d437297d0fbb9a913942eb1f8a403d2abae5f6cca5ff130ea2` |

### Join & Reconciliation Audit Findings (`src/features/zeek_lab_loader.py`)
- **Format:** All 4 Zeek `.json` logs are JSON arrays (`[...]`), parsed cleanly with JSONL fallback support (`0` parse errors).
- **Unmatched `conn.json` exclusion:** Exactly 1 `conn.json` record (`uid = "CIAEAg3uSqYunWHm3h"`, `conn_state = "RSTOS0"`, `orig_bytes = 0`, `resp_bytes = 0`, absent from `ssl.json`, `ssh.json`, and `scenario_manifest.csv`) has no ground-truth label row. It is logged in `data/lab_metadata/privacy_audit_zeek_lab.json` (`raw_log_and_join_audit.unmatched_conn_details`) and excluded from `zeek_lab_metadata_v1.parquet`, yielding **2,847** matched labeled flows.
- **Missing `conn.json` `proto` (400 rows):** Episodes 1–20 in `conn.json` omit `proto`, which is reconciled 100% from `scenario_manifest.csv` (`proto_name = "tcp"`, numeric `proto = 6`).
- **X.509 Certificate Join (`ssl.cert_chain_fps -> x509.fingerprint`):** Among 1,669 `ssl.json` sessions, 660 have empty `cert_chain_fps=[]` (resumed/no-cert sessions matching `cert_observed=0`), 680 have chain length 1, and 329 have chain length 2. All 480 unique referenced fingerprints match `x509.json` 100% (`0` missing, `0` unused).
- **SSH Aborted Handshake Edge Case (1 row):** Manifest row `session_id = "CZy8vA2uXK5nReHwhj"` (`security_proto = "ssh"`, `attack_label = "ssh_bruteforce_behavior"`, `conn_state = "RSTOS0"`) has no completed SSH handshake in `ssh.json` and is preserved with `ssh_metadata_available = 0` and null SSH algorithm fields.
- **Cross-File Consistency:** `0` field mismatches across overlapping `conn`/`ssl`/`x509`/`ssh` vs `scenario_manifest.csv` fields.

---

## 2. Label & `attack_layers` Breakdown (2,847 Labeled Flows)

Total labeled rows: **2,847** (**1,837** `benign` + **1,010** attack/misconfiguration across 8 labels).

| `attack_label` | `label` | Count | `attack_family` | `attack_layers` | `attack_mapping_candidate` | `attack_mapping_status` |
|---|---|---:|---|---|---|---|
| `benign` | `0` | 1,837 | `benign` | *(empty)* | *(empty)* | `not_applicable` |
| `ssh_bruteforce_behavior` | `1` | 221 | `ssh_connection_churn` | `L3/L4|L5/L6` | `T1110` | `candidate_only` |
| `scan/dos_context` | `1` | 152 | `tcp_connection_burst` | `L3/L4` | *(empty)* | `insufficient_evidence` |
| `ssh_new_path` | `1` | 119 | `ssh_new_administrative_path` | `L3/L4|L5/L6` | `T1021.004` | `candidate_only` |
| `aitm_fixture` | `1` | 114 | `intermediary_routing` | `L5/L6` | `T1557` | `candidate_only` |
| `ssh_crypto_policy_violation` | `1` | 104 | `crypto_policy` | `L5/L6` | *(empty)* | `insufficient_evidence` |
| `cert_identity_anomaly` | `1` | 100 | `certificate_identity` | `L5/L6` | *(empty)* | `insufficient_evidence` |
| `encrypted_beacon` | `1` | 100 | `beacon_like_timing` | `L3/L4|L5/L6` | `T1573` | `candidate_only` |
| `tls_policy_violation` | `1` | 100 | `crypto_policy` | `L5/L6` | *(empty)* | `insufficient_evidence` |

### `attack_layers` Totals
- `L3/L4`: **152**
- `L5/L6`: **418**
- `L3/L4|L5/L6`: **440**
- *(empty / benign)*: **1,837**

---

## 3. Privacy & Strict No-L7 Audit (`SR-01`, `CR-06`, Section 13.4 Step 7)

Audited across both raw JSON/CSV inputs and the exported `zeek_lab_metadata_v1.parquet` (`data/lab_metadata/privacy_audit_zeek_lab.json`):
- `data/schemas/privacy_validator.py` (`validate_dataframe_privacy`): **`passed_no_l7_audit: true`**, `0` violations across `2,847` rows × `81` columns.
- Full-column scan (all 2,847 rows, not `head(500)`) + `ScopePolicyGuard` + `contains_ipv6_literal`:
  - Raw/embedded IPv4 hits: **`0`**
  - Raw IPv6 literal hits: **`0`**
  - Forbidden L7 column/key hits (`http_*`, `ssh_command*`, `raw_sni`, `raw_san`, `decrypted_*`, etc.): **`0`**
  - Secret / key material hits (`PEM`, `CLIENT_RANDOM`, `SSLKEYLOGFILE`, `Bearer`, API keys): **`0`**
- All host identifiers are pseudonymized (`h_<32hex>`) in `src_host_token` (396 unique) and `dst_host_token` (449 unique).

---

## 4. Canonical Schema Mapping, Week 8B Ablation & Ground-Truth Isolation

Exported artifacts (generated via `python -m src.features.zeek_lab_loader`):
- `data/lab_metadata/zeek_lab_metadata_v1.parquet` (`2,847` rows × `81` columns; `feature_version="1.0.0"`, `label_version="1.0.0"`)
- `data/lab_metadata/schema.json` (feature group definitions, column schemas, split summary, SHA-256 checksums)
- `data/lab_metadata/privacy_audit_zeek_lab.json` (Section 13.4 Step 7 audit report)

### Canonical Mappings
- **`tls_cipher_class`**: Maps `tls_cipher` (`TLS_AES_256_GCM_SHA384` → `tls13_aead_aes256_gcm_sha384`, `TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384` → `ecdhe_ecdsa_aead_aes256_gcm_sha384`, `TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384` → `ecdhe_rsa_aead_aes256_gcm_sha384`) while preserving raw `tls_cipher`.
- **`ssh_kex_class` / `ssh_cipher_class` / `ssh_mac_class`**: Maps `ssh_kex_alg`, `ssh_cipher_alg`, `ssh_mac_alg` to canonical class names (mapping `diffie-hellman-group14-sha256` → `dh_modp2048_sha256` to avoid substring collision with weak `group1` markers in `RulesBaselineModel`, while preserving original `ssh_*_alg` columns).
- **`cert_status` & `cert_spki_token`**: Derives `cert_status` from `cert_observed` + `cert_matches_enrolled` + X.509 `[not_valid_before, not_valid_after]` (`"valid"` / `"untrusted"` / `"expired"` / `None`), and sets `cert_spki_token = "spki_<leaf_sha256[:24]>"` from `ssl.cert_chain_fps[0]`.
- **Binary `label`**: `0` for `benign`, `1` for all attack/misconfiguration classes.
- **Week 9–10 Hunting Compatibility**: Preserves string `raw_window_id` (`"ep1-w1"`) alongside deterministic integer `window_id` / `time_bucket` (`1..899`), `flow_order_id` (`1..2847`), numeric `proto=6` (+ `proto_name="tcp"`), `flow_duration_ms`, `in_bytes`/`out_bytes`/`in_pkts`/`out_pkts`, `bytes_ratio`, `pkts_ratio`, `is_tls_port`, and `is_ssh_port` for seamless `FlowEvidence`, `ScopePolicyGuard`, and `ThreatHuntingAgent` execution.
- **Week 8B Ablation Feature Groups**: `ZeekLabLoader.select_feature_set(df, mode=...)` partitions features into `L3_L4` (24 cols), `L5_L6` (31 cols), and `fusion` (55 cols), always stripping ground truth first.
- **Ground-Truth Stripping**: `GROUND_TRUTH_COLUMNS` in `src/hunting/schemas.py` includes `label`, `attack_family`, `attack_label`, `attack_layers`, `attack_mapping`, `attack_mapping_candidate`, `attack_mapping_status`, `ground_truth_source`, and `scenario_id`. All 9 are stripped by `ZeekLabLoader.strip_ground_truth()`, `ScopePolicyGuard`, `FlowEvidence`, and `ThreatHuntingPipeline`.

---

## 5. Leak-Free Temporal + Host Holdout Split Summary (Section 14)

`ZeekLabLoader.assign_temporal_host_splits()` implements **Stratified Campaign Temporal + `src_host_token` Holdout** (no pure random row splitting), sorting hosts chronologically by `(ts_min, ts_max, src_host_token)` within each campaign cohort (`70% / 15% / 15%` of hosts; earliest 2-host Nov 26 cohort assigned to `train`), plus optional `unseen_attack_labels` holdout:

| Split | Rows | % Rows | Unique `src_host_token` | `src_host_token` Overlap | All 9 Labels & 3 `attack_layers` Present |
|---|---:|---:|---:|---:|---|
| `train` | 2,072 | 72.8% | 279 | 0 | Yes |
| `val` | 402 | 14.1% | 60 | 0 | Yes |
| `test` | 373 | 13.1% | 57 | 0 | Yes |
| **Total** | **2,847** | **100.0%** | **396** | **0** | — |

### Caveat on `dst_host_token`
In Episodes 1–20 (`cert_identity_anomaly`, `encrypted_beacon`, `tls_policy_violation`), all 20 client `src_host_token`s communicate with a single shared TLS server `dst_host_token`, and early Nov 26 SSH scenarios share a lab SSH server. Consequently, Host Holdout is strictly enforced and verified with **0 overlap** on `src_host_token` (`3` shared `dst_host_token`s out of `449`).
