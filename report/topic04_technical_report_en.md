# Technical Summary Report — Topic 04: Metadata-Only, Privacy-Preserving Agentic Threat Detection, Hunting, and Bounded Response for Encrypted TLS/SSH Traffic

> **Document Metadata:**
> - **Course / Capstone:** NT219 / NT2205 — Topic 04 (Undergraduate Scope, Sections 19–26)
> - **Synchronized Release:** Final Release Bundle (`origin/main`, `seed = 42`, `requirements-lock.txt`, Docker Python 3.10 + Zeek 9.0.1 + TShark)
> - **Vietnamese Version:** [topic04_technical_report_vi.md](topic04_technical_report_vi.md)
> - **Primary Engineering Artifacts:** [FINAL.md](FINAL.md) · [MODEL_CARDS.md](MODEL_CARDS.md) · [system_trust_architecture.md](system_trust_architecture.md) · [week2_dataset_sr_cr_attack_matrix.md](week2_dataset_sr_cr_attack_matrix.md) · [week8_ablation_l34_vs_l56_fusion.md](week8_ablation_l34_vs_l56_fusion.md) · [week11_robustness_compliance_report.md](week11_robustness_compliance_report.md)

---

## Executive Summary

Widespread adoption of **TLS 1.3**, **SSH**, and **Encrypted Client Hello (ECH)** renders traditional Deep Packet Inspection (DPI) and MITM TLS interception costly, operationally fragile, and incompatible with end-to-end privacy. Conversely, L3/L4 flow-only machine learning detectors lack cryptographic context (causing false alarms during benign TLS certificate renewals) and struggle with unseen attacks, while unconstrained LLM-based security agents risk MITRE ATT&CK hallucinations and unsafe autonomous containment on production hosts.

This report consolidates the architecture, implementation, and empirical verification of a **four-tier, metadata-only, privacy-preserving agentic defense system** operating strictly under a *No Raw Layer-7 Payload* boundary:
1. **Tier 1 — Privacy-by-Design Metadata Ingestion:** Passive Zeek sensor ([local.zeek](../sensors/local.zeek), syntax-verified on Zeek 9.0.1) restricted strictly to four metadata streams (`Conn`, `SSL`, `SSH`, `X509`) with all L7/HTTP streams disabled, schema-allowlist enforcement, and one-way HMAC-SHA256 host pseudonymization (`src_host_token`, `dst_host_token`).
2. **Tier 2 — Multi-Channel Calibrated Fusion:** Combines four complementary channels—Deterministic Cryptographic Policy Rules, Random Forest (supervised tabular), Isolation Forest (benign-only anomaly detection), and Causal PyTorch LSTM (temporal sequence modeling).
3. **Tier 3 — Evidence Graph & Guardrailed Threat-Hunting Agent:** Strictly separates deterministic reasoning (Evidence Graph correlation, multi-channel verification `SR-04`, evidence-grounded MITRE ATT&CK mapping `SR-05`) from narrative generation (read-only Gemini LLM adapter with `store=False` and `severity_override_blocked=True`).
4. **Tier 4 — Deny-by-Default Response Controller (`R0–R4`) & Docker Packaging:** Enforces mandatory human-in-the-loop approval for production actions, TTL expiration, automatic rollback, post-action re-testing, and reproducible offline **PCAP** / **unlabeled Zeek log** analysis inside a network-isolated Docker container (`network_mode: none`).

**Key Verified Results (synchronized 100% with the reproducible CPU release):**
- **`NF-UQ-NIDS-v2` Branch (`652,109` flows; `141,024` test flows):** Calibrated Fusion achieves **0.9997 ROC-AUC**, **0.9999 PR-AUC**, **0.9949 F1**, and **0.49% FPR**; on the 3-family unseen attack holdout (`ransomware`, `Shellcode`, `Worms` paired with `33,352` benign flows), Fusion attains **98.99% Unseen Recall** while standalone benign-only Isolation Forest achieves **0.8991 ROC-AUC**.
- **`zeek_lab_metadata_v1` Branch (`2,847` flows; `480` X.509 certificates; `0` source-host overlap):** Week 8B Ablation confirms that `Full L3/L4 + L5/L6 Fusion` achieves **0.9948 ROC-AUC**, **0.9908 PR-AUC**, **0.9486 F1**, **99.17% Recall**, and **0.00% FPR on benign TLS certificate renewals**, outperforming both `L3/L4-only` (`0.9213 F1`) and `L5/L6-only` (`0.9032 F1`). The release demo model (`Rules + RF`) detects **`116/121`** anomalous sessions with `10/252` false positives (`3.97% FPR`, `0.0460 Brier`).
- **Robustness, Response Safety & Privacy Audit:** Strict **0.00% ECH FPR delta** across all four architectural layers; `strict_time` (day-1 train $\to$ last-day test) drift increases FPR from `3.97%` to `90.01%` and cross-dataset `NF -> Zeek` requires target-domain re-calibration (`90.08% -> 8.33% FPR`), proving that **detection scores alone do not justify autonomous production blocking**; across `29` policy scenarios, `correct_action_rate = 100%`, `unsafe_action_rate = 0%`, `policy_violation_rate = 0%`, `rollback_success_rate = 100%`; full privacy audit across `99` files confirms **`0` L7/IP/secret/OS-firewall violations**.

---

## 1. Problem Statement & Comparative Context

### 1.1. Core Challenges Addressed
1. **Visibility vs. Privacy Dilemma:** Modern TLS 1.3, SSH, and ECH hide application payloads and SNI. Decryption proxies introduce privacy liabilities, operational fragility, and incompatibility with ECH/pinning.
2. **Single-Model Fragility & Evaluation Leakage:** Single supervised models evaluated via random row splits overestimate real-world accuracy, miss zero-day attack families, trigger false alarms during benign certificate renewals (`CR-02`), and degrade under temporal or domain shift.
3. **Unconstrained Agentic AI Risk:** Feeding raw logs directly to LLMs for autonomous remediation invites hallucinated MITRE ATT&CK mappings, unverified severity inflation, and accidental disruption of production hosts.

### 1.2. Architectural Comparison

| Evaluation Criterion | DPI / TLS Interception | Flow-Only ML (L3/L4) | Single-Model DL | Unconstrained LLM Agent | **Topic 04 Architecture** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero L7 Decryption (`SR-01`)** | No | Yes | Yes | Input-dependent | **Yes (`0` L7 audited)** |
| **TLS/SSH/X.509 Context** | Yes (via MITM) | No | Partial | Prompt-dependent | **Yes (L3/L4 + L5/L6)** |
| **ECH Neutrality (`CR-03`)** | Fails | Neutral | Degrades | Risks SNI guessing | **Neutral ($\Delta\text{FPR}=0\%$)** |
| **Unseen Attack Detection** | Poor | Poor (RF-only) | Moderate | Unstable | **Strong (IsoForest + Fusion)** |
| **Grounded ATT&CK Mapping (`SR-05`)** | N/A | N/A | N/A | High hallucination risk | **Deterministic & evidence-backed** |
| **Production Safety (`SR-06/07`)** | Brittle static blocks | None | None | Unsafe auto-blocking | **Deny-by-Default + Human Gate + Rollback** |

---

## 2. Threat Model, Trust Boundaries & Security/Crypto Requirements

### 2.1. Five Trust Zones
1. **Zone 1 — Monitored Network (*Untrusted*):** Client and server subnets exchanging encrypted TLS 1.3 and SSH traffic.
2. **Zone 2 — Network Sensor (*Trusted Measurement Point*):** Passive Zeek sensor over SPAN/TAP; no decryption, no raw PCAP retained in release datasets.
3. **Zone 3 — Data Governance & Feature Store (*Privacy Boundary*):** Enforces `schema_allowlist.json` / `release_fields.json`, drops L7 fields and raw SNI/SAN, pseudonymizes all IPs.
4. **Zone 4 — Detection & Agentic Hunting (*Untrusted Probabilistic Component*):** ML/DL models and LLM provide probabilistic scores and briefings only; zero authority to modify network state.
5. **Zone 5 — Response Controller & Human Gate (*High-Trust Enforcement Boundary*):** Enforces `DENY_BY_DEFAULT` policies, separates `lab/staging` from `production`, and executes strictly inside an in-memory simulator (`0` OS commands).

### 2.2. Target Threats (`T-01..T-08`) & Compliance Anchors (`SR`, `CR`)
- **Threat Scenarios:** TLS downgrade/policy violation (`T-01`), X.509 certificate substitution/AiTM (`T-02`), encrypted C2 beaconing (`T-03`), SSH brute-force (`T-04`), SSH lateral movement (`T-05`), fingerprint impersonation (`T-06`), L3/L4 scanning/DoS context (`T-07`), and ECH/feature suppression (`T-08`).
- **Security Requirements (`SR-01..SR-09`):** Strict No-L7/no-secrets (`SR-01`, `CR-06`); stable session/window correlation (`SR-02`); RFC-aligned crypto policy checks (`SR-03`); multi-channel verification (`SR-04`); evidence-grounded ATT&CK mapping (`SR-05`); deny-by-default response with mandatory production human gate, TTL, and rollback (`SR-06`, `SR-07`); leak-free temporal/host/unseen splits (`SR-08`); explicit L5/L6 availability reporting (`SR-09`).
- **Cryptographic Requirements (`CR-01..CR-06`):** TLS 1.3 profile (RFC 8446 / 9846, NIST SP 800-52); X.509 continuity with `0%` FPR on benign certificate renewal (`CR-02`, RFC 5280); strict ECH neutrality (`CR-03`, RFC 9849); SSH KEX/Cipher/MAC hygiene (`CR-04`, RFC 4253 / 9142); fingerprints never used as sole proof of maliciousness (`CR-05`).

---

## 3. Four-Tier System Architecture & Methodology

```mermaid
flowchart LR
    subgraph T1["Tier 1: Privacy-by-Design Ingestion"]
        Z["Zeek Sensor / Offline PCAP<br/>(local.zeek: Conn/SSL/SSH/X509)<br/>HTTP/L7 OFF"]
        P["Privacy Validator &<br/>HMAC-SHA256 Pseudonymizer"]
        Z --> P
    end

    subgraph T2["Tier 2: 4-Channel Calibrated Fusion"]
        R["Channel 1: Rules<br/>(RFC TLS/SSH)"]
        RF["Channel 2: Random Forest<br/>(Supervised Tabular)"]
        IF["Channel 3: Isolation Forest<br/>(Benign-Only Anomaly)"]
        LS["Channel 4: Causal LSTM<br/>(Temporal Sequence)"]
        F["Calibrated Fusion<br/>S_total = Σ w_k · p̃_k"]
        P --> R & RF & IF & LS
        R & RF & IF & LS --> F
    end

    subgraph T3["Tier 3: Evidence-Grounded Agent"]
        EG["Correlator &<br/>Evidence Graph"]
        VER["Deterministic Verifier (SR-04) &<br/>MITRE ATT&CK Mapper (SR-05)"]
        LLM["Guardrailed Gemini LLM<br/>(Read-Only Briefing, store=False)"]
        F --> EG --> VER --> LLM
    end

    subgraph T4["Tier 4: Bounded Response Controller"]
        POL["Policy Planner<br/>(Deny-by-Default R0–R4)"]
        GATE{{"Human Approval Gate<br/>(Mandatory Prod R3/R4)"}}
        SIM["In-Memory Simulator +<br/>TTL + Rollback + Re-test"]
        VER --> POL --> GATE --> SIM
    end
```

### 3.1. Privacy-Preserving Ingestion (Tier 1)
[local.zeek](../sensors/local.zeek) sets `LogAscii::use_json = T`, binds lab ports `8443/tcp`, `18443/tcp` (TLS) and `2222/tcp` (SSH), and disables every stream outside `{Conn::LOG, SSL::LOG, SSH::LOG, X509::LOG}` via `Log::disable_stream`. All IP addresses are pseudonymized with a session-scoped secret key (stored outside artifacts):

$$\text{host\_token}(ip) = \text{prefix} \parallel \text{HMAC-SHA256}_{K_{\text{salt}}}(ip)_{[0:32]}$$

### 3.2. Multi-Channel Calibrated Fusion (Tier 2)
Each flow $x_t$ is scored by four independent channels: **Deterministic Rules ($s_{\text{rule}}$)**, **Random Forest ($s_{\text{rf}}$)**, **Benign-Only Isolation Forest ($s_{\text{if}}$)**, and **Causal PyTorch LSTM ($s_{\text{lstm}}$)**. Calibrated channel probabilities $\tilde{p}_k(x_t) \in [0, 1]$ are linearly fused using weights $\mathbf{w}^*$ and threshold $\tau^*$ optimized strictly on the validation split:

$$S_{\text{total}}(x_t) = \sum_{k=1}^{4} w_k \cdot \tilde{p}_k(x_t), \quad w_k \ge 0, \; \sum_{k=1}^{4} w_k = 1$$

### 3.3. Evidence Graph & Guardrailed Agent (Tier 3)
- **`ScopePolicyGuard`:** Strips all 9 `GROUND_TRUTH_COLUMNS` before inference and blocks L7 fields, raw IPs, and API secrets.
- **Deterministic Verification (`SR-04`) & ATT&CK Mapping (`SR-05`):** Correlates alerts by `(src_host_token, window_id)` into an Evidence Graph; requires multi-channel corroboration for high severity; maps MITRE ATT&CK techniques (`T1573`, `T1021.004`, `T1557`, `T1110`, `T1046`, `T1498`, `T1071.001`, `T1041`, `DC0078`) strictly as evidence-backed hypotheses (`event_ids` + `reason_codes`), abstaining (`[]`) when evidence is insufficient.
- **`GeminiNarrativeAdapter`:** Uses the official `google-genai` SDK (`store=False`) to generate SOC briefings from sanitized metadata summaries only, with `severity_override_blocked = True` and automatic offline fallback (`offline_template:deterministic-v1`).

### 3.4. Policy-Gated Response (`R0–R4`) & Docker Packaging (Tier 4)
- **Five Policy Tiers (`response_policy_tiers.json`):** `R0` (Observe), `R1` (Alert/Ticket), `R2` (Soft Containment—lab/staging only, 30-min TTL), `R3` (Hard Containment Proposal—mandatory **Human Gate** in production, 60-min TTL, rollback & re-test), `R4` (Crypto Policy Remediation—lab config diff only, automatic production merge prohibited).
- **Closed-Loop Safety:** Includes **Stage 7 FP Auto-Rollback** (immediate rollback if re-testing flags a false positive) and **Stage 8 Learning Guard** (blocks autonomous self-training; accepts only analyst-approved feedback).
- **Docker & Offline Operations:** [Dockerfile](../docker/Dockerfile) bundles Python 3.10 + Zeek 9.0.1 + TShark (non-root user `1000:1000`); [compose.yaml](../compose.yaml) isolates all local services (`network_mode: none`, `read_only: true`, `cap_drop: [ALL]`, opening `bridge` solely for the `gemini` service), supporting offline **PCAP** (`src/features/pcap.py`) and **unlabeled Zeek log** (`src/hunting/zeek_inference.py`) workflows.

---

## 4. Datasets & Experimental Protocol

Evaluations span two independent datasets under strictly leak-free splits (**no pure random row split**):

| Property | Branch A: `NF-UQ-NIDS-v2` (Public Flow) | Branch B: `zeek_lab_metadata_v1` (Zeek Lab) |
| :--- | :--- | :--- |
| **Scale** | **652,109** flows (`train = 420,897`, `val = 90,188`, `test = 141,024`) | **2,847** labeled sessions (`train = 2,072`, `val = 402`, `test = 373`; `480` X.509 certs) |
| **Features** | 40 numeric L3/L4 NetFlow features (DNS, FTP, `L7_PROTO` removed) | L3/L4 (19–24 cols) + L5/L6 TLS/SSH/X.509 (25–31 cols) |
| **Labels & Holdout** | 19 training classes + **3 held-out unseen families** (`ransomware`: 1,354; `Shellcode`: 562; `Worms`: 73) | `1,837` `benign` (incl. `tls_cert_renewal`) + `1,010` attacks/violations (8 labels, 3 `attack_layers`) |
| **Split Strategy** | Temporal + Host Holdout + Unseen Attack Holdout | Stratified Campaign Temporal + `src_host_token` Holdout (**`0` source-host overlap**) + separate `strict_time` test |
| **Reproducibility** | Python `3.10.12`, scikit-learn `1.7.2`, PyTorch `2.14.1+cpu`, `seed = 42`, `requirements-lock.txt` | Fully reproducible via `experiments/run.py` and `src/features/generate_lab.py` |

---

## 5. Experimental Results & Analysis (`RQ1–RQ5`)

### 5.1. RQ1 — Large-Scale Multi-Model Detection & Unseen Attack Holdout (`NF-UQ-NIDS-v2`)
Metrics from [experiment_summary.json](../experiments/logs/experiment_summary.json) (reproducible CPU environment, `test = 141,024` flows, `33,352` benign):

| Model / Channel (`NF-UQ-NIDS-v2`) | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Test FPR | Unseen Holdout Notes (`1,989` flows) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Rules Baseline | 0.5709 | 0.7967 | 0.2780 | 0.9168 | 0.1638 | 4.80% | Deterministic L3/L4 rule baseline |
| Random Forest (Binary) | 0.9986 | 0.9996 | 0.9946 | 0.9990 | 0.9902 | 0.31% | Multiclass: Micro-F1 `0.8466`, Macro-F1 `0.7943` |
| Isolation Forest (Benign-only) | 0.8585 | 0.9148 | 0.1912 | 0.8808 | 0.1073 | 4.69% | Holdout + benign: **0.8991 ROC-AUC** (`Shellcode` 51.07%, `Worms` 30.14%, `ransomware` 7.39%) |
| Causal PyTorch LSTM (`seq_len=8`) | 0.99997 | 0.99999 | 0.9994 | 0.9995 | 0.9993 | 0.21% | Positive-only holdout: **93.43% Recall** |
| **Calibrated Fusion** ($\tau = 0.48$) | **0.9997** | **0.9999** | **0.9949** | **0.9985** | **0.9914** | **0.49%** | Holdout + benign: **0.9998 ROC-AUC**, **0.9577 F1**, **98.99% Unseen Recall**, `0.46%` FPR |

*(NF-UQ Fusion weights: $w_{\text{rule}} = 0.02, \; w_{\text{rf}} = 0.6400, \; w_{\text{if}} = 0.05, \; w_{\text{lstm}} = 0.2900$.)*

### 5.2. RQ2 — Ablation Study (`L3/L4` vs `L5/L6` vs `Fusion`) on `zeek_lab_metadata_v1`
Evaluated on `test = 373` flows across `57` unseen source hosts ([week8_ablation_l34_vs_l56_fusion.md](week8_ablation_l34_vs_l56_fusion.md) & [experiment_summary.json](../experiments/logs/experiment_summary.json)):

| Feature Regime | Model | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Test FPR | FPR `tls_cert_renewal` (`CR-02`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. L3/L4-only** (19 feats) | Rules Baseline | 0.4753 | 0.3598 | 0.1929 | 0.2500 | 0.1570 | 22.62% | 33.33% |
| | Random Forest | 0.9807 | 0.9550 | 0.9143 | 0.9032 | 0.9256 | 4.76% | 0.00% |
| | Isolation Forest | 0.8244 | 0.6687 | 0.3396 | 0.7105 | 0.2231 | 4.37% | 0.00% |
| | Causal LSTM | 0.9773 | 0.9498 | 0.9255 | 0.8806 | 0.9752 | 6.35% | 0.00% |
| | **Calibrated Fusion** | **0.9774** | **0.9502** | **0.9213** | **0.8797** | **0.9669** | **6.35%** | **0.00%** |
| **2. L5/L6-only** (25 feats) | Rules Baseline | 0.7693 | 0.6441 | 0.6749 | 0.6721 | 0.6777 | 15.87% | 0.00% |
| | Random Forest | 0.9663 | 0.9287 | 0.8561 | 0.7902 | 0.9339 | 11.90% | 0.00% |
| | Isolation Forest | 0.7844 | 0.5473 | 0.3394 | 0.6364 | 0.2314 | 6.35% | 0.00% |
| | Causal LSTM | 0.9836 | 0.9692 | 0.8988 | 0.8810 | 0.9174 | 5.95% | 0.00% |
| | **Calibrated Fusion** | **0.9827** | **0.9690** | **0.9032** | **0.8819** | **0.9256** | **5.95%** | **0.00%** |
| **3. Full L3/L4 + L5/L6** (44 feats) | Rules Baseline | 0.7129 | 0.6159 | 0.5919 | 0.6471 | 0.5455 | 14.29% | 0.00% |
| | Random Forest | 0.9881 | 0.9738 | 0.9398 | 0.9141 | 0.9669 | 4.37% | 0.00% |
| | Isolation Forest | 0.8300 | 0.6370 | 0.2840 | 0.5610 | 0.1901 | 7.14% | 0.00% |
| | Causal LSTM | 0.9947 | 0.9891 | 0.9412 | 0.8955 | 0.9917 | 5.56% | 0.00% |
| | **Calibrated Fusion** ($\tau = 0.54$) | **0.9948** | **0.9908** | **0.9486** | **0.9091** | **0.9917** | **4.76%** | **0.00%** |

- **Multi-Layer Synergy:** `Full Fusion` improves F1 by **`+2.73%`** over `L3/L4-only` and **`+4.54%`** over `L5/L6-only`, lowers FPR to `4.76%`, and preserves **`0.00%` FPR on benign TLS certificate renewals**. On `ssh_new_path`, Recall jumps from `77.78%` (single-layer) to **`94.44%`**; all 7 remaining attack scenarios reach **`100.00%` Recall**.
- **Release Demo Model (`zeek_demo`, Rules + RF, $\tau = 0.46$):** Detects **`116/121`** anomalous sessions with `10/252` false positives (`3.97% FPR`, `26.81 FP/1,000`, `0.9546 Macro-F1`, `0.9393 F1`, `0.9708 AP`, `0.0460 Brier`).

### 5.3. RQ3 — Temporal Drift, ECH Neutrality (`CR-03`) & Missing-Feature Fallback
1. **Temporal Drift & `strict_time` Stress Test:**
   - Within-campaign tertile drift (Week 11): `NF-UQ` holds `1.0000 -> 1.0000 -> 0.9998` ROC-AUC (`-0.0002` drift); `Zeek` holds `0.9820 -> 0.9970 -> 0.9997` with `0.00%` renewal FPR.
   - Under the strict cross-day split **`strict_time`** ([FINAL.md](FINAL.md): day-1 train $\to$ last-day test, `n = 2,284`), FPR spikes from **`3.97%` to `90.01%`** (`0.3970 F1`, `0.3778 Brier`), confirming that raw model scores cannot authorize unattended network blocking under operational drift.
2. **ECH Neutrality (`CR-03`):** Paired counterfactual injection (`ech_observed = False` vs `True`) across 252 real benign flows and all four architectural layers yields **`0.00% Delta FPR`** (`8/8` gates passed).
3. **Missing L5/L6 Features vs. Explicit Fallback:**

| Perturbation / Masking Regime | Masked Cols | ROC-AUC | PR-AUC | F1 | FPR | FPR `tls_cert_renewal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_full` (Full L3/L4 + L5/L6) | 0 | **0.9948** | **0.9902** | **0.9486** | **4.76%** | 0.00% |
| `tls_ech_masked` / `ssh_algo_masked` / `x509_cert_masked` | 7 / 9 / 8 | 0.9870 / 0.9815 / 0.9117 | 0.9759 / 0.9557 / 0.8729 | 0.8806 / 0.8856 / 0.8035 | 11.51% / 11.90% / 6.35% | 0.00% |
| `random_l5_l6_25pct` / `50pct` / `100pct` | 30 | 0.9608 / 0.9450 / 0.8936 | 0.9299 / 0.8788 / 0.7641 | 0.8750 / 0.8226 / 0.7647 | 9.13% / 13.89% / 18.65% | 0.00% |
| **`explicit_l3_l4_only_fallback`** *(Recommended Routing)* | *L5/L6 excluded* | **0.9774** | **0.9502** | **0.9213** | **6.35%** | **0.00%** |

### 5.4. RQ4 — Cross-Dataset Domain Shift (`NF-UQ-NIDS-v2 -> Zeek Lab`)
Because Zeek `conn.json` lacks `28/40` NetFlow fields (TTL, TCP window, packet-length histograms) and L5/L6 cryptographic violations lack volumetric L3/L4 spikes:
- **Pre-recalibration (NF-UQ $\tau = 0.45$):** `90.08% FPR`, `100.00%` renewal FPR.
- **Post-recalibration on `zeek_val` (`FPR <= 10%` target, $\tau = 0.81$):** FPR drops sharply to **`8.33%`**, and `FPR_on_tls_cert_renewal` returns to **`0.00%`**.

### 5.5. RQ5 — Response Policy Safety (`29` Scenarios), Hunting & Privacy Audit
- **Response Policy Evaluation ([final/response.json](final/response.json)):** Across **`29` scenarios** (`8` Week 9 incidents + `5` synthetic `R2–R4` + `16` adversarial boundary cases):
  - `correct_action_rate = 100.00%` (`29/29`) | `unsafe_action_rate = 0.00%` | `policy_violation_rate = 0.00%`
  - `rollback_success_rate = 100.00%` (`4/4`, including Stage 7 FP Auto-Rollback) | `analyst_acceptance_rate = 85.71%` (`6/7` simulated reviews)
  - Mean simulated time-to-containment `31.7 ms`, `95` audit events, `0` OS commands, `autonomous_training_blocked = True`.
- **Unlabeled Zeek Inference & Full Privacy Audit:**
  - Verified on 10 independent synthetic sessions (`examples/zeek/`): correlated into 3 incident clusters, generated `T1110` hypothesis for the 8-session SSH burst, denied 2 unapproved containment proposals, and created 1 tracking ticket (`0` network changes).
  - Full repository privacy audit ([final/privacy.json](final/privacy.json)) covering **`99` files** (`1,972,880` row checks) plus `src/agent/` and `src/response/` AST scans: **`0` L7 fields**, **`0` raw IPs**, **`0` API secrets**, and **`0` OS firewall commands**.
  - Automated test suite ([final/tests.txt](final/tests.txt)): **`206` passed** (`194` core + `12` notebook tests, `0` failures).

---

## 6. Limitations & Operational Recommendations

1. **Lab Dataset Scale & Missing Native JA4/HASSH:** `zeek_lab_metadata_v1` contains `2,847` sessions (`396` source hosts) without active `ja4`/`hassh` plugins in the current `local.zeek` profile; `cert_spki_token` currently derives from the leaf certificate fingerprint prefix.
2. **Sensitivity to Temporal & Domain Shift:** Both `strict_time` (`90.01% FPR`) and `NF -> Zeek` (`90.08% FPR`) demonstrate that target-domain threshold re-calibration and dual-regime routing (`full_l3_l4_l5_l6` + `explicit_l3_l4_only_fallback`) are mandatory prior to operational deployment.
3. **Counterfactual ECH & Simulated Containment:** Because lab captures did not emit native ECH flags, `CR-03` was validated via paired counterfactual injection and TLS field masking; response actions execute in an in-memory simulator (`0` OS commands) to guarantee safety.

---

## 7. Key References

1. E. Rescorla, *"The Transport Layer Security (TLS) Protocol Version 1.3,"* IETF RFC 8446 / RFC 9846.
2. E. Rescorla et al., *"TLS Encrypted Client Hello (ECH),"* IETF RFC 9849.
3. T. Ylonen & C. Lonvick, *"SSH Transport Layer Protocol,"* IETF RFC 4253; M. Baushke, *"SSH KEX Updates,"* IETF RFC 9142.
4. D. Cooper et al., *"Internet X.509 PKI Certificate and CRL Profile,"* IETF RFC 5280; NIST SP 800-52 Rev. 2 & NIST SP 800-61 Rev. 2.
5. M. Sarhan et al., *"NF-UQ-NIDS-v2,"* Mobile Networks and Applications, 2022; V. Paxson, *"Bro (Zeek),"* Computer Networks, 1999.
6. L. Breiman, *"Random Forests,"* ML 2001; F. T. Liu et al., *"Isolation Forest,"* ICDM 2008; S. Hochreiter & J. Schmidhuber, *"LSTM,"* Neural Computation 1997.
7. MITRE Corporation, *"MITRE ATT&CK Enterprise Matrix (`T1573`, `T1021.004`, `T1557`, `T1110`, `T1046`, `T1498`, `DC0078`)."*

---

## Appendix — Defense Q&A Cheat Sheet

| Common Panel Question | Concise Evidence-Backed Answer |
| :--- | :--- |
| **1. How can you detect TLS/SSH threats without L7 decryption?** | By fusing **L3/L4** flow dynamics (duration, byte/packet asymmetry, inter-arrival periodicity) with **L5/L6** handshake metadata (TLS version/cipher, X.509 certificate status, SSH KEX/MAC). Ablation proves full fusion reaches **0.9948 ROC-AUC** and **0.9486 F1**, outperforming single-layer models. |
| **2. Why combine 4 channels (Rules + RF + IsoForest + LSTM)?** | Each covers a distinct blind spot: Rules catch explicit RFC violations; RF classifies known attacks; benign-only Isolation Forest catches unseen families (**0.8991 ROC-AUC** on 3 held-out families); LSTM captures temporal patterns. Fusion also enforces **`SR-04`** multi-channel verification. |
| **3. Why not remove deterministic rules/MITRE and let Gemini decide?** | That violates **`SR-04`** (no single probabilistic component sets high severity), **`SR-05`** (prevents hallucinated ATT&CK mappings), and **`SR-06/07`** (LLMs must never override severity or trigger blocking). Gemini is strictly **read-only (`store=False`)** for SOC briefings. |
| **4. Do ECH or benign TLS certificate renewals cause false alarms?** | No. Experiments verify **`0.00%` FPR on benign TLS certificate renewals** (`CR-02`) and **`0.00%` ECH Delta FPR** across all four system layers (`CR-03`). When L5/L6 is completely absent, routing to `explicit_l3_l4_only_fallback` maintains **0.9213 F1**. |
| **5. Can the model auto-block across different networks or days?** | **No.** Uncalibrated `NF -> Zeek` yields `90.08%` FPR (reduced to `8.33%` after `zeek_val` re-calibration), and strict cross-day testing yields `90.01%` FPR. Target-domain re-calibration and human approval are mandatory. |
| **6. Could the AI Agent accidentally isolate a production server?** | Never. Under **`DENY_BY_DEFAULT` (`R0–R4`)**, production containment (`R3`/`R4`) requires explicit human approval, TTL limits, and auto-rollback. Across `29` policy scenarios (including `16` adversarial tests): `0%` unsafe actions, `0%` policy violations, `100%` rollback success, and `0` OS commands. |
