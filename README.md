# Topic 04: Agentic ML/DL for Metadata-Only TLS/SSH Threat Detection, Hunting & Response

Course: **NT219 / NT2205 — Cryptography and Applications**

## Bản chạy cuối kỳ trên CPU

[Báo cáo và checklist](report/FINAL.md) · [Model cards](report/MODEL_CARDS.md) · [Một incident đầy đủ](report/final/example.json)

Chạy từ gốc repo bằng Python 3.10 trên Linux. Môi trường Windows có thể dùng WSL.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m src.features.generate_lab
python -m src.evaluation.final_demo
python -m src.evaluation.release_experiments
python -m pytest -q -rs
```

Demo huấn luyện từ dữ liệu kèm repo và không cần API key. Đọc `build/final/summary.json` và `incidents.json` để xem lần chạy mới. `release.joblib` chứa model, cột mã hóa, ngưỡng và rules. Chỉ mở checkpoint do chính mình tạo. Phần thử nghiệm bổ sung xuất `experiments.json` và `response.json`. Các file `report/week*` là kết quả lịch sử. Dùng `report/final/` để đối chiếu bản này.

Để tái tạo tập NF-UQ lớn, đọc [hướng dẫn nguồn và quyền sử dụng](data/public_loaders/README.md). Bộ này độc lập với demo Zeek. Lệnh replay lịch sử cần chỉ định rõ `python -m src.response.demo_end_to_end --week9-report report/week9_incident_evidence_graphs.json`.

## 1. Core Principles & Non-Negotiables
- **No Raw Layer-7 Application Payload (`SR-01`, `CR-06`)**: Strictly operates on L3/L4 flow metadata and L5/L6 cryptographic/session handshake metadata (TLS 1.3, X.509, SSH). Enforced via [`data/schemas/schema_allowlist.json`](data/schemas/schema_allowlist.json).
- **End-to-End Reasoning Chain**:
  $$\text{System Analysis} \rightarrow \text{Assets} \rightarrow \text{Threat Model} \rightarrow \text{Security Requirements} \rightarrow \text{Security Architecture} \rightarrow \text{Cryptographic Requirements} \rightarrow \text{Mechanisms} \rightarrow \text{Implementation} \rightarrow \text{Security Testing} \rightarrow \text{Evaluation}$$

---

## 2. System & Trust Boundary Architecture

Chi tiết phân tích kiến trúc và bảng giả định tin cậy xem tại: [`report/system_trust_architecture.md`](report/system_trust_architecture.md).

```mermaid
flowchart TD
    subgraph Z1["ZONE 1: Monitored Network (Untrusted)"]
        C["Client / Endpoint Subnet"] <==>|"Encrypted TLS 1.3 / SSH"| S["Server / External Subnet"]
    end

    subgraph Z2["ZONE 2: Trusted Sensor Boundary"]
        ZEEK["Zeek / Suricata / NetFlow Sensors<br/>(Payload logging OFF • No TLS Decryption)"]
        Z1 -.->|"SPAN / TAP Mirror"| ZEEK
    end

    subgraph Z3["ZONE 3: Privacy & Feature Store Boundary"]
        VAL["Privacy Filter & Schema Validator<br/>(schema_allowlist.json)"]
        FS[("Metadata-Only Feature Store<br/>Zero Raw L7 Payload")]
        ZEEK --> VAL --> FS
    end

    subgraph Z4["ZONE 4: Detection & Agentic Hunting"]
        DET["Rules + Tabular ML (Random Forest) + Sequence/Anomaly Models"]
        AGENT["Threat-Hunting AI Agent + Evidence Graph + MITRE ATT&CK"]
        FS --> DET --> AGENT
    end

    subgraph Z5["ZONE 5: High-Trust Response Controller"]
        PLAN["Policy-Constrained Response Planner"]
        LAB["Lab Auto Bounded Containment"]
        GATE{{"Production Human Approval Gate<br/>+ Rollback + Re-test"}}
        AGENT --> PLAN
        PLAN --> LAB & GATE
    end
```

---

## 3. Repository Structure
```text
topic04-agentic-tls-ssh-threat-detection/
├── data/
│   ├── public_loaders/       # NF-UQ, IoT-23, CESNET, CTU...
│   ├── lab_metadata/         # JSON/Parquet only; no L7 raw payload
│   ├── manifests/            # scenario ground truth
│   └── schemas/              # schema_allowlist.json + privacy validator
├── sensors/                  # Zeek/Suricata metadata configs
├── src/
│   ├── features/             # flow and handshake features
│   ├── models/               # tabular/anomaly/sequence/graph
│   ├── hunting/              # evidence graph + ATT&CK retrieval
│   ├── agent/                # policy guard, planner, verifier
│   └── response/             # simulator + bounded lab adapters
├── experiments/              # configs, splits, ablations, logs
├── tests/                    # privacy, policy, model, response tests
├── docker/                   # container setups
└── report/                   # system_trust_architecture.md & reports
```
