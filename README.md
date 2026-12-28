# Topic 04: Agentic ML/DL for Metadata-Only TLS/SSH Threat Detection, Hunting & Response

Course: **NT219 / NT2205 — Cryptography and Applications**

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
        DET["Rules + Tabular ML (XGBoost) + Sequence/Anomaly Models"]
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
│   ├── features/             # metadata extraction & fingerprinting (JA4/HASSH)
│   ├── models/               # tabular/anomaly/sequence/graph
│   ├── hunting/              # evidence graph + ATT&CK retrieval
│   ├── agent/                # policy guard, planner, verifier
│   └── response/             # simulator + bounded lab adapters
├── experiments/              # configs, splits, ablations, logs
├── tests/                    # privacy, policy, model, response tests
├── docker/                   # container setups
└── report/                   # system_trust_architecture.md & reports
```

---

## 4. Hướng dẫn chạy demo

### Chuẩn bị mô hình

Môi trường tham chiếu sử dụng Python 3.10 trên Linux hoặc WSL. Các lệnh sau chạy từ thư mục gốc để cài đặt thư viện và tạo checkpoint `build/final/release.joblib` từ [dữ liệu Zeek phòng lab](data/lab_metadata/README.md).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m src.evaluation.final_demo
```

### Phân tích Zeek log chưa gán nhãn

Lệnh sau sử dụng mô hình đã huấn luyện để phân tích [10 phiên TLS/SSH mẫu](examples/zeek/), điều tra cảnh báo và mô phỏng phản ứng.

```bash
python -m src.response.demo_end_to_end \
  --zeek-dir examples/zeek \
  --max-incidents 0 \
  --export-dir build/zeek-demo
```

Để phân tích dữ liệu mới, thay `examples/zeek` bằng thư mục chứa `conn.log` và các tệp `ssl.log`, `ssh.log`, `x509.log` nếu có. Hệ thống đọc JSON Lines hoặc TSV Zeek có dòng `#fields`.

### Phân tích tệp PCAP

Tùy chọn `--pcap` thay cho `--zeek-dir` khi đầu vào là bản ghi mạng được phép phân tích. Zeek cần có trong `PATH` hoặc được chỉ định qua biến `ZEEK_BIN`.

```bash
python -m src.response.demo_end_to_end \
  --pcap input/capture.pcap \
  --max-incidents 0 \
  --export-dir build/zeek-demo
```

Zeek đọc tệp ngoại tuyến theo [cấu hình thu thập metadata](sensors/local.zeek). Thư mục log tạm được xóa sau khi đọc. Tệp PCAP gốc được giữ nguyên và không được sao chép vào kết quả.

Nếu có TShark trong `PATH`, hệ thống thống kê trạng thái checksum TCP độc lập với Zeek. Khi phát hiện lỗi, có thể chạy lại với `--ignore-checksums` trong một thư mục kết quả khác để đối chiếu. Tùy chọn này chỉ áp dụng cho PCAP ngoại tuyến và chuyển tham số `-C` cho Zeek. Các gói có checksum sai có thể đã bị hỏng hoặc được ghi trước khi card mạng hoàn tất tính checksum.

### Diễn giải và kết quả

Demo mặc định chạy ngoại tuyến. Để gửi tóm tắt sự cố đã ẩn danh đến Gemini, cài `google-genai==2.33.0`, thiết lập `GEMINI_API_KEY` và bổ sung `--llm-provider gemini --llm-model gemini-3.6-flash --llm-language vi --llm-timeout 90`.

Thư mục `build/zeek-demo/` lưu bằng chứng và ánh xạ ATT&CK trong `incidents.json`, kết quả phản ứng và kiểm tra lại trong `demo_summary.json`, nhật ký xử lý trong `audit_trail.json`.

Số phiên, số cổng đích và tỷ lệ phản hồi được tính trên toàn bộ cụm nguồn trong cửa sổ 5 phút. `Fusion alerts` đếm phiên đạt ngưỡng mô hình. `Agent flagged` bao gồm cả phiên kích hoạt quy tắc. Đồ thị bằng chứng giữ tối đa 50 phiên. Chỉ số `SYN-only` dựa trên trường `history` của Zeek và hiển thị `N/A` khi thiếu dữ liệu. Ánh xạ ATT&CK mô tả hành vi quan sát được, chưa đủ để xác nhận ý đồ xâm nhập.

[Báo cáo và checklist](report/FINAL.md) · [Đặc tả mô hình](report/MODEL_CARDS.md)

## 5. Chạy bằng Docker Compose

Từ thư mục gốc, thực hiện lần lượt các lệnh sau để tạo image, huấn luyện mô hình và phân tích dữ liệu mẫu.

```bash
docker compose build
docker compose run --rm train
docker compose run --rm demo
```

Checkpoint `models/release.joblib` được dùng lại cho các lần phân tích tiếp theo. Mỗi lần chạy tạo một thư mục riêng trong `output/`.

```bash
docker compose run --rm inference --zeek-dir /input/zeek
docker compose run --rm inference --pcap /input/pcap/capture.pcap
```

Dữ liệu đầu vào được đặt trong `input/zeek/` hoặc `input/pcap/`. [Hướng dẫn Docker](docker/README.md) trình bày cách dùng Gemini, đánh giá mô hình và kiểm thử.
