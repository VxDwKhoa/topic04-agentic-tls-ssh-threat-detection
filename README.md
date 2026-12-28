# Topic 04: Agentic ML/DL for Metadata-Only TLS/SSH Threat Detection, Hunting & Response

Course: **NT219 / NT2205 — Cryptography and Applications**

Hệ thống phân tích tệp PCAP hoặc log Zeek để phát hiện bất thường trong lưu lượng TLS/SSH. Kết quả gồm điểm từng phiên, bằng chứng điều tra, ánh xạ MITRE ATT&CK và đề xuất phản ứng. Các thao tác phản ứng chỉ diễn ra trong bộ mô phỏng.

**Lần đầu sử dụng** · [Chạy bằng Docker](#4-chạy-bằng-docker-compose) · [Chạy bằng Python](#5-chạy-bằng-python) · [Đọc kết quả](#6-đọc-kết-quả)

## 1. Core Principles & Non-Negotiables
- **No Raw Layer-7 Application Payload (`SR-01`, `CR-06`)**: Strictly operates on L3/L4 flow metadata and L5/L6 cryptographic/session handshake metadata (TLS 1.3, X.509, SSH). Enforced via [`data/schemas/schema_allowlist.json`](data/schemas/schema_allowlist.json).
- **End-to-End Reasoning Chain**:
  $$\text{System Analysis} \rightarrow \text{Assets} \rightarrow \text{Threat Model} \rightarrow \text{Security Requirements} \rightarrow \text{Security Architecture} \rightarrow \text{Cryptographic Requirements} \rightarrow \text{Mechanisms} \rightarrow \text{Implementation} \rightarrow \text{Security Testing} \rightarrow \text{Evaluation}$$

---

## 2. System & Trust Boundary Architecture

Sơ đồ mô tả [kiến trúc đề xuất và các vùng tin cậy](report/system_trust_architecture.md). Bản demo hiện tại đọc dữ liệu ngoại tuyến qua Zeek, kết hợp Random Forest với bộ quy tắc phát hiện và mô phỏng phản ứng.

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
├── compose.yaml              # Các dịch vụ Docker Compose
├── docker/                   # Dockerfile, chương trình khởi chạy và thư viện Gemini
├── examples/zeek/            # 10 phiên mẫu để thử phân tích ngoại tuyến
├── input/                    # Dữ liệu do người dùng cung cấp
│   ├── pcap/                 # Tệp ghi lưu lượng mạng
│   └── zeek/                 # Log của một đợt quan sát
├── models/                   # Nơi Docker lưu mô hình sau khi huấn luyện
├── output/                   # Kết quả từng lần chạy Docker
├── data/
│   ├── lab_metadata/         # Dữ liệu Zeek có nhãn để huấn luyện và đánh giá
│   ├── manifests/            # Nhãn và thông tin kịch bản phòng lab
│   ├── public_loaders/       # Công cụ xử lý NF-UQ-NIDS-v2 và mẫu 1.500 dòng
│   └── schemas/              # Danh sách trường cho phép và kiểm tra quyền riêng tư
├── sensors/local.zeek        # Cấu hình trích xuất metadata từ PCAP
├── src/
│   ├── features/             # Đọc PCAP, ghép log Zeek và tính đặc trưng
│   ├── models/               # Mã nguồn mô hình, quy tắc và tổng hợp điểm
│   ├── hunting/              # Gom phiên thành sự cố, lập đồ thị và ánh xạ ATT&CK
│   ├── agent/                # Xác minh bằng chứng, đề xuất và diễn giải sự cố
│   ├── response/             # CLI, phê duyệt, mô phỏng phản ứng và kiểm tra lại
│   ├── evaluation/           # Huấn luyện, đánh giá và kiểm tra dữ liệu
│   └── utils/                # Cấu hình dùng chung
├── experiments/              # Notebook và chương trình chạy thực nghiệm
│   ├── configs/              # Các nhóm thí nghiệm và thứ tự chạy
│   ├── splits/               # Thống kê phân tập và mã kiểm tra dữ liệu
│   ├── ablations/            # Kết quả so sánh các nhóm đặc trưng Zeek
│   └── logs/                 # Kết quả huấn luyện và đánh giá tham chiếu
├── tests/                    # Kiểm thử từng thành phần
│   └── e2e/                  # Kiểm thử toàn bộ quy trình
├── report/                   # Báo cáo và đặc tả mô hình
│   └── final/                # Kết quả tham chiếu để đối chiếu khi chạy lại
├── pyproject.toml            # Cấu hình dự án Python
├── requirements.txt          # Thư viện và phiên bản tối thiểu
├── requirements-lock.txt     # Phiên bản dùng để tái lập môi trường CPU
├── .env.example              # Mẫu cấu hình Gemini
├── .dockerignore             # Tệp loại khỏi ngữ cảnh tạo image
├── .gitattributes            # Quy ước xử lý tệp trong Git
└── .gitignore                # Tệp cục bộ Git bỏ qua
```

Chọn **một cách chạy**. Docker đã tích hợp Zeek và TShark, phù hợp khi đầu vào là PCAP. Python cho phép chạy trực tiếp từng mô-đun. Các thư mục `models/` và `output/` ban đầu chỉ có tệp giữ chỗ. Python tạo thư mục `build/` khi chạy.

## 4. Chạy bằng Docker Compose

Trên Linux x86-64 hoặc WSL2 đã cài Docker và Compose, mở terminal tại thư mục chứa `compose.yaml`. Lần đầu cần Internet để tạo image. Dữ liệu mẫu đã có sẵn.

```bash
docker compose build
docker compose run --rm train
docker compose run --rm demo
```

Các lần sau chỉ cần chạy `docker compose run --rm demo`. Dịch vụ này dùng lại `models/release.joblib` và ghi kết quả vào `output/demo_<UTC>/`.

Để phân tích dữ liệu riêng, chọn **một** nguồn đầu vào.

| Dữ liệu trên máy | Lệnh |
|---|---|
| Tệp `input/pcap/capture.pcap` | `docker compose run --rm inference --pcap /input/pcap/capture.pcap` |
| Log trong `input/zeek/` | `docker compose run --rm inference --zeek-dir /input/zeek` |

[Hướng dẫn Docker](docker/README.md) trình bày cách đọc PCAP ngoài dự án, bật Gemini, kiểm thử và xử lý lỗi.

## 5. Chạy bằng Python

### Chuẩn bị mô hình

Chạy từ thư mục gốc dự án với Python 3.10 trên Linux hoặc WSL. Lệnh cuối huấn luyện mô hình từ [dữ liệu Zeek phòng lab](data/lab_metadata/README.md) và lưu vào `build/final/release.joblib`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m src.evaluation.final_demo
```

Khi mở terminal mới, chạy lại `source .venv/bin/activate`. Chỉ nạp tệp `.joblib` từ nguồn tin cậy.

### Phân tích Zeek log chưa gán nhãn

Chạy thử với [10 phiên mẫu](examples/zeek/). Để phân tích log mới, thay `examples/zeek` bằng `input/zeek`. Thư mục cần có `conn.log` và có thể bổ sung `ssl.log`, `ssh.log`, `x509.log`. Hệ thống đọc JSON Lines hoặc TSV Zeek có dòng `#fields`.

```bash
python -m src.response.demo_end_to_end \
  --zeek-dir examples/zeek --max-incidents 0 \
  --export-dir build/zeek-demo
```

### Phân tích tệp PCAP

Đặt tệp được phép phân tích tại `input/pcap/capture.pcap`. Cần cài Zeek và thêm vào `PATH` hoặc đặt biến `ZEEK_BIN` trỏ tới tệp thực thi. Có thể cài thêm TShark để kiểm tra checksum TCP.

```bash
python -m src.response.demo_end_to_end \
  --pcap input/pcap/capture.pcap --max-incidents 0 \
  --export-dir build/pcap-demo
```

Zeek trích xuất metadata theo [cấu hình sensor](sensors/local.zeek). Chương trình xóa log tạm sau khi đọc và giữ nguyên tệp PCAP gốc. Nếu có cảnh báo checksum TCP, có thể chạy lại với `--ignore-checksums` và chọn `--export-dir` khác để đối chiếu. Tùy chọn này chỉ áp dụng cho PCAP. Checksum sai có thể do gói bị hỏng hoặc được ghi trước khi card mạng hoàn tất tính checksum.

### Diễn giải bằng Gemini (tùy chọn)

Mặc định chương trình chạy ngoại tuyến. Khi bật Gemini, chương trình gửi bản tóm tắt sự cố đã thay địa chỉ IP bằng mã định danh tới API. Gemini chỉ diễn giải kết quả. Quyết định phản ứng vẫn do chính sách của hệ thống xác định. Ví dụ Bash dưới đây giới hạn ở một sự cố.

```bash
python -m pip install google-genai==2.33.0
read -rsp "Gemini API Key: " GEMINI_API_KEY
echo
export GEMINI_API_KEY
python -m src.response.demo_end_to_end \
  --zeek-dir examples/zeek --max-incidents 1 \
  --llm-provider gemini --llm-model gemini-3.6-flash \
  --llm-language vi --llm-timeout 90 --export-dir build/gemini-demo
unset GEMINI_API_KEY
```

## 6. Đọc kết quả

Sau khi phân tích log Zeek hoặc PCAP, mở `demo_summary.json` trong thư mục hiển thị ở cuối lần chạy. Với Docker, đường dẫn `/output/...` bên trong container tương ứng với `output/...` trong dự án.

| Tệp | Nội dung |
|---|---|
| `demo_summary.json` | Thống kê, diễn giải, quyết định phản ứng và kết quả kiểm tra lại |
| `incidents.json` | Toàn bộ sự cố, bằng chứng, kết quả xác minh và ánh xạ ATT&CK |
| `scored_sessions.parquet` | Điểm quy tắc, điểm mô hình và điểm tổng hợp của từng phiên |
| `audit_trail.json` | Nhật ký các quyết định trong bộ mô phỏng |
| `stage8_feedback.jsonl` | Phản hồi đã ghi nhận, có thể trống |

Mỗi sự cố gồm các phiên của cùng máy nguồn trong cửa sổ 5 phút. Trường `Host` hiển thị mã định danh thay cho địa chỉ IP. `Fusion alerts` đếm phiên đạt ngưỡng tổng hợp. `Agent flagged` còn tính các phiên kích hoạt quy tắc. Chỉ số `SYN-only` hiển thị `N/A` khi thiếu trường `history` của Zeek. Đồ thị giữ tối đa 50 phiên làm bằng chứng. Ánh xạ ATT&CK là giả thuyết về hành vi, chưa đủ để kết luận có xâm nhập.

`--max-incidents 1` chỉ chuyển sự cố có điểm cao nhất sang bước diễn giải và phản ứng. Giá trị `0` xử lý tất cả. Nếu không có phiên đạt ngưỡng, chương trình không gọi Gemini.

[Chạy lại thực nghiệm](experiments/README.md) · [Báo cáo và checklist](report/FINAL.md) · [Đặc tả mô hình](report/MODEL_CARDS.md) · [Thực nghiệm NF-UQ-NIDS-v2](data/public_loaders/README.md)
