# Topic 04: Agentic ML/DL for Metadata-Only TLS/SSH Threat Detection, Hunting & Response

Course: **NT219 / NT2205 — Cryptography and Applications**

## Môi trường và quy trình tái lập thực nghiệm trên CPU

Thực nghiệm sử dụng bộ dữ liệu Zeek đi kèm mã nguồn để huấn luyện và đánh giá mô hình Random Forest kết hợp với các quy tắc phát hiện. Quá trình xử lý diễn ra ngoại tuyến, không yêu cầu khóa API. [Báo cáo thực nghiệm](report/FINAL.md) trình bày phương pháp đánh giá và kết quả đối chiếu với các yêu cầu của đề tài. [Tài liệu mô hình](report/MODEL_CARDS.md) mô tả đặc trưng đầu vào, tham số huấn luyện và giới hạn áp dụng.

### Thiết lập môi trường và thực hiện thí nghiệm

Môi trường tham chiếu sử dụng Python 3.10 trên Linux. Trên Windows, các lệnh tương ứng có thể thực thi trong Windows Subsystem for Linux (WSL). Thư mục làm việc là thư mục gốc của dự án.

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

### Kết quả thực nghiệm

Các chương trình đánh giá ghi kết quả vào thư mục `build/final/`.

| Tệp | Nội dung |
|---|---|
| `summary.json` | Chỉ số đánh giá mô hình và thống kê sự cố |
| `incidents.json` | Bằng chứng, kết quả xác minh và đề xuất phản hồi cho từng sự cố. [Ví dụ về một sự cố](report/final/example.json) |
| `release.joblib` | Mô hình đã huấn luyện, danh sách đặc trưng sau mã hóa, trọng số, ngưỡng phân loại và bộ quy tắc |
| `experiments.json` | Kết quả các thí nghiệm bổ sung về khả năng tổng quát hóa và ảnh hưởng của việc thiếu dữ liệu |
| `response.json` | Kết quả đánh giá chính sách phản hồi trong môi trường mô phỏng |

Để bảo đảm an toàn, chỉ sử dụng tệp `.joblib` có nguồn gốc đã được xác minh. Thư mục [`report/final/`](report/final/) lưu kết quả tham chiếu của phiên bản cuối kỳ. Các tệp `report/week*` ghi nhận kết quả theo từng giai đoạn phát triển.

### Phạm vi dữ liệu và chế độ phát lại

Thực nghiệm trên Zeek có thể thực hiện độc lập với bộ dữ liệu NF-UQ-NIDS-v2. [Tài liệu NF-UQ-NIDS-v2](data/public_loaders/README.md) trình bày nguồn dữ liệu, điều kiện sử dụng và quy trình tái tạo các tập huấn luyện, xác thực và kiểm thử.

Chế độ phát lại sử dụng các sự cố đã lưu trong báo cáo tuần 9 để đánh giá quy trình phản hồi. Chế độ này không thực hiện lại bước phát hiện trên dữ liệu đầu vào.

```bash
python -m src.response.demo_end_to_end --week9-report report/week9_incident_evidence_graphs.json
```

## Phân tích Zeek log chưa gán nhãn

Chế độ `--zeek-dir` phân tích một đợt log đã ghi. Mô hình và quy tắc được nạp từ `build/final/release.joblib`. Nếu chưa có checkpoint, lệnh `python -m src.evaluation.final_demo` tạo tệp này một lần. Có thể chỉ định một checkpoint tin cậy khác bằng `--zeek-checkpoint`. Quá trình suy luận không đọc nhãn, manifest, tập huấn luyện hoặc báo cáo tuần 9.

### Dữ liệu đầu vào

Mỗi thư mục chứa log của một sensor trong cùng đợt quan sát. Định dạng hỗ trợ gồm JSON Lines (mỗi dòng một đối tượng) và TSV Zeek có dòng `#fields`, phân cách bằng tab. Đuôi tệp có thể là `.log`, `.jsonl` hoặc `.json`. Mỗi loại log chỉ có một tệp. Cấu hình thu thập tham khảo tại [sensors/local.zeek](sensors/local.zeek).

| Tệp | Vai trò |
|---|---|
| `conn.log` | Bắt buộc. Mỗi phiên TCP cần `ts`, `uid`, `proto`, `id.orig_h`, `id.resp_h`, `id.resp_p`, `conn_state`. Các bộ đếm byte, gói và thời lượng bị thiếu nhận giá trị 0. |
| `ssl.log` | Ghép theo UID để lấy phiên bản TLS, bộ mã, nhóm khóa và trạng thái bắt tay. |
| `ssh.log` | Ghép theo UID để lấy phiên bản SSH và thuật toán thương lượng. |
| `x509.log` | Ghép `cert_chain_fps` với `fingerprint` để xác định thông tin khóa và thời hạn. Khi thiếu danh sách chứng thư đã đăng ký, trạng thái tin cậy chưa xác định. |

Các phiên không ghép được TLS hoặc SSH chỉ có ngữ cảnh TCP. UID và địa chỉ được thay bằng mã giả riêng cho mỗi lần chạy. Các trường ngoài danh sách cho phép bị loại trước khi tính đặc trưng. Cửa sổ 300 giây được xác định theo thời gian Unix. Lần quan sát đầu tiên không đủ căn cứ để kết luận nguồn đã mở đường truy cập mới. Tập JSON trong `data/lab_metadata/` đã chuyển địa chỉ thành vai trò và cần manifest để tái tạo bằng `generate_lab`, nên không dùng trực tiếp làm log sensor.

### Chạy thử ngoại tuyến

[Ví dụ TLS/SSH](examples/zeek/) chứa 9 phiên SSH và 1 phiên TLS tổng hợp trong hai cửa sổ. Một cảnh báo vượt ngưỡng không đồng nghĩa với hành vi độc hại đã được xác minh. Dữ liệu này chỉ kiểm tra luồng xử lý, không dùng để đo độ chính xác.

```bash
python -m src.response.demo_end_to_end \
  --zeek-dir examples/zeek \
  --max-incidents 0 \
  --export-dir build/zeek-demo
```

### Phân tích log mới với Gemini

Môi trường Python 3.10 sử dụng gói tùy chọn `google-genai==2.33.0`. Khóa API được cấp qua biến môi trường `GEMINI_API_KEY`. Chế độ Gemini gửi bản tóm tắt bằng chứng đã ẩn danh và đề xuất của chính sách tới dịch vụ bên ngoài. Chế độ mặc định `offline` xử lý cục bộ. Khi dịch vụ không khả dụng, chương trình chuyển sang bản diễn giải cục bộ và giữ nguyên quyết định của chính sách.

```bash
python -m src.response.demo_end_to_end \
  --zeek-dir input/zeek \
  --llm-provider gemini --llm-model gemini-3.6-flash \
  --llm-language vi --llm-timeout 90 \
  --max-incidents 1 --export-dir build/zeek-run
```

Mô hình chấm điểm toàn bộ phiên TCP bằng Random Forest và bộ quy tắc, với trọng số và ngưỡng trong checkpoint. Agent điều tra các nhóm nguồn và cửa sổ có ít nhất một phiên đạt ngưỡng, kể cả các phiên lân cận dưới ngưỡng. Các kỹ thuật ATT&CK là giả thuyết có bằng chứng hành vi. Tần suất kết nối SSH không xác nhận kết quả đăng nhập. `--max-incidents` giới hạn số sự cố chuyển sang bước diễn giải và phản hồi theo điểm giảm dần (mặc định 5, giá trị 0 xử lý tất cả). Khi không có sự cố, chương trình không gọi Gemini.

Thư mục kết quả lưu điểm từng phiên trong `scored_sessions.parquet`, toàn bộ hồ sơ điều tra trong `incidents.json`, phần diễn giải và kết quả phản hồi trong `demo_summary.json`, nhật ký trong `audit_trail.json`. Mỗi lần chạy nên sử dụng thư mục kết quả riêng. `--interactive` cho phép phê duyệt trong mô phỏng. Hệ thống không thay đổi mạng thật.

Bước kiểm tra lại đối chiếu cảnh báo với cửa sổ tiếp theo có dữ liệu của cùng nguồn. Kết quả gồm `ALERTS_PERSIST`, `NO_ALERT_IN_NEXT_WINDOW` hoặc `NO_LATER_WINDOW`. Dữ liệu đã ghi không chứng minh tác động của thao tác mô phỏng. Tỷ lệ cảnh báo nhầm theo ngày trong [báo cáo](report/FINAL.md) cho thấy cần đánh giá lại trên dữ liệu độc lập trước khi áp dụng cho môi trường khác.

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
