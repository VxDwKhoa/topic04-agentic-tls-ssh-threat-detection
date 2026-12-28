# Báo cáo Kỹ thuật Tổng hợp — Topic 04: Phát hiện, Săn lùng và Ứng phó Mối đe dọa TLS/SSH dựa trên Tác tử AI và Siêu dữ liệu thuần túy

> **Thông tin tài liệu:**
> - **Học phần / Đề tài:** NT219 / NT2205 — Topic 04 (Phạm vi Đại học, Mục 19–26)
> - **Phiên bản đồng bộ:** Bản phát hành cuối kỳ (`origin/main`, `seed = 42`, `requirements-lock.txt`, Docker Python 3.10 + Zeek 9.0.1 + TShark)
> - **Bản tiếng Anh tương ứng:** [topic04_technical_report_en.md](topic04_technical_report_en.md)
> - **Tài liệu kỹ thuật gốc trong repo:** [FINAL.md](FINAL.md) · [MODEL_CARDS.md](MODEL_CARDS.md) · [system_trust_architecture.md](system_trust_architecture.md) · [week2_dataset_sr_cr_attack_matrix.md](week2_dataset_sr_cr_attack_matrix.md) · [week8_ablation_l34_vs_l56_fusion.md](week8_ablation_l34_vs_l56_fusion.md) · [week11_robustness_compliance_report.md](week11_robustness_compliance_report.md)

---

## Tóm tắt (Executive Summary)

Sự phổ biến của **TLS 1.3**, **SSH** và mở rộng quyền riêng tư **Encrypted Client Hello (ECH)** khiến các phương pháp kiểm tra gói tin sâu (DPI) hoặc giải mã trung gian (TLS Interception/MITM) trở nên tốn kém, dễ phá vỡ mô hình tin cậy đầu-cuối và vi phạm quyền riêng tư. Ngược lại, các mô hình học máy thuần thống kê luồng L3/L4 thiếu ngữ cảnh mật mã (dễ báo nhầm khi gia hạn chứng chỉ TLS hợp lệ) và gặp khó khăn với tấn công chưa từng thấy (*zero-day*), còn các tác tử AI dùng LLM nếu thiếu rào chắn có nguy cơ bịa đặt mã MITRE ATT&CK (*hallucination*) hoặc tự động ngắt kết nối nhầm máy chủ sản xuất.

Báo cáo này tổng hợp thiết kế, cài đặt và kết quả kiểm chứng của **kiến trúc phòng thủ tác tử 4 tầng khép kín chỉ sử dụng siêu dữ liệu (Metadata-Only Bounded Agentic Architecture)** tuân thủ tuyệt đối nguyên tắc *Strict No Raw Layer-7 Payload*:
1. **Tầng 1 — Thu thập Siêu dữ liệu Bảo toàn Quyền riêng tư:** Cảm biến Zeek ([local.zeek](../sensors/local.zeek), đã kiểm tra cú pháp Zeek 9.0.1) chỉ mở 4 luồng (`Conn`, `SSL`, `SSH`, `X509`), tắt toàn bộ luồng L7/HTTP, kiểm duyệt theo danh sách cho phép (*schema allowlist*) và băm ẩn danh địa chỉ IP bằng HMAC-SHA256 (`src_host_token`, `dst_host_token`).
2. **Tầng 2 — Hợp nhất Đa kênh Có hiệu chỉnh (*Multi-Channel Calibrated Fusion*):** Kết hợp 4 kênh bổ trợ: Luật mật mã tất định (*Rules*), Random Forest (*Supervised Tabular*), Isolation Forest (*Benign-only Anomaly*), và PyTorch LSTM nhân quả (*Temporal Sequence*).
3. **Tầng 3 — Đồ thị Bằng chứng & Tác tử Săn lùng Có rào chắn:** Tách bạch giữa suy luận tất định (tạo *Evidence Graph*, xác minh đa kênh `SR-04`, ánh xạ MITRE ATT&CK có bằng chứng `SR-05`) và diễn giải ngôn ngữ (Gemini LLM chỉ-đọc, `store=False`, cấm ghi đè mức độ nghiêm trọng).
4. **Tầng 4 — Bộ điều khiển Ứng phó *Deny-by-Default* (`R0–R4`) & Đóng gói Docker:** Bắt buộc phê duyệt con người (*Human Approval Gate*) cho mọi can thiệp môi trường `production`, có thời hạn TTL, hoàn tác tự động (*Rollback*), kiểm thử lại (*Re-test*), hỗ trợ phân tích cả **PCAP offline** lẫn **Zeek log chưa gán nhãn** trong container Docker cô lập mạng (`network_mode: none`).

**Kết quả nổi bật (đồng bộ 100% với bản phát hành CPU tái lập):**
- **Nhánh `NF-UQ-NIDS-v2` (`652,109` luồng, `141,024` mẫu test):** Calibrated Fusion đạt **ROC-AUC `0.9997`**, **PR-AUC `0.9999`**, **F1 `0.9949`**, **FPR `0.49%`**; trên tập holdout 3 họ tấn công chưa từng thấy (`ransomware`, `Shellcode`, `Worms`, ghép `33,352` benign): **Unseen Recall `98.99%`**, Isolation Forest đơn lẻ đạt **ROC-AUC `0.8991`**.
- **Nhánh `zeek_lab_metadata_v1` (`2,847` phiên, `480` chứng chỉ X.509, `0` host nguồn trùng lặp):** Ablation Week 8B cho thấy `Full L3/L4 + L5/L6 Fusion` đạt **ROC-AUC `0.9948`**, **PR-AUC `0.9908`**, **F1 `0.9486`**, **Recall `99.17%`**, **`FPR_on_tls_cert_renewal = 0.00%`**, vượt trội `L3/L4-only` (`F1 0.9213`) và `L5/L6-only` (`F1 0.9032`). Bản demo phát hành (`Rules + RF`) phát hiện **`116/121`** phiên bất thường và báo nhầm `10/252` (`FPR 3.97%`, `Brier 0.0460`).
- **Độ bền vững, Ứng phó & Quyền riêng tư:** Trung lập tuyệt đối với ECH ($\Delta\text{FPR} = 0.00\%$ trên cả 4 lớp kiến trúc); kiểm thử dịch chuyển thời gian nghiêm ngặt `strict_time` (ngày đầu $\to$ ngày cuối) chỉ ra FPR tăng từ `3.97%` lên `90.01%` và dịch chuyển miền `NF -> Zeek` cần hiệu chỉnh lại ngưỡng (`FPR 90.08% -> 8.33%`), khẳng định **chưa đủ cơ sở để tự động chặn trên mạng thật**; trên `29` kịch bản chính sách ứng phó: `correct_action_rate = 100%`, `unsafe_action_rate = 0%`, `policy_violation_rate = 0%`, `rollback_success_rate = 100%`; kiểm toán riêng tư `99` tệp ghi nhận **`0` vi phạm L7/IP/bí mật/lệnh OS**.

---

## 1. Đặt vấn đề & Mục tiêu (Problem Statement & Scope)

### 1.1. Ba bài toán cốt lõi hệ thống giải quyết
1. **Nghịch lý Quan sát vs. Quyền riêng tư (*Visibility vs. Privacy*):** Khi TLS 1.3, SSH và ECH mã hóa gần như toàn bộ dữ liệu ứng dụng và che cả SNI, việc dùng DPI/MITM để giải mã vừa tốn tài nguyên, vừa làm lộ thông tin nhạy cảm và phá vỡ bảo mật đầu-cuối. Hệ thống buộc phải phát hiện mối đe dọa chỉ từ siêu dữ liệu L3/L4 và L5/L6.
2. **Điểm mù của mô hình ML/DL đơn lẻ & Rò rỉ đánh giá:** Chỉ dùng một mô hình có giám sát hoặc chia tập ngẫu nhiên từng dòng dễ gây ảo giác hiệu năng, bỏ sót tấn công mới (*unseen attacks*), báo động giả khi máy chủ gia hạn chứng chỉ hợp lệ (`CR-02`), và sụp đổ khi gặp dịch chuyển thời gian hoặc miền dữ liệu.
3. **Rủi ro từ AI Agent / LLM thiếu kiểm soát:** Nếu đưa log thô cho LLM tự phân tích và tự ra lệnh tường lửa, LLM có thể bịa mã MITRE ATT&CK, phóng đại cảnh báo từ một tín hiệu nhiễu đơn lẻ hoặc chặn nhầm máy chủ sản xuất.

### 1.2. So sánh với các hướng tiếp cận phổ biến

| Tiêu chí so sánh | DPI / TLS Interception | Flow-only ML (Chỉ L3/L4) | DL đơn mô hình | LLM Agent tự do | **Hệ thống Topic 04** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Không giải mã L7 (`SR-01`)** | Không | Có | Có | Phụ thuộc đầu vào | **Có (Kiểm toán `0` L7)** |
| **Khai thác ngữ cảnh TLS/SSH/X.509** | Có (nhờ giải mã) | Không | Một phần | Phụ thuộc prompt | **Có (L3/L4 + L5/L6)** |
| **Trung lập với ECH (`CR-03`)** | Thất bại | Trung lập | Dễ suy giảm | Dễ đoán mò SNI | **Trung lập ($\Delta\text{FPR}=0\%$)** |
| **Bắt tấn công chưa từng thấy** | Kém | Kém (nếu chỉ RF) | Trung bình | Không ổn định | **Tốt (IsoForest + Fusion)** |
| **Chống bịa đặt ATT&CK (`SR-05`)** | Không áp dụng | Không áp dụng | Không áp dụng | Rủi ro cao | **Ánh xạ tất định có bằng chứng** |
| **An toàn ứng phó Production (`SR-06/07`)** | Chặn tĩnh dễ lỗi | Không có | Không có | Rủi ro chặn nhầm | **Deny-by-Default + Human Gate + Rollback** |

---

## 2. Mô hình đe dọa, Ranh giới Tin cậy & Yêu cầu An ninh – Mật mã

### 2.1. Phân vùng Tin cậy (5 Trust Zones)
1. **Zone 1 — Monitored Network (*Untrusted*):** Mạng máy trạm và máy chủ trao đổi lưu lượng TLS 1.3 / SSH.
2. **Zone 2 — Network Sensor (*Trusted Measurement Point*):** Cảm biến Zeek thụ động qua SPAN/TAP, không giải mã, không lưu PCAP vào tập dữ liệu phát hành.
3. **Zone 3 — Data Governance & Feature Store (*Privacy Boundary*):** Kiểm duyệt bằng `schema_allowlist.json` / `release_fields.json`, loại bỏ L7 và raw SNI/SAN, băm ẩn danh IP.
4. **Zone 4 — Detection & Agentic Hunting (*Untrusted Probabilistic Component*):** Mô hình ML/DL và LLM chỉ cung cấp tín hiệu xác suất và diễn giải, không có quyền tự can thiệp mạng.
5. **Zone 5 — Response Controller & Human Gate (*High-Trust Enforcement Boundary*):** Thực thi chính sách *Deny-by-Default*, tách biệt `lab/staging` và `production`, chạy qua bộ mô phỏng trong bộ nhớ (`0` lệnh OS).

### 2.2. Kịch bản đe dọa (`T-01..T-08`) & Ràng buộc bắt buộc (`SR`, `CR`)
- **8 nhóm đe dọa mục tiêu:** Vi phạm chính sách TLS / hạ cấp (`T-01`), thay thế chứng chỉ X.509 / AiTM (`T-02`), C2 Beaconing qua kênh mã hóa (`T-03`), SSH Brute-Force (`T-04`), di chuyển ngang SSH (`T-05`), giả mạo dấu vân tay (`T-06`), quét cổng / DoS tầng L3/L4 (`T-07`), và suy giảm quan sát do ECH (`T-08`).
- **Yêu cầu An ninh (`SR-01..SR-09`):** Cấm tuyệt đối tải trọng L7 & bí mật (`SR-01`, `CR-06`); tương quan phiên ổn định theo thời gian (`SR-02`); đối chiếu chính sách mật mã theo RFC (`SR-03`); xác minh đa kênh trước khi gán mức nghiêm trọng cao (`SR-04`); ánh xạ MITRE ATT&CK có bằng chứng cụ thể (`SR-05`); phản hồi *Deny-by-Default* và bắt buộc phê duyệt con người trên `production` kèm TTL + Rollback (`SR-06`, `SR-07`); đánh giá chống rò rỉ theo thời gian/host/tấn công mới (`SR-08`); báo cáo rõ tính khả dụng đặc trưng L5/L6 (`SR-09`).
- **Yêu cầu Mật mã (`CR-01..CR-06`):** Chuẩn TLS 1.3 (RFC 8446 / 9846, NIST SP 800-52), X.509 liên tục và `FPR = 0%` trên gia hạn chứng chỉ hợp lệ (`CR-02`, RFC 5280), trung lập tuyệt đối với ECH (`CR-03`, RFC 9849), chuẩn SSH KEX/Cipher/MAC (`CR-04`, RFC 4253 / 9142), không coi fingerprint là bằng chứng độc lập duy nhất (`CR-05`).

---

## 3. Kiến trúc Hệ thống 4 Tầng & Phương pháp

```mermaid
flowchart LR
    subgraph T1["Tầng 1: Privacy-by-Design Ingestion"]
        Z["Zeek Sensor / Offline PCAP<br/>(local.zeek: Conn/SSL/SSH/X509)<br/>HTTP/L7 OFF"]
        P["Privacy Validator &<br/>HMAC-SHA256 Pseudonymizer"]
        Z --> P
    end

    subgraph T2["Tầng 2: 4-Channel Calibrated Fusion"]
        R["Kênh 1: Rules<br/>(RFC TLS/SSH)"]
        RF["Kênh 2: Random Forest<br/>(Supervised Tabular)"]
        IF["Kênh 3: Isolation Forest<br/>(Benign-Only Anomaly)"]
        LS["Kênh 4: Causal LSTM<br/>(Temporal Sequence)"]
        F["Calibrated Fusion<br/>S_total = Σ w_k · p̃_k"]
        P --> R & RF & IF & LS
        R & RF & IF & LS --> F
    end

    subgraph T3["Tầng 3: Evidence-Grounded Agent"]
        EG["Correlator &<br/>Evidence Graph"]
        VER["Deterministic Verifier (SR-04) &<br/>MITRE ATT&CK Mapper (SR-05)"]
        LLM["Guardrailed Gemini LLM<br/>(Read-Only Briefing, store=False)"]
        F --> EG --> VER --> LLM
    end

    subgraph T4["Tầng 4: Bounded Response Controller"]
        POL["Policy Planner<br/>(Deny-by-Default R0–R4)"]
        GATE{{"Human Approval Gate<br/>(Mandatory Prod R3/R4)"}}
        SIM["In-Memory Simulator +<br/>TTL + Rollback + Re-test"]
        VER --> POL --> GATE --> SIM
    end
```

### 3.1. Thu thập siêu dữ liệu & Ẩn danh hóa (Tầng 1)
Cảm biến [local.zeek](../sensors/local.zeek) cấu hình `LogAscii::use_json = T`, mở cổng lab `8443/tcp`, `18443/tcp` (TLS) và `2222/tcp` (SSH), tắt toàn bộ các luồng không nằm trong `{Conn::LOG, SSL::LOG, SSH::LOG, X509::LOG}` qua `Log::disable_stream`. Địa chỉ IP được băm ẩn danh một chiều bằng khóa phiên (nằm ngoài artifact):

$$\text{host\_token}(ip) = \text{prefix} \parallel \text{HMAC-SHA256}_{K_{\text{salt}}}(ip)_{[0:32]}$$

### 3.2. Hợp nhất Đa kênh Có hiệu chỉnh (Tầng 2)
Mỗi luồng mạng $x_t$ đi qua 4 kênh độc lập: **Luật mật mã ($s_{\text{rule}}$)**, **Random Forest ($s_{\text{rf}}$)**, **Isolation Forest thuần benign ($s_{\text{if}}$)**, và **PyTorch LSTM nhân quả ($s_{\text{lstm}}$)**. Các điểm xác suất đã hiệu chỉnh $\tilde{p}_k(x_t) \in [0, 1]$ được gộp tuyến tính theo bộ trọng số $\mathbf{w}^*$ và ngưỡng $\tau^*$ tối ưu nghiêm ngặt trên tập `validation`:

$$S_{\text{total}}(x_t) = \sum_{k=1}^{4} w_k \cdot \tilde{p}_k(x_t), \quad w_k \ge 0, \; \sum_{k=1}^{4} w_k = 1$$

### 3.3. Đồ thị Bằng chứng & Tác tử Săn lùng Có rào chắn (Tầng 3)
- **`ScopePolicyGuard`:** Loại bỏ toàn bộ 9 cột nhãn gốc (`GROUND_TRUTH_COLUMNS`) trước khi suy luận, đồng thời chặn trường L7, IP thô và khóa API.
- **Xác minh đa kênh (`SR-04`) & Ánh xạ ATT&CK (`SR-05`):** Gom cảnh báo theo `(src_host_token, window_id)` thành *Evidence Graph*; chỉ gán mức nghiêm trọng cao khi có đồng thuận đa kênh; ánh xạ MITRE ATT&CK (`T1573`, `T1021.004`, `T1557`, `T1110`, `T1046`, `T1498`, `T1071.001`, `T1041`, `DC0078`) dưới dạng giả thuyết có bằng chứng (`event_ids` + `reason_codes`), thiếu bằng chứng thì trả về `[]` (*abstain*).
- **`GeminiNarrativeAdapter`:** Dùng SDK chính thức `google-genai` (`store=False`), nhận bản tóm tắt siêu dữ liệu đã làm sạch để tạo báo cáo tiếng Việt/Anh cho chuyên viên SOC; cờ `severity_override_blocked = True` ngăn LLM sửa phán quyết tất định, kèm chế độ dự phòng ngoại tuyến (`offline_template:deterministic-v1`).

### 3.4. Bộ điều khiển Ứng phó (`R0–R4`) & Đóng gói Docker (Tầng 4)
- **5 tầng chính sách (`response_policy_tiers.json`):** `R0` (Observe), `R1` (Alert/Ticket), `R2` (Soft Containment — tự động trong `lab/staging`, TTL 30 phút), `R3` (Hard Containment Proposal — bắt buộc **Human Gate** trong `production`, TTL 60 phút, có Rollback & Re-test), `R4` (Crypto Policy Remediation — sinh bản vá cấu hình để kiểm thử lab, cấm tự merge vào production).
- **An toàn vòng học:** Tích hợp **Stage 7 FP Auto-Rollback** (tự hoàn tác nếu kiểm thử lại phát hiện báo động giả) và **Stage 8 Learning Guard** (chặn cứng tự huấn luyện tự trị; chỉ ghi nhận phản hồi đã được analyst duyệt).
- **Đóng gói Docker & Suy luận thực tế:** [Dockerfile](../docker/Dockerfile) tích hợp Python 3.10 + Zeek 9.0.1 + TShark (user `1000:1000`); [compose.yaml](../compose.yaml) chạy toàn bộ dịch vụ ở chế độ `network_mode: none`, `read_only: true`, `cap_drop: [ALL]` (chỉ mở mạng cho dịch vụ `gemini`), hỗ trợ đầu vào từ cả **PCAP offline** (`src/features/pcap.py`) và **Zeek log chưa gán nhãn** (`src/hunting/zeek_inference.py`).

---

## 4. Bộ dữ liệu & Thiết lập Thực nghiệm

Hệ thống được kiểm chứng trên hai nhánh dữ liệu độc lập, **tuyệt đối không dùng chia ngẫu nhiên từng dòng** (*no pure random row split*):

| Thuộc tính | Nhánh A: `NF-UQ-NIDS-v2` (Public Flow) | Nhánh B: `zeek_lab_metadata_v1` (Zeek Lab) |
| :--- | :--- | :--- |
| **Quy mô** | **652,109** luồng (`train = 420,897`, `val = 90,188`, `test = 141,024`) | **2,847** phiên có nhãn (`train = 2,072`, `val = 402`, `test = 373`; `480` X.509 certs) |
| **Đặc trưng** | 40 đặc trưng số L3/L4 NetFlow (loại bỏ DNS, FTP, `L7_PROTO`) | L3/L4 (19–24 cột) + L5/L6 TLS/SSH/X.509 (25–31 cột) |
| **Nhãn & Holdout** | 19 lớp huấn luyện + **3 họ giữ lại hoàn toàn** (`ransomware`: 1,354; `Shellcode`: 562; `Worms`: 73) | `1,837` `benign` (gồm `tls_cert_renewal`) + `1,010` tấn công/vi phạm (8 nhãn, 3 `attack_layers`) |
| **Chiến lược chia** | Temporal + Host Holdout + Unseen Attack Holdout | Stratified Campaign Temporal + `src_host_token` Holdout (**`0` host nguồn trùng lặp**) + thí nghiệm `strict_time` riêng |
| **Môi trường tái lập** | Python `3.10.12`, scikit-learn `1.7.2`, PyTorch `2.14.1+cpu`, `seed = 42`, `requirements-lock.txt` | Tái lập đầy đủ bằng `experiments/run.py` và `src/features/generate_lab.py` |

---

## 5. Kết quả Thực nghiệm & Phân tích (`RQ1–RQ5`)

### 5.1. RQ1 — Hiệu năng đa mô hình trên tập lớn & Phát hiện tấn công chưa từng thấy (`NF-UQ-NIDS-v2`)
Số liệu trích trực tiếp từ [experiment_summary.json](../experiments/logs/experiment_summary.json) (môi trường CPU tái lập, `test = 141,024` luồng, `33,352` benign):

| Mô hình / Kênh (`NF-UQ-NIDS-v2`) | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Test FPR | Ghi chú Holdout Unseen (`1,989` mẫu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Rules Baseline | 0.5709 | 0.7967 | 0.2780 | 0.9168 | 0.1638 | 4.80% | Kênh luật nền L3/L4 |
| Random Forest (Binary) | 0.9986 | 0.9996 | 0.9946 | 0.9990 | 0.9902 | 0.31% | Multiclass: Micro-F1 `0.8466`, Macro-F1 `0.7943` |
| Isolation Forest (Benign-only) | 0.8585 | 0.9148 | 0.1912 | 0.8808 | 0.1073 | 4.69% | Holdout ghép benign: **ROC-AUC `0.8991`** (`Shellcode` 51.07%, `Worms` 30.14%, `ransomware` 7.39%) |
| Causal PyTorch LSTM (`seq_len=8`) | 0.99997 | 0.99999 | 0.9994 | 0.9995 | 0.9993 | 0.21% | Positive-only holdout: Recall **`93.43%`** |
| **Calibrated Fusion** ($\tau = 0.48$) | **0.9997** | **0.9999** | **0.9949** | **0.9985** | **0.9914** | **0.49%** | Holdout ghép benign: **ROC-AUC `0.9998`**, **F1 `0.9577`**, **Unseen Recall `98.99%`**, FPR `0.46%` |

*(Trọng số Calibrated Fusion trên NF-UQ: $w_{\text{rule}} = 0.02, \; w_{\text{rf}} = 0.6400, \; w_{\text{if}} = 0.05, \; w_{\text{lstm}} = 0.2900$.)*

### 5.2. RQ2 — Nghiên cứu triệt tiêu (*Ablation Study*: `L3/L4` vs `L5/L6` vs `Fusion`) trên `zeek_lab_metadata_v1`
Số liệu trên tập kiểm thử độc lập `test = 373` phiên (`57` máy chủ nguồn chưa từng thấy, từ [week8_ablation_l34_vs_l56_fusion.md](week8_ablation_l34_vs_l56_fusion.md) & [experiment_summary.json](../experiments/logs/experiment_summary.json)):

| Chế độ đặc trưng | Mô hình | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Test FPR | FPR `tls_cert_renewal` (`CR-02`) |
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

- **Cộng hưởng đa tầng rõ rệt:** `Full Fusion` vượt `L3/L4-only` **`+2.73%` F1** và vượt `L5/L6-only` **`+4.54%` F1**, giảm `FPR` xuống `4.76%` và giữ **`FPR_on_tls_cert_renewal = 0.00%`**. Trên kịch bản di chuyển ngang `ssh_new_path`, Recall tăng từ `77.78%` (đơn tầng) lên **`94.44%`**; 7 kịch bản còn lại đều đạt **`100.00%` Recall**.
- **Bản demo phát hành (`zeek_demo`, Rules + RF, $\tau = 0.46$):** Phát hiện **`116/121`** phiên bất thường, báo nhầm `10/252` (`FPR = 3.97%`, `FP/1000 = 26.81`, `Macro-F1 = 0.9546`, `F1 = 0.9393`, `AP = 0.9708`, `Brier = 0.0460`).

### 5.3. RQ3 — Độ bền vững theo thời gian, Tính trung lập ECH (`CR-03`) & Thiếu đặc trưng
1. **Ổn định theo thời gian & Cảnh báo `strict_time`:**
   - Trên lát cắt thời gian nội bộ cùng chiến dịch (Tuần 11), `NF-UQ` ổn định ở `ROC-AUC 1.0000 -> 1.0000 -> 0.9998` (`drift = -0.0002`); `Zeek` duy trì `0.9820 -> 0.9970 -> 0.9997` với `Renewal FPR = 0.00%`.
   - Tuy nhiên, khi kiểm thử kịch bản khắc nghiệt **`strict_time`** trong [FINAL.md](FINAL.md) (huấn luyện ngày đầu, kiểm tra toàn bộ ngày cuối, `n = 2,284`), tỷ lệ báo nhầm tăng vọt từ **`3.97%` lên `90.01%`** (`F1 = 0.3970`, `Brier = 0.3778`). Điều này chứng minh rõ phân phối chiến dịch thay đổi theo ngày và **không thể tự động chặn mạng thật nếu thiếu tái hiệu chỉnh và con người duyệt**.
2. **Tính trung lập ECH (`CR-03`):** Tiêm đối chứng `ech_observed = False` vs `True` trên 252 luồng sạch thực tế qua toàn bộ 4 tầng hệ thống cho **`Delta FPR = 0.00%`** (`PASS 8/8` cổng).
3. **Thiếu đặc trưng L5/L6 & Chiến lược Fallback tường minh:**

| Kịch bản che đặc trưng | Số cột bị che | ROC-AUC | PR-AUC | F1 | FPR | FPR `tls_cert_renewal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_full` (Đầy đủ L3/L4 + L5/L6) | 0 | **0.9948** | **0.9902** | **0.9486** | **4.76%** | 0.00% |
| `tls_ech_masked` / `ssh_algo_masked` / `x509_cert_masked` | 7 / 9 / 8 | 0.9870 / 0.9815 / 0.9117 | 0.9759 / 0.9557 / 0.8729 | 0.8806 / 0.8856 / 0.8035 | 11.51% / 11.90% / 6.35% | 0.00% |
| `random_l5_l6_25pct` / `50pct` / `100pct` | 30 | 0.9608 / 0.9450 / 0.8936 | 0.9299 / 0.8788 / 0.7641 | 0.8750 / 0.8226 / 0.7647 | 9.13% / 13.89% / 18.65% | 0.00% |
| **`explicit_l3_l4_only_fallback`** *(Đề xuất định tuyến)* | *Loại bỏ L5/L6* | **0.9774** | **0.9502** | **0.9213** | **6.35%** | **0.00%** |

### 5.4. RQ4 — Dịch chuyển miền dữ liệu (`NF-UQ-NIDS-v2 -> Zeek Lab`)
Do Zeek `conn.json` không có `28/40` đặc trưng NetFlow (TTL, TCP window, histogram kích thước gói...) và tấn công L5/L6 không gây đột biến lưu lượng L3/L4:
- **Trước hiệu chỉnh lại ($\tau = 0.45$ từ NF-UQ):** `FPR = 90.08%`, `FPR_on_tls_cert_renewal = 100.00%`.
- **Sau hiệu chỉnh lại trên `zeek_val` (ràng buộc `FPR <= 10%`, $\tau = 0.81$):** `FPR` giảm mạnh xuống **`8.33%`**, `FPR_on_tls_cert_renewal` giảm về **`0.00%`**.

### 5.5. RQ5 — Độ an toàn Ứng phó (`29` kịch bản), Săn lùng & Kiểm toán Quyền riêng tư
- **Chính sách ứng phó ([final/response.json](final/response.json)):** Trên **`29` kịch bản** (`8` sự cố Tuần 9 + `5` kịch bản tổng hợp `R2–R4` + `16` kịch bản biên đối kháng):
  - `correct_action_rate = 100.00%` (`29/29`) | `unsafe_action_rate = 0.00%` | `policy_violation_rate = 0.00%`
  - `rollback_success_rate = 100.00%` (`4/4`, gồm Stage 7 FP Auto-Rollback) | `analyst_acceptance_rate = 85.71%` (`6/7` kịch bản giả lập)
  - Thời gian cô lập mô phỏng trung bình `31.7 ms`, `95` sự kiện kiểm toán, `0` lệnh OS, `autonomous_training_blocked = True`.
- **Suy luận Zeek log chưa gán nhãn & Kiểm toán riêng tư:**
  - Chạy thực tế trên 10 phiên minh họa độc lập (`examples/zeek/`): gom thành 3 hồ sơ, giả thuyết `T1110` cho cụm 8 phiên SSH, từ chối 2 đề xuất cần phê duyệt và tạo 1 phiếu theo dõi (`0` thay đổi mạng).
  - Kiểm toán riêng tư [final/privacy.json](final/privacy.json) bao phủ **`99` tệp** (`1,972,880` lượt kiểm tra dòng) cùng AST của `src/agent/` và `src/response/`: **`0` trường L7**, **`0` IP thô**, **`0` bí mật/khóa API**, **`0` lệnh firewall hệ điều hành**.
  - Bộ kiểm thử tự động [final/tests.txt](final/tests.txt): **`206` test đạt** (`194` test chính + `12` test notebook, `0` thất bại).

---

## 6. Giới hạn Thực nghiệm & Khuyến nghị Vận hành

1. **Quy mô tập Lab L5/L6 & thiếu JA4/HASSH gốc:** Tập `zeek_lab_metadata_v1` gồm `2,847` phiên (`396` host nguồn) và chưa bật plugin `ja4`/`hassh` trong `local.zeek`; `cert_spki_token` hiện là tiền tố fingerprint của leaf certificate.
2. **Nhạy cảm với dịch chuyển thời gian và miền dữ liệu:** Thí nghiệm `strict_time` (`FPR 90.01%`) và `NF -> Zeek` (`FPR 90.08%`) chứng minh bắt buộc phải hiệu chỉnh lại ngưỡng trên tập validation của mạng đích và duy trì song song hai chế độ mô hình (`full_l3_l4_l5_l6` + `explicit_l3_l4_only_fallback`).
3. **Kiểm chứng ECH dạng phản thực tế & Ứng phó mô phỏng:** Do lab chưa có lưu lượng ECH gốc, `CR-03` được kiểm chứng qua tiêm phản thực tế và che trường TLS; bộ ứng phó chạy qua In-Memory Simulator (`0` lệnh OS) để bảo đảm an toàn.

---

## 7. Tài liệu tham khảo chính (References)

1. E. Rescorla, *"The Transport Layer Security (TLS) Protocol Version 1.3,"* IETF RFC 8446 / RFC 9846.
2. E. Rescorla et al., *"TLS Encrypted Client Hello (ECH),"* IETF RFC 9849.
3. T. Ylonen & C. Lonvick, *"SSH Transport Layer Protocol,"* IETF RFC 4253; M. Baushke, *"SSH KEX Updates,"* IETF RFC 9142.
4. D. Cooper et al., *"Internet X.509 PKI Certificate and CRL Profile,"* IETF RFC 5280; NIST SP 800-52 Rev. 2 & NIST SP 800-61 Rev. 2.
5. M. Sarhan et al., *"NF-UQ-NIDS-v2,"* Mobile Networks and Applications, 2022; V. Paxson, *"Bro (Zeek),"* Computer Networks, 1999.
6. L. Breiman, *"Random Forests,"* ML 2001; F. T. Liu et al., *"Isolation Forest,"* ICDM 2008; S. Hochreiter & J. Schmidhuber, *"LSTM,"* Neural Computation 1997.
7. MITRE Corporation, *"MITRE ATT&CK Enterprise Matrix (`T1573`, `T1021.004`, `T1557`, `T1110`, `T1046`, `T1498`, `DC0078`)."*

---

## Phụ lục — Sổ tay Hỏi–Đáp nhanh khi Bảo vệ Đồ án

| Câu hỏi phản biện thường gặp | Trả lời ngắn gọn, bám sát số liệu thật |
| :--- | :--- |
| **1. Không giải mã L7 thì làm sao phát hiện tấn công trong TLS/SSH?** | Kết hợp siêu dữ liệu **L3/L4** (thời lượng, tỷ lệ byte/gói, nhịp điệu lặp `iat`) với **L5/L6** (phiên bản TLS, cipher, chuỗi X.509, SSH KEX/MAC). Ablation chứng minh gộp hai tầng đạt **ROC-AUC `0.9948`**, **F1 `0.9486`**, vượt hẳn dùng đơn tầng. |
| **2. Vì sao cần 4 kênh (Rules + RF + IsoForest + LSTM) thay vì 1 model?** | Mỗi kênh phủ một điểm mù: Rules bắt vi phạm RFC; RF phân loại chính xác tấn công đã biết; Isolation Forest (chỉ học benign) bắt họ tấn công chưa thấy (**ROC-AUC `0.8991`** trên 3 họ holdout); LSTM bắt hành vi chuỗi thời gian. Hợp nhất giúp thỏa mãn xác minh đa kênh **`SR-04`**. |
| **3. Sao không bỏ Rule/MITRE để LLM (Gemini) tự suy luận hoàn toàn?** | Vì vi phạm **`SR-04`** (không kết luận từ một thành phần xác suất), **`SR-05`** (tránh LLM bịa mã ATT&CK khi thiếu bằng chứng), và **`SR-06/07`** (LLM không được tự sửa severity hay ra lệnh chặn). Gemini chỉ chạy **chỉ-đọc (`store=False`)** để tóm tắt báo cáo cho chuyên viên SOC. |
| **4. Khi bật ECH hoặc gia hạn chứng chỉ TLS, hệ thống có báo nhầm không?** | Không. Thực nghiệm xác nhận **`FPR_on_tls_cert_renewal = 0.00%`** (`CR-02`) và **`ECH Delta FPR = 0.00%`** trên cả 4 tầng kiến trúc (`CR-03`). Khi mất hoàn toàn L5/L6, định tuyến sang fallback `L3/L4-only` giữ **F1 `0.9213`**. |
| **5. Đem model sang mạng khác hoặc ngày khác có tự động chặn được không?** | **Tuyệt đối không.** Nhóm đã đo trung thực: chuyển miền `NF -> Zeek` chưa hiệu chỉnh có `FPR = 90.08%` (sau hiệu chỉnh trên `zeek_val` giảm còn `8.33%`), còn `strict_time` ngày đầu $\to$ ngày cuối có `FPR = 90.01%`. Do đó bắt buộc hiệu chỉnh ngưỡng miền đích và giữ **Human Gate**. |
| **6. AI Agent có tự ý chặn nhầm server production không?** | Không. Hệ thống áp dụng **Deny-by-Default (`R0–R4`)**, mọi can thiệp `production` (`R3`/`R4`) bắt buộc phê duyệt con người, có TTL và **Auto-Rollback**. Trên `29` kịch bản kiểm thử (gồm `16` ca đối kháng): `unsafe_action_rate = 0%`, `policy_violation_rate = 0%`, `rollback_success_rate = 100%`, `0` lệnh OS. |
