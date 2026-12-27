# Topic 04 — Agentic ML/DL for Metadata-Only TLS/SSH Threat Detection, Hunting & Response

**Mật mã học và ứng dụng · NT219/NT2205**

Đồ án nghiên cứu khả năng phát hiện và điều tra mối đe dọa trong lưu lượng TLS/SSH dựa trên metadata luồng mạng (L3/L4) và thông tin bắt tay (L5/L6). Hệ thống không giải mã lưu lượng hoặc lưu nội dung ứng dụng (L7).

Thực nghiệm sử dụng [NF-UQ-NIDS-v2](data/public_loaders/README.md) để đánh giá trên dữ liệu luồng mạng và [dữ liệu Zeek phòng lab](data/lab_metadata/README.md) để khảo sát các đặc trưng TLS/SSH.

## Cài đặt và huấn luyện

Môi trường tham chiếu là Python 3.10 trên Linux hoặc WSL. Các lệnh sau chạy từ thư mục gốc của dự án.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m src.evaluation.final_demo
```

Lệnh cuối huấn luyện và đánh giá mô hình trên dữ liệu Zeek đi kèm. Các lần phân tích tiếp theo sử dụng lại `build/final/release.joblib`.

## Phân tích Zeek log chưa gán nhãn

Ví dụ dưới đây chạy ngoại tuyến với [10 phiên TLS/SSH mẫu](examples/zeek/). Để phân tích dữ liệu mới, thay `examples/zeek` bằng thư mục chứa `conn.log` và các tệp `ssl.log`, `ssh.log`, `x509.log` nếu có. Định dạng hỗ trợ gồm JSON Lines và TSV Zeek có dòng `#fields`.

```bash
python -m src.response.demo_end_to_end \
  --zeek-dir examples/zeek \
  --max-incidents 0 \
  --export-dir build/zeek-demo
```

Random Forest và bộ quy tắc chấm điểm từng phiên. Agent nhóm cảnh báo theo nguồn và cửa sổ 5 phút, xác minh bằng chứng, ánh xạ MITRE ATT&CK khi đủ căn cứ và đề xuất phản ứng. Hệ thống mô phỏng phản ứng, sau đó kiểm tra cảnh báo ở cửa sổ tiếp theo của cùng nguồn. Mọi thay đổi trên mạng thật đều nằm ngoài phạm vi demo.

Gemini là tùy chọn để diễn giải sự cố bằng tiếng Việt. Sau khi cài `google-genai==2.33.0` và thiết lập biến môi trường `GEMINI_API_KEY`, thêm `--llm-provider gemini --llm-model gemini-3.6-flash --llm-language vi --llm-timeout 90` vào lệnh trên. Chế độ này gửi tóm tắt sự cố đã ẩn danh đến Gemini.

## Kết quả

Trong `build/zeek-demo/`, `incidents.json` chứa bằng chứng và ánh xạ ATT&CK. Tệp `demo_summary.json` tổng hợp quyết định phản ứng và kết quả kiểm tra lại. Nhật ký xử lý được lưu trong `audit_trail.json`.

[Báo cáo và checklist](report/FINAL.md) · [Kiến trúc hệ thống](report/system_trust_architecture.md) · [Đặc tả mô hình](report/MODEL_CARDS.md)
