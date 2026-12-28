# Triển khai Topic 04 bằng Docker Compose

Môi trường tham chiếu là Linux x86-64 hoặc WSL2 có Docker Engine và Docker Compose. Các lệnh chạy từ thư mục chứa `compose.yaml`. Image sử dụng Python 3.10, PyTorch CPU, Zeek 9.0.1 và TShark. Lần build đầu cần kết nối Internet.

## Tái lập mô hình

```bash
docker compose build
docker compose run --rm train
docker compose run --rm demo
```

Dịch vụ `train` huấn luyện và đánh giá trên dữ liệu Zeek đi kèm. Sau khi hoàn thành, checkpoint mới thay thế `models/release.joblib`. Bản của từng lần huấn luyện được giữ trong `output/train_<UTC>/` cùng `summary.json` và `incidents.json`. Chỉ sử dụng checkpoint tin cậy do quy trình huấn luyện tạo ra.

Dịch vụ `demo` phân tích toàn bộ 10 phiên tổng hợp trong `examples/zeek/`. Ngoài chế độ kiểm thử, mỗi lần chạy ghi kết quả vào `output/<dịch vụ>_<UTC>/`. Với chế độ phân tích, `demo_summary.json` chứa kết quả phản ứng, `incidents.json` lưu bằng chứng, `scored_sessions.parquet` lưu điểm từng phiên và `audit_trail.json` ghi nhật ký quyết định.

## Dữ liệu mới

Đặt log Zeek trong `input/zeek/` hoặc PCAP trong `input/pcap/`. Mỗi lần chạy chỉ chọn một nguồn. Các dịch vụ phân tích gắn `input/` và `models/` ở chế độ chỉ đọc. Log chuyển đổi từ PCAP nằm trong thư mục tạm của container.

```bash
docker compose run --rm inference --zeek-dir /input/zeek --max-incidents 0
docker compose run --rm inference --pcap /input/pcap/capture.pcap --max-incidents 1
```

Để đọc một tệp ngoài repo mà không sao chép vào dự án, có thể gắn riêng tệp đó vào container.

```bash
docker compose run --rm -v "/duong/dan/traffic.pcap:/capture.pcap:ro" inference \
  --pcap /capture.pcap --max-incidents 1
```

TShark 4.4 trong image tách các gói có checksum một phần (`partial`). TShark 3.6 trên WSL có thể tính các gói này vào nhóm checksum sai. Khi TShark phát hiện checksum TCP sai, chạy thêm một lượt với `--ignore-checksums` để đối chiếu. Tùy chọn `--interactive` cho phép phê duyệt trong bộ mô phỏng. Các lệnh phân tích không can thiệp mạng thật.

## Diễn giải bằng Gemini

Chỉ dịch vụ `gemini` được cấp kết nối mạng và biến `GEMINI_API_KEY`. Bản tóm tắt metadata đã ẩn danh được gửi đến API. Nếu thiếu khóa hoặc API không phản hồi, chương trình sử dụng mẫu diễn giải cục bộ. Ví dụ dưới đây nhập khóa qua Bash và giới hạn ở một sự cố.

```bash
read -rsp "Gemini API Key: " GEMINI_API_KEY
echo
export GEMINI_API_KEY
docker compose run --rm gemini --zeek-dir /app/examples/zeek --max-incidents 1
unset GEMINI_API_KEY
```

Có thể thay `--zeek-dir /app/examples/zeek` bằng `--pcap /input/pcap/capture.pcap`. Mặc định dùng `gemini-3.6-flash`, tiếng Việt và thời gian chờ 90 giây. Compose có thể đọc biến từ `.env` cục bộ. Không công bố đầu ra cấu hình chứa giá trị biến môi trường.

## Thực nghiệm và kiểm thử

```bash
docker compose run --rm evaluate
docker compose run --rm test
docker compose run --rm test tests/test_zeek_inference.py
```

Dịch vụ `evaluate` chạy các thí nghiệm bổ sung trên tập lab và đánh giá chính sách phản ứng, xuất `experiments.json` và `response.json`. Các ca kiểm thử phụ thuộc checkpoint lịch sử hoặc tập NF-UQ đầy đủ có thể được bỏ qua khi thiếu dữ liệu bên ngoài.

## Quyền ghi trên Linux

Các dịch vụ chạy với UID và GID mặc định là 1000. Nếu tài khoản có mã khác và gặp lỗi quyền ghi, đặt biến trước khi chạy Compose.

```bash
export TOPIC04_UID="$(id -u)" TOPIC04_GID="$(id -g)"
```

Thư mục `models/` và `output/` phải cho phép tài khoản đó ghi dữ liệu. Image không chứa khóa API, tệp PCAP, checkpoint hoặc kết quả chạy của máy chủ.
