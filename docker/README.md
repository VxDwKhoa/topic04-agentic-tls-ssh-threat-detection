# Chạy Topic 04 bằng Docker Compose

Môi trường tham chiếu là Linux x86-64 hoặc WSL2 có Docker Engine và Docker Compose. Các lệnh dưới đây dùng Bash và chạy từ thư mục chứa [compose.yaml](../compose.yaml). Image đã tích hợp Python 3.10, PyTorch CPU, Zeek 9.0.1 và TShark.

## 1. Chạy thử với dữ liệu mẫu

Lần đầu cần kết nối Internet để tạo image. Hai bước huấn luyện và phân tích mẫu chạy ngoại tuyến.

```bash
docker compose build
docker compose run --rm train
docker compose run --rm demo
```

- `train` huấn luyện trên [dữ liệu Zeek có nhãn](../data/lab_metadata/README.md). Khi hoàn tất, mô hình mới thay thế `models/release.joblib`. Bản sao cùng `summary.json` và `incidents.json` nằm trong `output/train_<UTC>/`.
- `demo` phân tích [dữ liệu mẫu](../examples/zeek/). Kết quả tham chiếu gồm **10 phiên** (9 SSH, 1 TLS) và **3 sự cố**. Dòng `[DONE]` cho biết quá trình đã kết thúc.

Các lần sau có thể chạy ngay `demo`, `inference` hoặc `gemini` với mô hình đã lưu. Chỉ sử dụng mô hình từ nguồn tin cậy.

## 2. Phân tích dữ liệu riêng

Các dịch vụ phân tích chỉ đọc dữ liệu đầu vào và mô hình. Trong lệnh Compose, tham số sau tên dịch vụ dùng đường dẫn **trong container**.

| Trên máy | Trong container | Mục đích |
|---|---|---|
| `input/zeek/` | `/input/zeek/` | Log Zeek của cùng một đợt quan sát |
| `input/pcap/` | `/input/pcap/` | Tệp ghi lưu lượng được phép phân tích |
| `models/release.joblib` | `/models/release.joblib` | Mô hình dùng chung |
| `output/` | `/output/` | Kết quả lưu trên máy sau khi container dừng |

Chọn một trong hai nguồn cho mỗi lần chạy. Mặc định `inference` và `gemini` xử lý tối đa 5 sự cố. Dùng `--max-incidents 0` để xử lý tất cả hoặc `--max-incidents 1` để xem sự cố có điểm cao nhất. Thêm `--interactive` để thử phê duyệt trong bộ mô phỏng. Hệ thống không thay đổi cấu hình mạng thực.

### Log Zeek

Đặt `conn.log` vào `input/zeek/`. Nếu có, đặt thêm `ssl.log`, `ssh.log` và `x509.log` cùng thư mục. Định dạng hỗ trợ gồm JSON Lines và TSV Zeek có dòng `#fields`.

```bash
docker compose run --rm inference --zeek-dir /input/zeek --max-incidents 0
```

### Tệp PCAP

Với tệp `input/pcap/capture.pcap`, Zeek trích xuất metadata vào thư mục tạm trong container.

```bash
docker compose run --rm inference --pcap /input/pcap/capture.pcap --max-incidents 1
```

Nếu tệp nằm ngoài dự án, thay `/duong/dan/traffic.pcap` bằng đường dẫn tuyệt đối trên máy. Tùy chọn `-v` đứng trước tên dịch vụ và `:ro` chỉ cho phép đọc tệp.

```bash
docker compose run --rm -v "/duong/dan/traffic.pcap:/capture.pcap:ro" inference \
  --pcap /capture.pcap --max-incidents 1
```

Khi có cảnh báo checksum TCP, lưu kết quả lần đầu rồi chạy lại với `--ignore-checksums` để đối chiếu. Tùy chọn này chỉ áp dụng cho PCAP. TShark 4.4 trong image phân loại riêng checksum một phần (`partial`). TShark 3.6 trên WSL có thể xếp các gói đó vào nhóm checksum sai.

## 3. Diễn giải bằng Gemini (tùy chọn)

Chỉ dịch vụ `gemini` có kết nối mạng và nhận biến `GEMINI_API_KEY`. Dịch vụ gửi bản tóm tắt sự cố với mã định danh thay cho IP tới API. Chỉ bật tính năng này khi được phép chia sẻ metadata. Để nhập khóa mà không hiện giá trị trong terminal, chạy lần lượt các lệnh Bash sau.

```bash
read -rsp "Gemini API Key: " GEMINI_API_KEY
echo
export GEMINI_API_KEY
docker compose run --rm gemini --zeek-dir /app/examples/zeek --max-incidents 1
unset GEMINI_API_KEY
```

Mặc định dịch vụ dùng `gemini-3.6-flash`, tiếng Việt và thời gian chờ HTTP 90 giây. Để dùng dữ liệu riêng, thay `--zeek-dir /app/examples/zeek` bằng `--zeek-dir /input/zeek` hoặc `--pcap /input/pcap/capture.pcap`. Nếu dùng `.env` cục bộ, giữ kín tệp này và đầu ra cấu hình có chứa khóa.

## 4. Xem kết quả và xử lý lỗi

Mỗi lần phân tích tạo một thư mục riêng. Ví dụ, khi terminal in `/output/inference_<UTC>`, mở `output/inference_<UTC>/demo_summary.json` trên máy. [Bảng kết quả](../README.md#6-đọc-kết-quả) giải thích các tệp còn lại.

| Thông báo | Ý nghĩa và cách xử lý |
|---|---|
| `Missing /models/release.joblib` | Chạy `docker compose run --rm train` rồi thử lại. |
| Lỗi khi dùng `--export-dir` hoặc `--zeek-checkpoint` | Bỏ hai tham số này. Compose tự chọn thư mục kết quả và dùng `/models/release.joblib`. |
| `FALLBACK_OFFLINE` | Chương trình dùng mẫu diễn giải cục bộ. Xem `fallback_reason` để kiểm tra khóa, kết nối hoặc phản hồi API. |
| `DENIED_BY_DEFAULT` | Hành động cần phê duyệt đã bị từ chối theo chính sách mặc định. Quá trình phân tích vẫn hoàn tất. |
| `ALERTS_PERSIST` | Cửa sổ tiếp theo vẫn có cảnh báo. Dữ liệu ghi sẵn không cho biết tác động thực tế của phản ứng mô phỏng. |
| `Permission denied` khi ghi kết quả | Kiểm tra quyền ghi vào `models/` và `output/`. Trên Linux, thiết lập UID và GID như bên dưới nếu tài khoản khác giá trị mặc định 1000. |

```bash
export TOPIC04_UID="$(id -u)" TOPIC04_GID="$(id -g)"
```

## 5. Đánh giá và kiểm thử

| Mục đích | Lệnh |
|---|---|
| Chạy thực nghiệm bổ sung và đánh giá chính sách phản ứng | `docker compose run --rm evaluate` |
| Chạy tất cả ca kiểm thử | `docker compose run --rm test` |
| Chỉ kiểm tra phân tích log Zeek | `docker compose run --rm test tests/test_zeek_inference.py` |

Kết quả đánh giá nằm trong `output/evaluate_<UTC>/experiments.json` và `response.json`. Kết quả kiểm thử hiển thị trực tiếp ở terminal. Một số ca kiểm thử có thể bị bỏ qua khi thiếu mô hình lịch sử hoặc tập NF-UQ đầy đủ.
