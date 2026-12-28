# Sử dụng bộ dữ liệu NF-UQ-NIDS-v2

Bộ dữ liệu này dùng để đánh giá khả năng phát hiện bất thường từ đặc trưng luồng mạng L3/L4. Có thể chạy [demo Zeek hoặc PCAP](../../README.md#4-chạy-bằng-docker-compose) mà không cần tải NF-UQ. Dữ liệu NF-UQ không có thông tin bắt tay TLS/SSH để kiểm tra chính sách mã hóa.

## 1. Xem mẫu có sẵn

Dự án kèm [1.500 dòng mẫu](sample_data/nfuq_sample_1500.parquet) và [biên bản kiểm tra](sample_data/nfuq_manifest_and_audit.json). Sau khi [cài môi trường Python](../../README.md#5-chạy-bằng-python), chạy từ thư mục gốc để xem số dòng, số cột và phân bố nhãn.

```bash
python - <<'PY'
import pandas as pd

sample = pd.read_parquet("data/public_loaders/sample_data/nfuq_sample_1500.parquet")
print(sample.shape)
print(sample["label"].value_counts())
PY
```

Kết quả mong đợi là 1.500 dòng và 52 cột, với 338 dòng mang nhãn 0 và 1.162 dòng mang nhãn 1. Các kết quả đánh giá dưới đây được tính trên tập lớn hơn.

## 2. Nguồn và điều kiện sử dụng

[NF-UQ-NIDS-v2, University of Queensland, 2023](https://doi.org/10.48610/631a24a). [Hồ sơ quyền sử dụng](https://researchdata.edu.au/nf-uq-nids-v2/3370545) cho phép nghiên cứu học thuật có trích dẫn. Mục đích thương mại cần thỏa thuận với tác giả. Không mặc định có quyền phát hành lại dữ liệu. Trích dẫn M. Sarhan, S. Layeghy và M. Portmann, [Towards a Standard Feature Set for Network Intrusion Detection System Datasets](https://doi.org/10.1007/s11036-021-01843-0).

[Bản lưu trên Google Drive](https://drive.google.com/drive/folders/1_rNbPntnbx4kgn4g1lp821sr9clSTst7) thuộc đợt xử lý trước và chưa được kiểm chứng với phiên bản hiện tại. Để tái lập thí nghiệm, sử dụng CSV từ nguồn công bố.

## 3. Chuẩn bị dữ liệu và đánh giá

Đặt tệp `NF-UQ-NIDS-v2.csv` trong thư mục `input/`. Chọn thư mục `build/nfuq/` mới hoặc di chuyển kết quả cũ trước khi chạy. Lệnh đánh giá cuối cùng đọc trực tiếp từ đường dẫn này.

```bash
python data/public_loaders/preprocess_and_split_nfuq.py input/NF-UQ-NIDS-v2.csv --output build/nfuq
python -m src.evaluation.release_audit --external build/nfuq > build/audit_full.json
python -m src.evaluation.nfuq_holdout
```

[Chương trình tiền xử lý](preprocess_and_split_nfuq.py) đọc từng phần của CSV, lấy mẫu theo nhóm và ưu tiên các luồng qua cổng TLS/SSH. [Chương trình đánh giá](../../src/evaluation/nfuq_holdout.py) huấn luyện Isolation Forest bằng các phiên bình thường trong `train` và chọn ngưỡng ở phân vị 95% của các phiên bình thường trong `val`.

| Tệp kết quả | Nội dung |
|---|---|
| `build/nfuq/metadata_manifest.json` | Danh sách đặc trưng, số dòng mỗi tập, thống kê chuẩn hóa trên tập huấn luyện và kiểm tra quyền riêng tư |
| `build/audit_full.json` và `build/final/privacy.json` | Kết quả kiểm tra dữ liệu |
| `build/final/nfuq.json` | Ngưỡng, tỷ lệ báo động giả và các chỉ số recall, average precision theo nhóm hành vi |

### Đối chiếu số liệu

[Lần chạy tham chiếu](../../report/final/nfuq.json) lấy 652.109 dòng từ 30 triệu dòng đầu của CSV. Ba nhóm `Worms`, `Shellcode` và `Ransomware` cùng một phần máy nguồn được dành riêng cho tập kiểm tra. Trong từng nhóm còn lại, các dòng được chia theo tỷ lệ 70/15/15 dựa trên thứ tự `flow_order_id`. Thứ tự này phản ánh vị trí trong CSV, không bảo đảm thứ tự thời gian thực.

| Tập | Số dòng tham chiếu | Mục đích |
|---|---:|---|
| `train` | 420.897 | Huấn luyện |
| `val` | 90.188 | Hiệu chỉnh ngưỡng |
| `test` | 141.024 | Đánh giá trên dữ liệu giữ lại, gồm các nhóm chưa xuất hiện khi huấn luyện |

Mặc định, mỗi tiến trình tạo khóa HMAC ngẫu nhiên. Khi khóa thay đổi, mã máy và số dòng từng tập có thể khác bảng trên. Để lặp lại cách chọn máy nguồn, cấp cùng một khóa ngẫu nhiên dài ít nhất 32 byte qua biến `TOPIC04_HMAC_KEY` từ kho bí mật của phòng lab. Giữ khóa ngoài dự án. Mẫu cũ trong Git dùng khóa demo đã công khai và chỉ dành cho dữ liệu công khai.

## 4. Tra cứu tệp đã xử lý

```text
build/nfuq/
├── metadata_manifest.json
├── sample/                                 # Mẫu tạo trong lần chạy này
├── train/
│   ├── flows_tabular.parquet               # Mỗi dòng ứng với một luồng
│   ├── by_label/<nhãn>/flows.parquet       # Các luồng cùng nhãn
│   └── sequences_temporal/
│       └── window_00/sequences.parquet     # Các nhóm từ window_00 đến window_09
├── val/                                    # Cùng cấu trúc với train/
└── test/                                   # Cùng cấu trúc với train/ và có thêm
    └── unseen_attack_holdout.parquet       # Ba nhóm dành riêng để đánh giá
```

Các ví dụ Python sau sử dụng dữ liệu đã tạo ở mục 3. Chạy từ thư mục gốc dự án.

### Đọc 40 đặc trưng dạng bảng

```python
from pathlib import Path
import pandas as pd
from data.public_loaders.preprocess_and_split_nfuq import L3_L4_FEATURE_COLUMNS

root = Path("build/nfuq")
for split in ("train", "val", "test"):
    frame = pd.read_parquet(root / split / "flows_tabular.parquet")
    X, y = frame[list(L3_L4_FEATURE_COLUMNS)], frame["label"]
    print(split, X.shape, y.shape)
```

### Tạo chuỗi cho LSTM

Mỗi chuỗi gồm 8 luồng của cùng máy nguồn trong một nhóm, với bước trượt 4 luồng. Mảng `X_seq` có dạng `(số chuỗi, 8, 40)`.

```python
import pandas as pd
from data.public_loaders.preprocess_and_split_nfuq import build_lstm_sequences

window = pd.read_parquet("build/nfuq/train/sequences_temporal/window_00/sequences.parquet")
X_seq, y_seq = build_lstm_sequences(window, seq_len=8, stride=4)
print(X_seq.shape, y_seq.shape)
```

## 5. Phạm vi dữ liệu

- Khi đọc CSV, chương trình loại `L7_PROTO`, `DNS_QUERY_ID`, `DNS_QUERY_TYPE`, `DNS_TTL_ANSWER` và `FTP_COMMAND_RET_CODE`. [Bộ kiểm tra quyền riêng tư](../schemas/privacy_validator.py) kiểm tra dữ liệu trước khi xuất.
- `src_host_token` và `dst_host_token` thay địa chỉ IPv4 bằng mã dùng 16 ký tự thập lục phân đầu của HMAC-SHA256. Mã máy phục vụ việc liên kết các luồng và phân tập.
- `src_port_class` chia cổng nguồn thành ba khoảng 0–1023, 1024–49151 và 49152–65535. `dst_port` giữ số cổng đích. `bytes_ratio` và `pkts_ratio` mô tả sự bất đối xứng giữa hai chiều.
- `is_tls_port` đánh dấu các cổng 443, 8443, 993, 995 và `is_ssh_port` đánh dấu 22, 2222. Số cổng chỉ gợi ý dịch vụ. Việc xác nhận giao thức cần thêm bằng chứng từ phiên.
