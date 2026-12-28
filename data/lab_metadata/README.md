# Dữ liệu Zeek có nhãn dùng để huấn luyện và đánh giá

Tập [zeek_lab_metadata_v1.parquet](zeek_lab_metadata_v1.parquet) gồm **2.847 phiên, 81 cột**. Mỗi dòng là một phiên đã ghép với nhãn kịch bản. Dữ liệu có sẵn trong dự án, đủ để huấn luyện mô hình dùng cho demo.

## 1. Chọn cách sử dụng

| Mục đích | Thao tác từ thư mục gốc dự án |
|---|---|
| Huấn luyện bằng Docker | Sau khi [tạo image](../../docker/README.md), chạy `docker compose run --rm train`. Mô hình lưu tại `models/release.joblib`. |
| Huấn luyện bằng Python | Sau khi [cài môi trường Python](../../README.md#5-chạy-bằng-python), chạy `python -m src.evaluation.final_demo`. Mô hình lưu tại `build/final/release.joblib`. |
| Phân tích log mới | Làm theo [hướng dẫn phân tích log Zeek](../../README.md#phân-tích-zeek-log-chưa-gán-nhãn). Thư mục mẫu là [examples/zeek/](../../examples/zeek/). |

Bốn tệp JSON ở đây chứa các mảng bản ghi dùng để ghép với [nhãn kịch bản](../manifests/scenario_manifest.csv). Tham số `--zeek-dir` cần thư mục có `conn.log` ở định dạng JSON Lines hoặc TSV Zeek.

## 2. Tái tạo và kiểm tra dữ liệu

Bước này dành cho việc kiểm tra dữ liệu gốc. Có thể bỏ qua khi chạy demo. Trong môi trường Python của dự án, chạy từ thư mục gốc.

```bash
python -m src.features.generate_lab
```

Chương trình đối chiếu dữ liệu tái tạo với bản Parquet đi kèm. Với `--seed 42` mặc định, kết quả trên terminal có `reproduced` bằng 2847 và `replayed` bằng 97.

| Tệp trong `build/regenerated/` | Cách sử dụng |
|---|---|
| `zeek_lab_metadata_v1.parquet` | Kiểm tra các phiên đã ghép nhãn và phân tập. |
| `schema.json` | Tra cứu kiểu dữ liệu, nhóm đặc trưng và thống kê. |
| `privacy_audit_zeek_lab.json` | Xem kết quả kiểm tra dữ liệu và các phiên thiếu thông tin. |
| `fixture.parquet` | Phát lại lịch sử của một số máy nguồn trong tập huấn luyện sau khi tách nhãn. |
| `fixture_manifest.csv` | Đối chiếu các phiên phát lại với kịch bản và nhãn tương ứng. |

Mẫu 97 phiên lấy từ tập huấn luyện nên không dùng để đánh giá độc lập. Để lưu một lần chạy khác, thêm `--output build/regenerated-2`. Thư mục đích phải nằm ngoài `data/`.

## 3. Đọc nhãn và kết quả phân tập

Cột `label` nhận giá trị `0` cho 1.837 phiên bình thường và `1` cho 1.010 phiên thuộc tám nhóm hành vi bất thường hoặc vi phạm chính sách. Mã MITRE ATT&CK có trạng thái `candidate_only` là giả thuyết cần xác minh.

| `attack_label` | `label` | Số phiên | `attack_family` | `attack_layers` | `attack_mapping_candidate` | `attack_mapping_status` |
|---|---|---:|---|---|---|---|
| `benign` | `0` | 1,837 | `benign` | — | — | `not_applicable` |
| `ssh_bruteforce_behavior` | `1` | 221 | `ssh_connection_churn` | `L3/L4\|L5/L6` | `T1110` | `candidate_only` |
| `scan/dos_context` | `1` | 152 | `tcp_connection_burst` | `L3/L4` | — | `insufficient_evidence` |
| `ssh_new_path` | `1` | 119 | `ssh_new_administrative_path` | `L3/L4\|L5/L6` | `T1021.004` | `candidate_only` |
| `aitm_fixture` | `1` | 114 | `intermediary_routing` | `L5/L6` | `T1557` | `candidate_only` |
| `ssh_crypto_policy_violation` | `1` | 104 | `crypto_policy` | `L5/L6` | — | `insufficient_evidence` |
| `cert_identity_anomaly` | `1` | 100 | `certificate_identity` | `L5/L6` | — | `insufficient_evidence` |
| `encrypted_beacon` | `1` | 100 | `beacon_like_timing` | `L3/L4\|L5/L6` | `T1573` | `candidate_only` |
| `tls_policy_violation` | `1` | 100 | `crypto_policy` | `L5/L6` | — | `insufficient_evidence` |

Trong các phiên có nhãn `1`, có 152 phiên chỉ ghi nhận dấu hiệu L3/L4, 418 phiên chỉ có dấu hiệu L5/L6 và 440 phiên có cả hai nhóm.

[ZeekLabLoader](../../src/features/zeek_lab_loader.py) nhóm máy nguồn theo đợt thu thập rồi sắp xếp theo thời điểm quan sát đầu và cuối. Tỷ lệ mục tiêu 70/15/15 áp dụng cho số máy nguồn. Đợt đầu chỉ có hai máy nguồn và được xếp vào tập huấn luyện.

| Tập | Số phiên | Tỷ lệ phiên | Số máy nguồn |
|---|---:|---:|---:|
| `train` | 2.072 | 72,8% | 279 |
| `val` | 402 | 14,1% | 60 |
| `test` | 373 | 13,1% | 57 |
| **Tổng** | **2.847** | **100%** | **396** |

Mỗi tập có đủ chín nhãn. Mỗi `src_host_token` chỉ thuộc một tập. Do các kịch bản dùng chung máy chủ TLS và SSH, 3 trong 449 mã máy đích xuất hiện ở nhiều tập.

## 4. Tra cứu đặc trưng và quyền riêng tư

- [schema.json](schema.json) mô tả các trường của phiên. Hàm `select_feature_set` hỗ trợ `L3_L4` (24 cột), `L5_L6` (31 cột) và `fusion` (55 cột). Danh sách đầu vào thực tế của mô hình được mô tả trong [đặc tả mô hình](../../report/MODEL_CARDS.md).
- `tls_cipher_class`, `ssh_kex_class`, `ssh_cipher_class` và `ssh_mac_class` chuẩn hóa tên thuật toán. Các cột gốc vẫn được giữ để đối chiếu. Ví dụ, `diffie-hellman-group14-sha256` được ánh xạ thành `dh_modp2048_sha256` để tránh nhầm với `group1`.
- `cert_status` phản ánh tình trạng quan sát, đối chiếu và thời hạn chứng thư. `cert_spki_token` trong tập này được tạo từ tiền tố dấu vân tay chứng thư lá.
- `raw_window_id` giữ mã cửa sổ gốc. `window_id`, `time_bucket` và `flow_order_id` hỗ trợ sắp xếp và gom phiên. [Danh sách trường nhãn](../../src/hunting/schemas.py) được dùng để tách thông tin kịch bản khỏi dữ liệu điều tra.
- [Biên bản kiểm tra](privacy_audit_zeek_lab.json) ghi nhận `passed_no_l7_audit: true`. Kiểm tra trên toàn bộ tập không phát hiện địa chỉ IP thô, trường nội dung ứng dụng bị cấm hoặc khóa bí mật. Các máy được biểu diễn bằng mã `h_` kèm 32 ký tự thập lục phân.

## 5. Đối chiếu dữ liệu gốc

[Cấu hình Zeek tham khảo (reference profile)](../../sensors/local.zeek) dùng cho quy trình hiện tại. Cấu hình thu thập lịch sử chưa được xác minh. Xem [ghi chú tái lập](../../report/FINAL.md).

| Trường hợp khi ghép dữ liệu | Kết quả |
|---|---|
| 2.848 bản ghi trong `conn.json` | Loại một phiên `CIAEAg3uSqYunWHm3h` có trạng thái `RSTOS0` vì thiếu nhãn. Còn 2.847 phiên. |
| 400 bản ghi thiếu `proto` trong các đợt 1–20 | Bổ sung `tcp` (mã 6) từ bảng nhãn kịch bản. |
| 1.669 phiên TLS | 660 phiên có chuỗi chứng thư trống, 680 phiên có một chứng thư và 329 phiên có hai chứng thư. Cả 480 dấu vân tay tham chiếu từ `ssl.cert_chain_fps` đều khớp với `x509.fingerprint`. |
| Phiên SSH `CZy8vA2uXK5nReHwhj` dừng trước khi hoàn tất bắt tay | Giữ phiên với `ssh_metadata_available = 0` và để trống các trường thuật toán SSH. |

Bốn tệp JSON đọc thành công và các trường chung khớp với bảng nhãn. Bảng sau dùng phiên bản CSV với ký tự xuống dòng LF như trong Git.

| Tệp | Đường dẫn | Số byte | Số bản ghi | SHA-256 |
|---|---|---:|---:|---|
| `conn.json` | `data/lab_metadata/conn.json` | 767,907 | 2,848 | `4bfe94824444d0f38f892a88ef9dc2f31b855f696c3b2e836fbdd7a190ab395b` |
| `ssl.json` | `data/lab_metadata/ssl.json` | 391,709 | 1,669 | `54406e20e36feb0135d5e4310bf209b0d5462ca0e706c29437b763acbf798650` |
| `x509.json` | `data/lab_metadata/x509.json` | 128,059 | 480 | `7719cceffc21dd749f1d4004d695bf78265c7b1ef12444f9be56dcca71c0610c` |
| `ssh.json` | `data/lab_metadata/ssh.json` | 179,731 | 873 | `3317fd592eea1d94d614ca6ab08bfe5e1c555b3ddbd450a89ac1700286736762` |
| `scenario_manifest.csv` | `data/manifests/scenario_manifest.csv` | 1,379,164 | 2,847 (× 54 cột) | `8df46dfd80a41bb24dc52529fb8ca59944cc1a1b2f73ce4869122b876ef2c363` |
