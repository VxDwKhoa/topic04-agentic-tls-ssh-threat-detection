# Huấn luyện và đánh giá mô hình

Để tái tạo mô hình dùng cho `--zeek-dir` và `--pcap`, chọn nhóm **release**. Hai nhóm còn lại phục vụ so sánh mô hình trên dữ liệu Zeek và NF-UQ. Các nhóm lưu checkpoint riêng.

## 1. Chọn thực nghiệm

Sau khi [cài môi trường Python](../README.md#5-chạy-bằng-python), mở terminal tại thư mục gốc dự án. Có thể bỏ qua bước `python -m src.evaluation.final_demo` nếu chạy nhóm `release` dưới đây vì notebook gọi chính quy trình đó.

| Lệnh | Dữ liệu đầu vào | Kết quả chính |
|---|---|---|
| `python experiments/run.py release` | 2.847 phiên Zeek đi kèm | `build/final/release.joblib`, `summary.json` và `incidents.json` |
| `python experiments/run.py week8b` | Cùng tập Zeek | Mô hình, điểm và bảng so sánh đặc trưng trong `build/experiments/week8b/` |
| `python experiments/run.py nfuq` | Ba tập Parquet tại `build/nfuq/` | Mô hình tuần 5–7 và kết quả tổng hợp tuần 8 trong `build/experiments/nfuq/full/` |
| `python experiments/run.py all` | Cả hai bộ dữ liệu | Chạy ba nhóm và tạo bảng tổng kết trong `build/experiments/` |

Mỗi lần chạy cập nhật các tệp kết quả của nhóm tương ứng. Bản notebook đã thực thi nằm trong `build/experiments/notebooks/`. Các notebook và số liệu tham chiếu trong `experiments/` được giữ nguyên. Thứ tự chạy được khai báo trong [configs/suites.json](configs/suites.json).

Để chuẩn bị NF-UQ, xem [hướng dẫn xử lý CSV](../data/public_loaders/README.md#3-chuẩn-bị-dữ-liệu-và-đánh-giá). Hai lệnh `nfuq` và `all` dừng nếu thiếu dữ liệu đầy đủ. Nếu chỉ cần thử định dạng trên mẫu 1.500 dòng, mở riêng notebook tuần 5–7 và chọn tệp mẫu qua `TOPIC04_DATA_DIR`. Chế độ mẫu dùng ít cây hoặc ít vòng huấn luyện hơn và lưu vào `build/experiments/nfuq/sample/`.

## 2. Đối chiếu các kết quả

### Mô hình dùng cho CLI

[Notebook đánh giá mô hình demo](final_zeek_fusion_evaluation.ipynb) sử dụng 24 đặc trưng L3/L4 và 30 đặc trưng phiên. Điểm kết hợp gồm 80% Random Forest và 20% quy tắc. Ngưỡng được chọn trên tập hiệu chỉnh. Notebook nạp lại mô hình để kiểm tra điểm và thử phân tích [10 phiên mẫu](../examples/zeek/).

| Cách chia dữ liệu | Phiên kiểm tra | Ngưỡng | F1 | Tỷ lệ cảnh báo giả |
|---|---:|---:|---:|---:|
| Tách theo máy nguồn trong từng đợt thu thập | 373 | 0,46 | 0,9393 | 3,97% |
| Tách theo ba ngày thu thập | 2.284 | 0,57 | 0,3970 | 90,01% |

Hai phép đánh giá huấn luyện lại trên các tập khác nhau. Tỷ lệ cảnh báo giả cao ở ngày kiểm tra cho thấy cần đánh giá lại ngưỡng trên dữ liệu của môi trường triển khai. Xem [đặc tả mô hình](../report/MODEL_CARDS.md).

### So sánh nhóm đặc trưng Zeek

Ba notebook tuần 8B huấn luyện [Random Forest](week8b_zeek_random_forest.ipynb), [Isolation Forest](week8b_zeek_isolation_forest.ipynb) và [LSTM](week8b_zeek_lstm.ipynb). Bước tiếp theo hiệu chỉnh trọng số của ba mô hình và bộ quy tắc trên 402 phiên hiệu chỉnh, rồi đánh giá trên 373 phiên kiểm tra.

| Nhóm đặc trưng | Số đặc trưng trước mã hóa | F1 sau khi tổng hợp điểm |
|---|---:|---:|
| L3/L4 | 19 | 0,9213 |
| L5/L6 | 25 | 0,9032 |
| L3/L4 và L5/L6 | 44 | 0,9486 |

**Ngưỡng của bộ quy tắc chạy riêng.** Lần đầu chọn ngưỡng theo F1 cho cả hai nhóm đặc trưng đã báo nhầm 15/45 phiên gia hạn chứng thư hợp lệ. Sau khi phát hiện vấn đề, quy trình chọn ngưỡng được điều chỉnh để ưu tiên không báo nhầm trên 51 phiên gia hạn thuộc tập hiệu chỉnh, sau đó tối đa hóa F1. Ngưỡng mới 0,59 cho kết quả 0/45 trên cùng tập kiểm tra. Đây là lần đánh giá lại sau khi đã xem kết quả ban đầu. Cần một tập độc lập để xác nhận khả năng khái quát. Việc gộp điểm vẫn sử dụng điểm quy tắc liên tục.

Nhóm tuần 8B dùng bộ đặc trưng và phương pháp tổng hợp riêng. CLI yêu cầu định dạng `release.joblib`. Kết quả chi tiết của từng mô hình nằm trong [ablations/zeek.json](ablations/zeek.json).

### NF-UQ-NIDS-v2

Lần chạy tham chiếu sử dụng 420.897 dòng huấn luyện, 90.188 dòng hiệu chỉnh và 141.024 dòng kiểm tra. Trong tập kiểm tra có 1.989 dòng thuộc ba nhóm được giữ lại hoàn toàn khi huấn luyện và hiệu chỉnh. Thứ tự dòng CSV được dùng để lập chuỗi, chưa xác minh được thời điểm thu thập thực tế.

| Thực nghiệm | Đơn vị đánh giá | F1 |
|---|---|---:|
| [Tuần 5 · Random Forest nhị phân](week5_rules_random_forest.ipynb) | 141.024 luồng | 0,9946 |
| [Tuần 6 · Isolation Forest](week6_isolation_forest_anomaly.ipynb) | 141.024 luồng | 0,1912 |
| [Tuần 7 · LSTM](week7_pytorch_lstm_temporal.ipynb) | 34.367 chuỗi | 0,9994 |
| [Tuần 8 · Tổng hợp điểm](../src/models/run_week8_fusion.py) | 141.024 luồng | 0,9949 |

Mỗi chuỗi LSTM gồm 8 luồng cùng nguồn, bước trượt 4. Nhãn chuỗi là dương khi có ít nhất một luồng dương. Do đó cần phân biệt F1 theo chuỗi và F1 theo luồng. Với 487 chuỗi chỉ gồm các nhóm giữ lại, LSTM phát hiện 455 chuỗi. Không có mẫu âm để tính tỷ lệ cảnh báo giả hoặc ROC-AUC cho riêng tập này.

Isolation Forest học cả phép chuẩn hóa và mô hình từ 104.299 luồng bình thường trong tập huấn luyện. Ngưỡng được chọn với mục tiêu 5% cảnh báo giả trên luồng bình thường của tập hiệu chỉnh. Thí nghiệm này khác phép đo [NF-UQ holdout](../src/evaluation/nfuq_holdout.py) sử dụng biến đổi `log1p`.

## 3. Tái lập và kiểm tra

- [Thống kê phân tập](splits/datasets.json) ghi số dòng, số máy nguồn và SHA-256 của các tệp đầu vào tham chiếu. Khóa tạo mã máy khác có thể dẫn tới cách chia NF-UQ khác.
- [Nhật ký kết quả](logs/experiment_summary.json) ghi môi trường, seed, ma trận nhầm lẫn và các chỉ số theo nhóm. Sau khi chạy đủ ba nhóm riêng lẻ với cùng bộ dữ liệu, dùng `python experiments/summarize.py` để tạo lại các bảng trong `build/experiments/`.
- Muốn chạy từng notebook, dùng Jupyter từ thư mục gốc hoặc `experiments/`. Sáu notebook tuần 5–8B cũng hỗ trợ Kaggle khi đã gắn đúng dữ liệu. Trên Kaggle, kết quả nằm trong `/kaggle/working/Checkpoint/` và thư mục con `week8b/`. Notebook `release` cần mã nguồn dự án.
- Khi chạy thủ công, `TOPIC04_DATA_DIR` chọn nguồn đầu vào, `TOPIC04_CHECKPOINT_DIR` chọn nơi lưu mô hình NF-UQ và `TOPIC04_WEEK8B_OUTPUT_DIR` chọn nơi lưu kết quả Zeek tuần 8B. Chương trình `run.py` dùng đường dẫn trong dự án để tránh nhầm bộ dữ liệu giữa các nhóm.
