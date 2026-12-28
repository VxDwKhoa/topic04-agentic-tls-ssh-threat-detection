# Model cards — Topic 04

## Bản demo release-v1

**Mục đích.** Sàng lọc phiên trong lab có dấu hiệu bất thường về dòng, phiên hoặc chính sách. Đơn vị dự đoán là một session. Nhãn 1 gồm cả vi phạm cấu hình. Điểm cao không xác nhận hành vi xâm nhập, nội dung truyền hay ý định của người dùng. Không dùng để tự động chặn production.

**Dữ liệu.** Zeek lab v1, feature và label 1.0.0. Chia theo host nguồn trong nhóm chiến dịch, train 2.072, validation 402, test 373. Phân tích drift dùng ba ngày riêng. [Hash, cấu hình và chỉ số](final/summary.json) · [mã huấn luyện](../src/evaluation/final_demo.py) · [môi trường Linux CPU](../requirements-lock.txt).

| Thành phần | Fit và đầu vào | Đầu ra và giới hạn |
|---|---|---|
| ZeekRulesBaseline-v2 | Ước lượng ngưỡng từ benign train. Kiểm tra trạng thái, tốc độ, độ đều, TLS, trạng thái chứng thư và SSH KEX | Điểm và reason codes. TLS 1.2 RSA chỉ là chỉ dấu lệch profile nghiêm ngặt trong lab. Thiếu policy theo từng dịch vụ có thể gây cảnh báo nhầm. Group14 SHA-256 không tự động bị coi là group1. |
| release-rf-v1 | Random Forest 128 cây, min_samples_leaf 2, seed 42. Các nhóm FLOW và SESSION trong mã, loại cert_spki_token. Cột phân loại mã hóa one-hot theo train, giá trị lạ không có cột riêng, số thiếu thay bằng -1 | Điểm lớp dương. Cả duration và flow_duration_ms cùng biểu diễn thời lượng, không diễn giải feature importance như quan hệ nhân quả. |
| release-v1 | 80% RF, 20% rules cố định để giữ dấu hiệu policy. Chọn ngưỡng tối đa hóa F1 validation trên lưới 0,01 tới 0,99, hòa thì lấy ngưỡng cao hơn | Ngưỡng 0,46 cho host holdout, 0,57 khi fit lại theo thời gian. Điểm tổng không phải xác suất đã hiệu chuẩn. F1 host 0,9393, FPR 3,97%. FPR theo thời gian 90,01%. |
| Isolation Forest | Seed 42, chỉ học benign train, lấy phân vị 95% của điểm bất thường trên benign validation | Chỉ dùng so sánh E4. FPR test 5,56%. Không xác định họ tấn công từ điểm lạ. |

**Khả năng quan sát.** Có các thống kê flow, TLS version/cipher/curve, trạng thái chứng thư khi thấy được, SSH KEX/cipher/MAC và lịch sử phiên. Không có JA4/HASSH thật hoặc ClientHello bên trong ECH. Trường cert_spki_token trong dữ liệu cũ là tiền tố fingerprint leaf certificate. Nó không chứng minh tính liên tục của khóa SPKI. Trường baseline_fp_prevalence trống ở bản xuất Zeek, không đại diện lịch sử fingerprint thực tế. Không đưa host token, nhãn, scenario, tên tệp hay mã sự kiện vào RF. Dùng host token cho liên kết phiên.

**Vận hành.** Chạy theo [README](../README.md). Checkpoint ở build/final/release.joblib chứa encoder columns, rules, RF, trọng số, ngưỡng và version. Phải huấn luyện lại trong môi trường tương thích nếu thay schema hoặc phiên bản thư viện. Kiểm tra FPR theo nguồn và ngày trước khi thay ngưỡng. Chỉ đưa nhãn đã được analyst duyệt vào vòng học sau.

## Các mô hình nghiên cứu tuần 5–8B

[Notebook và kết quả huấn luyện](../experiments/README.md) chứa RF, IF và LSTM cho NF-UQ hoặc Zeek, với cấu hình và quy trình tạo lại checkpoint. NF-UQ chỉ có flow, cổng 443 không xác nhận TLS. LSTM Zeek khai thác chuỗi nhân quả theo host, phụ thuộc mật độ phiên và độ dài lịch sử. [Ablation cũ](week8_ablation_l34_vs_l56_fusion.md) dùng 5% rules, 0% RF, 5% IF, 90% LSTM, ngưỡng 0,54 cho full, F1 0,9486. Phiên bản rule và mô hình khác bản demo hiện tại. [Week 11](week11_robustness_compliance_report.md) cho thấy chuyển miền yếu. Các mô hình tuần 5–8B có thể huấn luyện lại bằng [chương trình thực nghiệm](../experiments/run.py). Kết quả mới nằm trong `build/experiments/`. Các checkpoint Kaggle lịch sử không kèm bản phát hành.
