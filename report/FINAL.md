# Topic 04 — Phát hiện, điều tra và đề xuất phản hồi từ metadata TLS/SSH

**Báo cáo cuối kỳ kỹ thuật · Phạm vi Đại học · 26/12/2026**

## Kết luận

Trên 373 phiên Zeek của các host nguồn chưa thấy, hệ thống phát hiện 116 trong 121 phiên được gắn nhãn bất thường và cảnh báo nhầm 10 trong 252 phiên bình thường. Khi đổi sang huấn luyện ngày đầu và kiểm tra ngày cuối, tỷ lệ báo nhầm tăng từ **3,97% lên 90,01%**. Kết quả đủ cho demo điều tra offline. Chưa có cơ sở dùng điểm này để tự động chặn trên mạng thật.

[Hướng dẫn chạy](../README.md) · [Sơ đồ và trust boundary](system_trust_architecture.md) · [Ma trận SR/CR và threat model](week2_dataset_sr_cr_attack_matrix.md) · [Model cards](MODEL_CARDS.md) · [Kết quả demo](final/summary.json) · [Thực nghiệm](final/experiments.json)

## 1. Phạm vi và nguồn dữ liệu

Hệ thống bảo vệ danh tính dịch vụ, tính liên tục chứng thư, cấu hình mật mã, trạng thái phiên, khả dụng và tính toàn vẹn bằng chứng. Sensor, feature store, model và response controller có mức tin cậy khác nhau. Model chỉ cung cấp tín hiệu. Agent đối chiếu bằng chứng, gắn giả thuyết có điều kiện và trình đề xuất qua policy. Controller dùng bộ mô phỏng trong bộ nhớ. Không thay đổi firewall, giải mã TLS hay gửi dữ liệu sang LLM trong bản demo.

- **Lab Zeek.** Bốn JSON có 2.848 conn, 1.669 SSL, 873 SSH và 480 X.509. Ghép UID và manifest, liên kết fingerprint chứng thư với X.509. Loại một conn không có nhãn, giữ 2.847 UID duy nhất. Không dùng trường nhãn, tên kịch bản hay host token làm biến đầu vào RF. Kiểm tra lại bằng cách tái tạo Parquet từ JSON và manifest, đối chiếu từng giá trị. Xem [chi tiết join](../data/lab_metadata/README.md).
- **Quy trình lab có thể tái lập.** Dùng Python chạy src.features.generate_lab theo README. Sau khi kiểm tra các nguồn và dựng lại toàn bộ bảng, chương trình chọn lịch sử host từ train theo nhóm nhãn với seed 42, tạo ID giả mới, tách manifest khỏi metadata, giữ thứ tự và khoảng thời gian. Thu được 97 dòng, gồm benign và 8 nhóm bất thường. Chỉ dùng để diễn tập. Không đưa bản phát lại vào train/test. Không cần tạo kết nối mạng.
- **Sensor.** Cấu hình tham khảo [local.zeek](../sensors/local.zeek) qua kiểm tra cú pháp Zeek 9.0.1. Lọc trường, tắt stream ngoài conn, SSL, SSH và X.509. Không bật ghi packet. Log thô của từng đợt lịch sử, quy trình thay IP bằng role và cấu hình thực tế lúc thu chưa được lưu đầy đủ trong repo. Bản tái tạo bắt đầu từ JSON đã chuẩn hóa. Không tuyên bố tái tạo từng gói tin ban đầu.
- **NF-UQ-NIDS-v2.** [Nguồn, điều kiện sử dụng và lệnh tạo lại](../data/public_loaders/README.md). Lấy mẫu phân tầng 652.109 flow sau khi đọc 30 triệu dòng đầu từ CSV. Ưu tiên cổng TLS/SSH. Không coi thứ tự dòng là timestamp thực. Các cột DNS, FTP và L7_PROTO bị loại từ đầu. Dùng HMAC theo lần chạy. Bản mẫu Git cũ có hai giá trị mean không hữu hạn, đã đánh dấu null và không dùng để chuẩn hóa. Bản lớn được tính lại từ train.
- **Quyền riêng tư.** [Audit 99 file](final/privacy.json) gồm 7 file nguồn đóng gói và 92 Parquet tái tạo. Tổng 1.972.880 lượt kiểm tra dòng gồm các bản trùng do chia thư mục. Không cộng các bản trùng vào cỡ mẫu. Kiểm tra schema theo loại, tất cả giá trị chuỗi, định dạng host, dấu hiệu HTTP/secret và các partition. Không phát hiện vi phạm. Regex không chứng minh không tồn tại mọi dạng nội dung có thể ngụy trang. Giới hạn quyền truy cập ở nhóm lab. Chỉ lưu artifact tái lập và báo cáo cần thiết sau nghiệm thu, xóa dữ liệu làm việc theo thỏa thuận của lớp. Không có cơ chế tự xóa theo lịch trong demo.

## 2. Phương pháp và kết quả E1–E7

Chia train, validation và test theo host nguồn trong nhóm chiến dịch. Không có host nguồn trùng giữa các tập. Ba host đích được dùng chung. Thời gian các chiến dịch chồng lấn, nên E5 có thêm thí nghiệm độc lập theo ngày UTC. Dùng seed 42. Ngưỡng tối đa hóa F1 trên validation, giữ nguyên khi đo test. AP là average precision. FPR bằng FP chia số mẫu âm. FP/1.000 bằng 1.000 nhân FP chia tổng số phiên.

| Điều kiện | Ngưỡng | Macro-F1 | F1 lớp dương | AP | FPR | FP/1.000 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF flow | 0,36 | 0,9261 | 0,9035 | 0,9607 | 8,33% | 56,30 | 0,0492 |
| RF session và context | 0,38 | 0,8917 | 0,8604 | 0,9324 | 11,90% | 80,43 | 0,0681 |
| RF kết hợp | 0,50 | 0,9546 | 0,9393 | 0,9725 | 3,97% | 26,81 | 0,0375 |
| Demo 80% RF và 20% rules | 0,46 | 0,9546 | 0,9393 | 0,9708 | 3,97% | 26,81 | 0,0460 |
| Demo che 5 trường TLS | 0,46 | 0,9295 | 0,9009 | 0,9912 | 0,40% | 2,68 | 0,0637 |
| Demo huấn luyện lại theo ngày | 0,57 | 0,2875 | 0,3970 | 0,4950 | 90,01% | 678,63 | 0,3778 |

**RQ1 · E1–E2.** Kết hợp hai nhóm cải thiện F1 so với từng nhóm riêng. Thêm rules giữ giải thích chính sách nhưng không tăng F1 so với RF kết hợp. Hai biến duration và flow_duration_ms dẫn đầu importance và cùng đo thời lượng. Thời gian trung bình mỗi flow trong lô 373 dòng ở lần chạy này là 0,061 ms mã hóa và 0,056 ms cho RF cùng rules. [Tuần 8B](week8_ablation_l34_vs_l56_fusion.md) có đối chiếu rules, RF, IF, LSTM và fusion khác bản demo.

**E3.** Loại diffie-hellman-group14-sha256 khỏi train và validation. Trong 32 phiên dùng KEX này ở test, đánh dấu tất cả phiên lạ gây 17 FP trên 17 mẫu âm. Mô hình dùng context có 0 FP nhưng bỏ sót 5/15 mẫu dương. Đây là phép thử proxy theo thuật toán thương lượng. Không đủ JA4/HASSH hoặc phiên bản phần mềm cho holdout fingerprint thật.

**RQ2 · E4.** Loại từng nhãn tấn công khỏi cả train và validation, đo trên họ bị giữ lại cùng 252 mẫu âm. IF chỉ fit benign, đặt ngưỡng theo phân vị 95% trên benign validation, FPR test 5,56%. Hai cách chọn ngưỡng khác nhau nên chỉ so sánh mô tả.

| Nhóm giữ lại | Recall RF + rules | AP RF + rules | Recall IF |
|---|---:|---:|---:|
| AiTM fixture | 0% | 0,277 | 0% |
| Thay đổi danh tính chứng thư | 100% | 0,670 | 26,67% |
| Encrypted beacon | 66,67% | 0,418 | 20% |
| Scan/burst | 0% | 0,115 | 0% |
| SSH brute-force behavior | 53,33% | 0,487 | 20% |
| SSH policy | 50% | 0,352 | 12,50% |
| SSH new path | 38,89% | 0,348 | 33,33% |
| TLS policy | 13,33% | 0,492 | 20% |

Không thấy IF vượt trội nhất quán. Hai hệ đều bỏ sót toàn bộ AiTM fixture và scan/burst ở ngưỡng đã chọn. Không suy ra khả năng phát hiện zero-day từ F1 chung.

**RQ5 · E5–E6.** Huấn luyện 26/11, hiệu chỉnh 27/11 và kiểm tra 01/12/2026 cho 1.550 FP trên 1.722 benign. Ngày đầu chỉ có 40 benign. Thay đổi thành phần nhóm và số lượng quan sát có thể giải thích một phần chênh lệch, chưa cô lập được drift phần mềm. [Thí nghiệm chuyển miền lịch sử](week11_robustness_compliance_report.md) có FPR 90,08% khi chuyển fusion NF-UQ sang Zeek trước hiệu chỉnh. Phép che version, cipher, cipher class, curve và group class là mô phỏng mất trường. AP tăng nhưng bỏ sót tăng từ 5 lên 21 tại ngưỡng giữ nguyên. Không suy đoán SNI/ALPN bị ẩn.

**RQ3 · E7.** Gom 126 cảnh báo thành 37 nhóm host nguồn và cửa sổ, giảm từ 337,8 xuống 99,2 mục/1.000 phiên. Precision theo phiên là 92,06%, theo nhóm 91,89%. Đã chạm 34/34 cửa sổ dương, độ trễ trung vị từ phiên dương đầu đến cảnh báo đầu là 0 giây theo đồng hồ dữ liệu. Kết quả chứng minh giảm số mục cần đọc. Chưa chứng minh tăng precision hoặc giảm độ trễ xử lý trực tuyến.

## 3. RQ4 · E8–E10 và kiểm chứng tác động

**Hunt.** Trong 37 incident có 9 mapping, cả 9 có session và tín hiệu đi kèm, khớp candidate trong manifest. Gồm 3 T1573 và 6 T1021.004. Không tự gắn T1071.001 theo cổng. Chứng thư bất thường đơn lẻ chuyển sang kiểm tra chính sách. T1557 yêu cầu đồng thời TLS policy và bất thường chứng thư trên cùng phiên. Candidate chỉ là nhãn tham chiếu. Không báo 100% precision do chuyên gia xác nhận. Agent offline dùng template. Chưa có thí nghiệm LLM-only và hybrid với đánh giá hallucination độc lập.

**Demo có thể truy vết.** [inc_6e02014ed9e33a09](final/example.json) có phiên C6bfpt1KKfL9zQ7SQi, TLS quan sát được và ba cảnh báo thời gian ít dao động. T1573 là giả thuyết. Verifier đánh giá medium, đề xuất R4 kiểm tra cấu hình. Không có phê duyệt nên controller từ chối. Cửa sổ 135 của cùng nguồn sau đó còn 5/5 phiên cảnh báo. Không suy luận containment thành công từ dữ liệu đã ghi.

**Phản hồi.** Không có thay đổi network trong 37 incident production mô phỏng. Theo dõi được 18 incident ở cửa sổ sau, trong đó 13 còn cảnh báo và 5 không còn cảnh báo. 19 incident hết dữ liệu, để trống follow-up. Với đề xuất chưa thi hành, verifier trả NO_RETEST_REQUIRED cho kiểm tra tác động hành động. [Bộ kiểm tra simulator riêng](final/response.json) gồm 29 ca theo policy, đúng 29/29, unsafe 0, vi phạm 0, rollback thành công 4/4. Thời gian containment mô phỏng trung bình 31,7 ms. Duyệt 6/7 là kịch bản giả lập, không phải khảo sát người thật.

**Giới hạn thực nghiệm.** E3 chưa có fingerprint thật. E8 chưa so sánh ba chế độ LLM. E9 chưa chạy cùng một tập nhãn chuyên gia ở cả ba nhánh không can thiệp, đề xuất và can thiệp. E10 bao phủ các file dữ liệu liệt kê trong audit, không xác nhận dữ liệu Drive, nguồn thô ngoài danh sách hay mọi phiên bản của notebook. Bản demo không cần tài khoản cloud.

## 4. Kiểm chứng bổ sung và quy trình tái lập

**NF-UQ.** Trong lần xử lý đầu, 20 giá trị tốc độ tràn float32, nhãn ransomware viết thường không khớp tên họ định giữ lại. Đã thay giá trị vượt miền bằng 0, tính thống kê train bằng float64, so khớp họ không phân biệt hoa thường và xuất lại tất cả partition từ 652.109 dòng đã chọn. Đã kiểm tra giá trị hữu hạn, session ID duy nhất và không có ba họ trong train/val. Không chạy lại từ đầu 13 GB CSV sau sửa, dữ liệu đầu vào cho bước chia lại là các dòng metadata đã chuẩn hóa của lần đầu.

[IF trên NF-UQ](final/nfuq.json) học từ 104.299 benign trong 420.897 dòng train. Dùng 40 feature sau log1p, 100 cây, seed 42. Chọn phân vị 95% của benign trong 90.188 dòng validation. Trong 141.024 dòng test có 33.352 benign, FPR thực 4,71%. Mỗi họ dưới đây được ghép riêng với toàn bộ benign test.

| Họ chưa thấy | Số phiên | Recall | AP |
|---|---:|---:|---:|
| ransomware | 1.354 | 7,39% | 0,1653 |
| Shellcode | 562 | 51,07% | 0,1969 |
| Worms | 73 | 30,14% | 0,0164 |

**Context lab.** Đối chiếu bản manifest v2 với bản gốc CRLF có SHA-256 bắt đầu 9e9539a6. Bản Git dùng LF. Tiền xử lý ban đầu giữ phiên có nhãn, tạo host token từ HMAC-SHA256 theo protocol và host, giữ 32 ký tự hex. Khóa nằm ngoài artifact. Mã [lab_context.py](../src/features/lab_context.py) tính lại các trường context và đối chiếu từng dòng. Lịch sử theo nguồn và protocol, chỉ cập nhật sau khi xử lý xong các phiên đồng thời. Tính session rate và fanout trên 300 giây, số phiên trước trong 50/100/250 ms, biến động khoảng cách thời gian và cạnh mới. Tách từng cửa sổ TCP để tránh học thứ tự cố định giữa hai fixture. Các cửa sổ do lab cung cấp nên chưa thể suy rộng sang phân đoạn online.

**Kiểm tra phụ thuộc graph.** Ba trường new_edge_score, is_new_src_host và is_new_src_in_context gần với định nghĩa nhãn SSH new path. RF chỉ dùng ba trường đạt F1 0,5046 và recall SSH new path 66,67%. Khi loại ba trường này, RF đạt F1 0,9180 và recall SSH new path 83,33%. Không coi cạnh mới là bằng chứng độc lập của xâm nhập.

**Kiểm thử.** [Log hai lượt không trùng nhau](final/tests.txt) ghi 194 + 12 test đạt, 5 bỏ qua, 0 thất bại. Ba cảnh báo đến từ ca kiểm thử chuỗi quá ngắn. Năm ca phụ thuộc checkpoint lịch sử tuần 5–8A và 8B. Các notebook kèm repo và checkpoint demo mới đã được kiểm tra riêng. Tập đầy đủ trong build/nfuq chỉ ở máy local. Khi chạy trên clone sạch chưa tạo NF-UQ, 10 test phụ thuộc tập này cũng sẽ bỏ qua.

## 5. Final checklist theo mục 23

Đánh giá theo phạm vi Đại học. **16 mục có bằng chứng đạt, mục 16 đạt một phần.** Cần phân biệt các checkbox với các phép so sánh nghiên cứu còn giới hạn trong mục 3.

| # | Trạng thái | Nội dung và bằng chứng |
|---|---|---|
| 1 | Đạt | [Trust model](system_trust_architecture.md) và README có sensor, store, detector, agent, controller, approval gate. |
| 2 | Đạt | [Threat model](week2_dataset_sr_cr_attack_matrix.md) phân biệt crypto, C2, SSH và bối cảnh TCP. |
| 3 | Đạt | SR và CR đối chiếu ở tuần 2. Các incident trong build/final/incidents.json có verifier, event ID, graph và lý do quyết định. |
| 4 | Đạt | [Audit](final/privacy.json) bao phủ 99 file. Có kiểm thử giá trị HTTP trong conn_state và IP sau dòng 500. |
| 5 | Đạt | [Schema phiên bản phát hành](../data/schemas/release_fields.json) loại raw SNI/SAN. |
| 6 | Đạt | Cấu hình Zeek chỉ bật bốn stream, qua kiểm tra cú pháp và không có PCAP trong release. |
| 7 | Đạt | Rules, RF, IF, LSTM, ablation và model cards. |
| 8 | Đạt | Chặn kết luận fingerprint-only, không dùng fingerprint làm chứng cứ duy nhất. |
| 9 | Đạt | Có holdout host nguồn và kiểm tra thời gian toàn cục riêng. |
| 10 | Đạt | [Leave-one-out](final/experiments.json) và IF ba họ chưa thấy trên dữ liệu công khai. |
| 11 | Đạt | Che năm trường TLS khi inference và đo F1, AP, Brier, FPR. |
| 12 | Đạt | Có observed signals, event/session ID và abstain. Mapping là giả thuyết, không xác nhận C2. |
| 13 | Đạt | Chặn tự động production, scope, TTL, rollback và audit trong simulator. |
| 14 | Đạt | Chấm riêng 29 ca response và kiểm tra rollback. |
| 15 | Đạt | Seed, lockfile, schema, version, mã tạo checkpoint và báo cáo số liệu. Khóa ngẫu nhiên thay đổi host holdout NF-UQ giữa các lần chuẩn bị dữ liệu. |
| 16 | Một phần | Đã ghi nguồn, điều kiện sử dụng, quy trình xử lý, generator và giao thức phát lại lab. Chưa đủ cấu hình và nhật ký thu gốc từng chiến dịch để xác nhận tái tạo nguyên trạng từ mạng. |
| 17 | Đạt | Demo offline tính điểm mới, verify, map, propose và kiểm tra cửa sổ sau cùng nguồn. Hai incident có cả mapping và follow-up. Tác động rollback đo riêng bằng mô phỏng. |

### Kiểm tra bổ sung cho mục 17 với Zeek log chưa gán nhãn

Chế độ [phân tích log mới](../README.md#phân-tích-zeek-log-chưa-gán-nhãn) sử dụng trực tiếp checkpoint đã huấn luyện. Bộ [dữ liệu minh họa](../examples/zeek/) gồm 9 phiên SSH và 1 phiên TLS tổng hợp, độc lập với tập đo 373 phiên. Với ngưỡng 0,46, toàn bộ 10 phiên minh họa vượt ngưỡng và được gom thành 3 hồ sơ theo nguồn và cửa sổ. Agent chưa xác nhận hành vi độc hại trong cả ba hồ sơ. Cụm 8 phiên SSH có giả thuyết T1110 dựa trên tần suất kết nối. Log không cung cấp bằng chứng về kết quả xác thực.

Một nguồn còn cảnh báo ở cửa sổ tiếp theo. Hai hồ sơ còn lại không có cửa sổ sau để đối chiếu. Bộ mô phỏng từ chối hai đề xuất cần phê duyệt và tạo một phiếu theo dõi, không thay đổi mạng. Đây là kiểm tra tích hợp. Các phiên tổng hợp không có nhãn kiểm chứng để ước lượng tỷ lệ báo nhầm. [Kiểm thử tự động](../tests/test_zeek_inference.py) sử dụng phản hồi Gemini mô phỏng, kiểm tra nội dung gửi đi và xác nhận không huấn luyện lại khi suy luận.

## 6. Từ rủi ro tới bằng chứng

| Kịch bản | SR/CR | Tín hiệu và cơ chế | Bằng chứng, phản hồi và kiểm tra lại |
|---|---|---|---|
| TLS có dấu hiệu liên lạc đều | SR-02/04/05, CR-01/05 | Phiên TLS, thời gian, RF và rule periodic | [Ví dụ T1573](final/example.json), R4 chờ duyệt, cửa sổ 135 vẫn có cảnh báo. |
| Thay đổi chứng thư | SR-03/05, CR-02 | Trạng thái và enrollment, kiểm tra policy | Không kết luận T1557 chỉ từ chứng thư. R4 đề nghị rà soát trust và kiểm tra conformance. |
| Đường SSH mới | SR-04/05/08, CR-04/05 | KEX, hai chiều, cạnh mới, context | 6 candidate T1021.004. Không đủ cửa sổ sau cho các case này. |
| Giảm quan sát | SR-01/09, CR-03/06 | Mask trường, audit file | 21 FN sau masking, cần hiệu chỉnh lại. Không suy đoán dữ liệu ẩn. |
| Phản hồi quá mức | SR-06/07 | Guard, phê duyệt, thời hạn | [Simulator](final/response.json) kiểm tra từ chối, rollback 4/4, không thay đổi mạng thật. |
