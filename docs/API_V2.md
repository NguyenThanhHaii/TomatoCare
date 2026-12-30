# Kiến trúc và API thực thi

Ứng dụng web responsive chạy trên điện thoại và máy tính. FastAPI phục vụ React Vite và Swagger cục bộ. Không cần gửi ảnh lên Internet khi dùng local. Một worker dùng chung phiên ORT CPU 2 intra, 1 inter. Chọn cách này để không nhân đôi RAM và không phải phân phối trọng số cho trình duyệt. Giới hạn một lượt suy luận đồng thời, chấp nhận 429 khi có tải dồn. Mã review trong RAM có hạn 30 phút, tối đa 1024 mã. Khi restart, các mã chưa lưu mất hiệu lực, lịch sử đã lưu thuộc cơ sở dữ liệu.

## HTTP

UI_05 tách 16 thao tác nghiệp vụ ở 8012 và [sáu GET Validation tại 8014](../research_local/README.md). Không có proxy giữa hai ứng dụng.
OpenAPI 3.1 sinh từ ứng dụng ở /openapi.json. Mở /docs dùng bundle và favicon local. Tiền tố /api/v1. Thành công trả message, data và meta gồm request_id trùng X-Request-ID, timestamp UTC đuôi Z và api_version v1. Tạo mới trả 201 và Location, xóa trả 204 rỗng. Lỗi trả application/problem+json có type, title, status, detail, code, request_id, timestamp. Hai adapter /health và /predict trả định dạng cũ, không lộ lỗi nội bộ.

|Phương thức|Đường dẫn|Dữ liệu và quyền|
|---|---|---|
|GET|/health, /model/info|Khả dụng AI, lớp, phiên bản, T và tau|
|POST|/predict|multipart file JPEG/PNG tối đa 10 MiB và 20 megapixel. Không tạo lịch sử. Giữ X-Review-Token ở bộ nhớ trình duyệt|
|GET|/diseases, /diseases/{id}|Danh mục 0–3 đúng thứ tự model|
|GET, POST|/plants|Danh sách phiên, tạo với name và note|
|GET, PATCH, DELETE|/plants/{id}|Xem, cập nhật từng trường, bỏ liên kết cây|
|GET, POST|/predictions|Lọc plant_id và lưu sau xác nhận|
|GET, DELETE|/predictions/{id}|Chi tiết kèm JPEG riêng, xóa ảnh cùng phản hồi và điểm|
|GET, POST|/predictions/{id}/feedback|Danh sách mới trước và ghi thêm nhận xét, không sửa AI|
|GET|/experiments/dataset, models, training, ablation, errors, comparison|Chỉ có ở 8014, đọc từ snapshot Validation|

Danh sách cây, lịch sử và phản hồi dùng page bắt đầu từ 1 và page_size từ 1 đến 100. meta.pagination có page, page_size, total_items, total_pages, has_next, has_previous. Phiên dùng tc_session ngẫu nhiên HttpOnly SameSite Strict. Chỉ lưu digest trong DB. Mọi ID riêng đều được kiểm tra phía máy chủ. Khác phiên trả 404.

POST predictions gửi multipart cùng file, confirmed=true, ticket nhận từ header, action=confirm hoặc correct kèm label tiếng Anh chính xác hoặc unknown. Có thể kèm note và plant_id. AI gốc lấy từ máy chủ sau khi khớp digest ảnh, phiên, thời hạn và phiên bản. Ghi tay dùng action=manual, bỏ ticket, có thể bỏ label. Phản hồi bổ sung dùng JSON với action, label và note. Không dùng request_id để xác thực. Bảy bảng được tạo bằng SQLAlchemy 2. SQLite bật khóa ngoại, PostgreSQL dùng psycopg. Ảnh và DB không có giao dịch phân tán, khi mất kết nối ngay lúc commit cần đối soát kho tệp.

## Đối chiếu chỉ số
D1 PlantVillage theo DATA.md. Mã V001…V408 thay đường dẫn theo thứ tự sample_id tăng dần của cùng tập model. research_local/build_lab.py ghép theo mã gốc và nhãn thật, so ma trận, đếm đúng và tính lại Macro-F1. models lấy comparison.csv và review/audit_result.json. training lấy history.json. ablation đối chiếu metrics.json và predictions.csv với từng nhánh. errors dùng ma trận đã kiểm, hàng thật, cột dự đoán. comparison giữ mã lớp đã dự đoán, không phân tích lại ảnh. Sáu API báo cáo chỉ trả kết quả đã kiểm. POST /compare ở 8014 chạy trực tiếp 11 mô hình trên một ảnh mới, trả rows, votes, success và wall_ms. GET /health của Lab cho biết trạng thái nạp, mã sẵn sàng và mã lỗi.

M2 chọn trong M0–M3, 393/408, Macro-F1 0,9598. B08 đạt 402/408 trong nhóm so sánh frozen head, ULP đạt 387/408. R0 tách riêng 816 ảnh. Chưa đánh giá Test hay tập ngoài. Phiên bản m2-a763909c359c cố định theo SHA. RGB bilinear 224×224, chuẩn hóa float32 theo model_contract.json, logits 1×4, softmax float64 sau chia T một lần. API xử lý hướng EXIF trước resize, preflight không xoay. 16 ca không có sai lệch đáng kể. Ngưỡng so trước làm tròn. Khi tau null luôn UNCERTAIN. Điểm cao không xác nhận đối tượng là lá cà chua.
