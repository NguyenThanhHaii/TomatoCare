# TomatoCare Lab · UI_05

Mở http://127.0.0.1:8014/ trên máy thi. Swagger tại /docs. Lab phục vụ duy nhất một tiến trình và không cần dịch vụ 8012. React dùng chung mã hiệu ứng, font và hình lá ở bước build. Lúc chạy FastAPI chỉ dùng dist riêng, không đọc DB, phiên hay lịch sử sản phẩm. Mã M2 và kiểu Envelope được import từ backend trong repo, không cần chạy backend đó.

## Chuẩn bị

Xem [hướng dẫn máy mới](../../../QUICK_START.md). Năm thẻ phân tích dùng Validation. Mục Đánh giá cuối lấy số liệu từ báo cáo S8 riêng.

GET /health và POST /compare chỉ thuộc Lab trong hợp đồng mới. /health cũ tại 8012 vẫn là adapter M2. Gửi multipart trường file, JPG hoặc PNG đến 10 MiB và 20 MP. Mỗi lần chạy luôn trả 11 hàng theo thứ tự M2, B01–B10. Hàng lỗi có error, không có phiếu. wall_ms là thời gian từ giải mã đến hết lượt, inference_ms đo trên từng mô hình, không bao gồm hiệu ứng giao diện. Ảnh được xoay theo EXIF, đổi RGB, resize thẳng bilinear, chuẩn hóa một lần thành cùng tensor float32. Các baseline dùng softmax T=1, không áp ngưỡng M2. M2 giữ T và tau của policy chính thức. Không dùng phiếu làm kết luận hoặc thay cho số liệu Validation.

