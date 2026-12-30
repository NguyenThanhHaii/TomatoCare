# TomatoCare · Nhận diện bệnh lá cà chua bằng học sâu
**Nguyễn Thanh Hai · MSV 2351260650 · 65TTNT · Đại học Thủy lợi**

Từ ảnh camera hoặc tệp, hệ thống phân loại theo thứ tự Healthy, Early Blight, Late Blight, Leaf Mold. Người dùng xem lại trước khi lưu, quản lý cây, lịch sử và phản hồi. Kết quả mang tính tham khảo, đặc biệt với ảnh thực địa.

[Website Render](https://tomatocare-production.onrender.com) · [Swagger](https://tomatocare-production.onrender.com/docs) · [Chạy trên máy mới](QUICK_START.md) · [Tài nguyên](ARTIFACTS.md) · [GitHub Actions](https://github.com/NguyenThanhHaii/TomatoCare/actions)

## Bản chạy và mã nguồn

|Phạm vi|Thư mục|Cách hoạt động|
|---|---|---|
|Render, nhánh release/final-exam|frontend, backend, render.yaml|React/Vite → FastAPI → ONNX Runtime CPU. SQLAlchemy dùng PostgreSQL và Supabase Storage riêng tư.|
|UI_05 tại 127.0.0.1:8012|local/TomatoCare, compose.yaml bên trong|Docker phục vụ web và API cùng origin, SQLite và ảnh trong volume garden.|
|Lab tại 127.0.0.1:8014|local/TomatoCare/research_local|FastAPI độc lập, React, PyTorch/TorchVision và ONNX. So sánh 11 mô hình và xem số liệu đã lưu.|
|Nghiên cứu|local/TC09, local/TomatoCare/final, local/TC09_S7 và TC09_S8|Notebook đối chứng, cấu hình, huấn luyện, đánh giá và lập biểu đồ. Các đường dẫn workspace cũ tương ứng với local/.|

Nguồn nộp giữ riêng hai bản để tránh trộn cách nạp model và cấu hình lưu trữ. [Hợp đồng API](docs/API_V2.md) và Swagger tại `/docs`. Gửi multipart `file` tới `POST /api/v1/predict`. Giữ cookie và mã xem lại để lưu đúng ảnh trong cùng phiên. Một lượt suy luận tại một thời điểm, khi bận có thể trả 429. Lab dùng `POST /compare` và `GET /health`, phiếu so sánh không quyết định kết quả sản phẩm.

## Thực nghiệm

D1 lấy từ [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), chọn bốn lớp cà chua. Xem [dữ liệu](local/TC09/DATA.md) và [cấu hình](local/TC09/runs.csv). M2 dùng UniRepLKNet-A, tinh chỉnh stage 4, norm và đầu phân loại từ ULP. Ảnh RGB 224 × 224, bilinear, chuẩn hóa ImageNet, chia logits cho T = 0,45829121664014927 trước softmax. Điểm cao nhất dưới 0,55 trả UNCERTAIN.

|S8 · D1 Test|B08 DenseNet121|ULP|M0|M1|M2|M3|
|---|---:|---:|---:|---:|---:|---:|
|Đúng trên 820|794|752|754|751|762|765|

M2 đạt accuracy 92,93%, Macro-F1 92,27%. B08 đạt Macro-F1 96,45%. M2 đã chọn theo Validation trước Test. ECE Test tăng từ 0,03466 lên 0,03676 sau hiệu chỉnh. Có 51 dự đoán sai trong 812 lượt OK. D2 đúng 13/40, D3 chấp nhận nhầm 35/40 ảnh ngoài phạm vi. D4 đổi lớp ở 3/14 cặp, nhãn chưa xác minh nên không báo accuracy. Cần thêm ảnh thực địa có nhãn chuyên gia và kiểm tra khả năng từ chối ảnh ngoài phạm vi. Xem Evidence/S8/index.html sau khi giải nén gói minh chứng.

## Kiểm thử và triển khai

Tại gốc bản nộp, dùng Python 3.13 trong môi trường ảo sạch và Node 22.

~~~sh
python -m pip install -r backend/requirements-test.txt
python -m pytest -q tests
npm --prefix frontend ci
npm --prefix frontend run build
docker build -f backend/Dockerfile -t tomatocare:check .
~~~

CI kiểm tra cú pháp, test không cần trọng số, build web và Docker cho push và PR vào hai nhánh có workflow. Không dùng khóa production. [Cấu hình Supabase và bật CD sau CI](QUICK_START.md). Bản nộp không tự triển khai.

## Ghi công
Bốn ảnh minh họa Train dành cho học tập theo [credits](frontend/public/library/credits.txt), CC BY-NC-SA 4.0 theo hồ sơ D1. Tham khảo Mohanty, Hughes & Salathé (2016). [UniRepLKNet](https://github.com/AILab-CVC/UniRepLKNet) có [giấy phép đi kèm](local/TomatoCare/tomatocare/vendor/LICENSE). Giữ thông báo bản quyền của Swagger UI, phông Be Vietnam Pro và các phụ thuộc theo giấy phép từng nguồn. Trọng số và dữ liệu nghiên cứu có điều kiện sử dụng riêng.
