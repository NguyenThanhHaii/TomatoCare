# Chạy TomatoCare trên máy mới
Giải nén Source, mở PowerShell ở thư mục có README. Cần Docker Desktop Linux, Compose v2. Chuẩn bị [artifact](ARTIFACTS.md) trước. Chỉ chạy trên máy trống cổng. Nếu demo đang hoạt động, mở trực tiếp hai URL local thay vì chạy lại.

## UI_05
~~~powershell
cd local/TomatoCare
docker compose build
docker compose up -d --no-build --pull never --wait
~~~
Mở http://127.0.0.1:8012 và /docs, kiểm tra /api/v1/health. Sau khi đã build, chỉ cần lệnh up. Dùng volume garden cho dữ liệu riêng. Không xóa volume. Không dùng cấu hình cloud cho HTTP local.

## Lab
Từ local/TomatoCare, dùng Python 3.13, Node 22. Chuẩn bị các head và done.json trước. Lần đầu cần mạng để tải phụ thuộc và backbone chưa có trong cache.
~~~powershell
py -3.13 -m venv ../tc09_local/venv
$py = "../tc09_local/venv/Scripts/python.exe"
& $py -m pip install -r requirements-dev.txt
& $py -B research_local/artifacts.py
npm.cmd --prefix frontend ci
node research_local/build.mjs
powershell -NoProfile -File research_local/start.ps1
~~~
Dùng snapshot lab.json có sẵn. Không cần chạy prepare.ps1 vì bước dựng lại snapshot cần log nghiên cứu gốc. Các lần sau chỉ chạy start.ps1. Mở http://127.0.0.1:8014, /health và /docs. So sánh cần đủ 11 mô hình. Trên máy demo cũ có thể mở riêng Evidence/S8/index.html. Không ghi đè dist đang dùng.

## Render và Supabase cho mã release tại gốc
1. Với dự án **mới**, chạy docs/DB.sql một lần qua SQL Editor. Nếu role hoặc schema đã có, kiểm tra trước. Qua psql quản trị TLS dùng `\password tc_app` để đặt mật khẩu riêng. Không expose schema tomatocare. Ứng dụng đặt search_path và tạo bảy bảng.
2. Tạo hai bucket private. Đặt candidate.onnx và policy.json tại gốc tc-m2. tc-private chỉ dành cho ảnh đã lưu. Không bật URL public.
3. Dùng .env.example làm danh sách nhập trong Render Environment. DATABASE_URL dùng `postgresql+psycopg://tc_app.PROJECT_REF:PASSWORD_URL_ENCODED@SESSION_POOLER_HOST:5432/postgres?sslmode=require`. Lấy host Session pooler trong Connect, mã hóa URL phần mật khẩu. SUPABASE_URL dùng HTTPS của project, SUPABASE_SERVICE_KEY dùng secret key chỉ phía server. Đặt CORS_ORIGINS đúng origin HTTPS và COOKIE_SECURE=1.
4. Docker context là gốc, Dockerfile là backend/Dockerfile, health tại /api/v1/health. Giữ một worker. render.yaml mặc định tắt tự deploy. Sau khi đưa riêng workflow và tests/test_release.py sang release/final-exam và xác nhận GitHub Actions xanh trên đúng SHA, vào Render → dịch vụ → Settings → Build & Deploy → Auto-Deploy → After CI Checks Pass. Kiểm tra nhánh release/final-exam trước khi lưu. Nếu quản lý bằng Blueprint, đồng bộ autoDeployTrigger thành checksPass trong đợt thay đổi có phê duyệt. [Tài liệu Render](https://render.com/docs/deploys). Không trỏ dịch vụ sang nhánh submission.
