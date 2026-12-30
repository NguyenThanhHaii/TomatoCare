# Dữ liệu và vai trò của từng tập

## D1 · PlantVillage TomatoCare 4 lớp

Gắn đúng phiên bản có metadata.csv, labels.json và images/. Cột cần có là image_path, label, label_id, sha256, split. Dùng Python 3.10+ và chạy từ TC09, thay đường dẫn theo máy.

    python tools/split.py ../tomatocare_data work/split.csv

| Tập | Healthy 0 | Early Blight 1 | Late Blight 2 | Leaf Mold 3 | Tổng |
|---|---:|---:|---:|---:|---:|
| train |1113|700|1337|666|3816|
| model |119|75|143|71|408|
| cal |60|37|72|35|204|
| threshold |59|38|71|36|204|
| test |240|150|286|144|820|

Tổng 5.452. Giữ Train và Test gốc. Chia Val 816 theo lớp và nhóm SHA-256, seed 42. model chọn epoch và mô hình, cal học T, threshold chọn tau. Kiểm tra tệp và nhãn toàn bộ khi tạo manifest, không dùng điểm Test để chọn. Test nội bộ đã từng dùng trong thực hành, ghi rõ giới hạn này. So SHA-256 của split.csv giữa Kaggle và laptop theo byte, không mở và lưu lại bằng Excel. Nếu khác, so phiên bản dữ liệu và đường dẫn tương đối, không bỏ kiểm tra.

EDA gồm phân bố lớp/tập, kích thước, tệp hỏng, nhóm trùng thật, ảnh ví dụ trên Train. Lịch sử có 14 nhóm trùng, đo lại trên bundle. Kiểm tra gần trùng và cùng lá ở tất cả các tập bằng pHash và xem tay, ghi quy tắc, số cặp nghi vấn và quyết định. Không tự xóa ảnh làm thay đổi split. Nếu có rò rỉ, ghi giới hạn và ngừng kết luận độc lập đến khi xử lý.

## D2 · Sưu tầm ảnh ngoài PlantVillage

Trang 4 PDF yêu cầu phần Test phải tự thu thập. Phương án dưới đây do sinh viên tự tuyển chọn từ nguồn mở, không phải tự chụp. Chưa có xác nhận rằng thầy chấp nhận cách hiểu này. Hỏi ngay, vẫn làm thí nghiệm độc lập trong lúc chờ. Nếu bắt buộc tự chụp, chỉ báo là đánh giá bổ sung và ghi thiếu minh chứng tự chụp khi chưa có.

A. M. N. Malik, S. H. Ali và H. Ali, Tomato Leaf Disease Classification Dataset in Pakistan, Mendeley Data V2, 2026. https://data.mendeley.com/datasets/3mbnb82mxd/2
B. I. Hossain và cộng sự, Tomato leaf diseases, Mendeley Data V1, 2025. https://data.mendeley.com/datasets/93h9p62kg4/1

Cả hai trang công bố ghi CC BY 4.0, có bốn nhãn cần tìm. Ghi công tác giả, DOI, phiên bản, URL, ngày tải, giấy phép https://creativecommons.org/licenses/by/4.0/ và thay đổi. Đọc mô tả và kiểm tra tệp thực tế. Không đánh đồng Cercospora Leaf Mold với Leaf Mold. Xác minh ảnh thật sự khác PlantVillage, loại bản trùng, bản tăng cường và ảnh quá giống. Nếu nguồn có dấu hiệu tái đóng gói PlantVillage, loại nguồn đó. Không coi mô tả tác giả là đảm bảo độc lập.

1. Tải và giải nén riêng. Lập 8 thư mục A/0, A/1, A/2, A/3, B/0, B/1, B/2, B/3 dưới external_pool. Đặt ảnh ứng viên đúng nhãn (0 Healthy, 1 Early Blight, 2 Late Blight, 3 Leaf Mold), giữ đường dẫn nguồn, không dùng mô hình để lọc. Giữ ít nhất 12–15 ứng viên mỗi ô khi có thể. Ghi lại cách ánh xạ và ngày lấy.
2. Từ TC09 chạy python tools/sample.py ../external_pool ../metadata.csv ../review.csv --date YYYY-MM-DD. Cần Pillow. Tệp metadata.csv từ bộ TomatoCare có cột sha256. Công cụ loại trùng byte, chưa phát hiện mọi bản gần trùng. Tạo danh sách ưu tiên ngẫu nhiên cố định. Duyệt lần lượt trước khi xem dự đoán, loại ảnh sai nhãn nguồn, đa bệnh không rõ, trùng lá hoặc hỏng. Ghi quyết định KEEP, DROP kèm lý do. Soát gần trùng với tập gốc bằng pHash và xem thủ công nếu được. Ảnh khó hợp lệ vẫn được giữ.
3. Cố định 10 ảnh đầu hợp lệ mỗi lớp mỗi nguồn, mục tiêu 80 ảnh. Nếu không đủ, ưu tiên phương án dự phòng 5 ảnh/lớp/nguồn, tổng 40 ảnh. Nếu chỉ một nguồn hợp lệ, lấy tối đa 10/lớp từ nguồn đó và nêu rõ. Nếu thiếu, báo số thật, không nhân bản. Mỗi ảnh chỉ một lần. Tạo external_manifest.csv chỉ chứa hàng KEEP đã chọn, ghi SHA-256 của manifest và khóa danh sách trước inference. Chọn một số ảnh Val riêng để thử code. Chưa có ảnh thực nghiệm trong gói này.
4. Chấm tối thiểu M đã chọn và bản dùng demo nếu khác. Thêm đối chứng mạnh nhất theo Val khi đủ giờ. Ghi số đúng/n, bảng theo lớp, số sai nhưng được OK, số cần xem lại, giới hạn nhãn nguồn. Nếu đủ 80, mỗi ảnh làm thay đổi accuracy 1,25 điểm phần trăm. Nếu đủ 40, mỗi ảnh làm thay đổi accuracy 2,5 điểm phần trăm. Không suy rộng kết quả thành độ chính xác cho nông hộ Việt Nam.

## D3 · Ảnh ngoài phạm vi

Mục tiêu 40 ảnh, gồm 15 lá cà chua bệnh khác, 15 lá loài khác và 10 ảnh không phải lá. Dùng nguồn công khai có quyền sử dụng, giữ riêng manifest với sample_id, group, URL, tác giả, license, ngày lấy, file, sha256 và lý do chọn. Loại bản trùng D1/D2 và trùng trong nhóm. Chốt trước khi dự đoán. Không gán nhãn thứ năm. Nếu thiếu ảnh, ghi đúng mẫu số. Với mỗi nhóm, báo số OK nhầm/chạy hợp lệ, UNCERTAIN và lỗi kỹ thuật riêng. Không gọi cơ chế MSP là bộ xác minh lá cà chua. Không dùng D2 hoặc D3 để chỉnh ngưỡng.

Hai nguồn D2 là ứng viên. Kiểm tra lại giấy phép và ánh xạ ở thời điểm tải trước khi dùng cột điền sẵn của sample.py. Lưu file gốc riêng ở máy, không đưa vào kho công khai.
