# Giao thức thực nghiệm khóa trước khi chấm

Mục tiêu là giải thích được từng thay đổi và kiểm tra được kết quả. Nhóm thí nghiệm và vai trò dữ liệu đã chốt. Các giá trị cụ thể như số epoch tiếp tục, ngưỡng chấp nhận, lưới tham số và dung sai dưới đây là mặc định triển khai đề xuất trong V2. Ghi mọi thay đổi kỹ thuật và lý do trước khi xem kết quả liên quan. Không chọn phiên bản theo Test.

## EXP01 · So sánh công bằng với 10 CNN

D1 RGB, resize trực tiếp 224×224 bilinear, tensor [0,1], chuẩn hóa mean [0.485,0.456,0.406], std [0.229,0.224,0.225]. Cùng thứ tự nhãn và split. Lấy pretrained ImageNet, đóng băng eval cả BN, dùng GAP và một Linear(d,4) mới. B01–B10 theo notebook, ULP lấy norm sau GAP trước head của UniRepLKNet-A. Không dùng logit ImageNet làm đặc trưng. Cache theo SHA weights, split, ảnh, preprocessing và lớp trích xuất. Không augmentation. AdamW, CE, lr 0.001, weight decay 0.05, batch 32, 5 epoch, seed 42, không scheduler. Xáo trộn torch.randperm bằng generator CPU seed 42 liên tục qua các epoch. Dùng Macro-F1 trên model 408, hòa chọn epoch sớm nhất. Ghi weights, thiết bị và thời gian riêng. So sánh cùng giao thức probe, chưa đại diện tối ưu từng kiến trúc.

## EXP02 · Tái lập và đối chứng hai yếu tố

R0 tái lập cấu hình TomatoCare gốc trên D1. Kiểm tra config thực, dự kiến head CE, lật ngang p=0.5, 5 epoch, batch 32, lr 0.001, AdamW, seed 42, wd 0.05, Val cũ 816. Giữ riêng, không dùng R0 để chọn hoặc khởi tạo M, không để R0 ảnh hưởng T hay tau. Kiểm thử checkpoint có sẵn chỉ là kiểm thử. Nếu yêu cầu nhân bản nghĩa khác, ghi giới hạn.

Kiểm tra cấu trúc theo checkout. UniRepLKNet-A có 4 stage, depths (2,2,6,2), dims (40,80,160,320). Đối chiếu kernel từng block, nhánh giãn cách, SE và GRN với mã thực. Đầu ra một ảnh là 4 logits z. CE mẫu i bằng logsumexp(z_i) trừ z_i ở nhãn đúng. WCE dùng w_c=3816/(4 n_c) từ Train, n=(1113,700,1337,666). Mỗi batch lấy tổng w_y CE chia tổng w_y. Dùng CrossEntropyLoss(weight=...) trên logits, không softmax trước loss. Cộng tử và mẫu qua batch khi ghi loss cả epoch. Ghi cả CE chung để so sánh.

Mỗi M bắt đầu độc lập từ cùng SHA checkpoint ULP tốt nhất, khởi tạo lại optimizer và seed, cùng batch 16, 3 epoch tiếp tục, wd 0.05, không augmentation, head lr 0.0001. M0/M1 chỉ bật gradient head. M2/M3 mở thêm stages[3] và norm cuối lr 0.00001. Giữ stem, downsample và stage 1–3 frozen eval. Những phần mở được train đúng chế độ, log gradient từng nhóm và kiểm tra tham số thực thay đổi. Không cache sau phần đang học. Nếu cache đầu vào Stage 4, kiểm tra tương đương chạy đủ mạng. Khi thiếu VRAM, giảm microbatch đồng bộ cả nhóm, ghi rõ ảnh hưởng BN và cách tích lũy gradient.

M0/M2 dùng CE, M1/M3 dùng WCE. So M2−M0 và M3−M1 để xét FT, M1−M0 và M3−M2 để xét loss. Chọn M theo Macro-F1 Val model, hòa chọn mã nhỏ hơn. Không ép M3 thắng. Báo Recall Early Blight và số Early → Late cùng mẫu số. Một seed chỉ cho kết luận trong cấu hình này.

## EXP03 · Loại bỏ thành phần

A0 dùng lại M2. A1 bỏ SE Stage 4, A2 bỏ GRN Stage 4, A3 bỏ block cuối của Stage 4. Mỗi lần tải nghiêm ngặt cùng ULP rồi chỉ đổi một thành phần, cùng lịch M2, không nối tiếp. Kiểm tra tên module, shape, số vị trí và forward hook trước/sau. Dùng Identity chỉ khi tensor giao diện tương thích. Nếu không tìm thấy module hoặc nhánh không tác động, ghi rõ. Đây là can thiệp khi tiếp tục học, chưa đo huấn luyện từ đầu. Chỉ chấm Val model cho thí nghiệm phụ.

## EXP04 · Độ nhạy

ULP làm mốc. Đổi từng tham số riêng, lr 0.0003/0.001/0.003, batch 16/32/64, không tăng cường hoặc lật ngang 0.5 hoặc lật kèm xoay ±10 độ và ColorJitter brightness/contrast 0.15. Chỉ biến đổi Train, lấy lại đặc trưng theo ảnh đã biến đổi từng epoch. Không dùng lại cache tĩnh cho hai nhánh tăng cường. Giữ head ban đầu và thứ tự mẫu giống nhau. Ghi Macro-F1, thời gian, VRAM và số bước optimizer. Không đếm mốc lặp là method mới.

## EXP05 · Tin cậy

Sau khi chọn M, fit T dương trên cal 204 bằng NLL của softmax(z/T), log T trong [-4,4]. So C0 (T=1) và C1 (T đã fit) bằng NLL, Brier tổng bốn lớp trung bình theo mẫu và ECE 10 khoảng rộng 0.1. T không thay đổi thứ tự logits. Chỉ số trên cal là kết quả khớp, đánh giá cuối báo riêng.

MSP là xác suất lớn nhất sau hiệu chỉnh. Dùng threshold 204 duyệt tau=0.50…0.95 bước 0.05. Chọn độ bao phủ lớn nhất trong các ngưỡng có coverage ≥50% và accuracy trên nhóm OK ≥95%, hòa lấy tau nhỏ hơn. Đây là tiêu chí thiết kế, không bảo đảm trên dữ liệu khác. Nếu thiếu ngưỡng đạt, tau=null và mọi dự đoán hợp lệ chuyển UNCERTAIN. OK khi MSP ≥ tau, còn lại UNCERTAIN. Timeout hoặc model lỗi trả FALLBACK, cho nhập thủ công. Tệp không hợp lệ bị từ chối riêng. Không làm tròn trước so sánh. Focal loss, entropy, energy và Grad-CAM offline chỉ làm khi còn thời gian, không dùng để thay kết luận sau khi xem Test.

## EXP06 · Đánh giá và phân tích lỗi

Sau khóa, D1 Test nội bộ cho B01–B10, ULP và các M đã đăng ký. D2 cho M đã chọn và bản demo nếu khác, thêm B tốt nhất theo Val model khi có thể. Báo số đúng/n, Accuracy, Macro-Precision/Recall/F1, F1 từng lớp, ma trận hàng thật cột dự đoán. Tách nhóm OK, số OK sai, tỷ lệ chuyển xem lại. Không tính accuracy_OK khi mẫu số bằng 0. D3 chỉ đo tỷ lệ chấp nhận nhầm và chuyển xem lại theo nhóm. Không trộn ba tập. Chọn tối đa 20 lỗi thật, ưu tiên lỗi điểm cao và các cặp hay nhầm, ghi ID, nhãn, điểm, khả năng nguyên nhân và giới hạn. Nếu ít hơn báo số thật. Không thay đổi cấu hình theo lỗi cuối.

## EXP07 · Độ phức tạp và triển khai

Đo tham số tổng/học được, MACs và toán tử chưa đếm, nêu quy ước 1 MAC ≈ 2 FLOPs cho phép nhân cộng. Tách lúc train và sau gộp. Báo kích thước MiB, RAM tiến trình/container, VRAM và latency p50/p95. Batch 1, warmup 10, 100 lượt, cùng đầu vào, phần cứng, CPU threads, phiên bản, đồng bộ nếu dùng CUDA. Tách tiền xử lý, suy luận, HTTP, cold start. Xem VERIFY.md cho quy trình gộp và kiểm thử.

## Ưu tiên khi sát giờ

B01–B10 song song ULP → M0–M3 → thử policy, export, Docker. Chạy R0, A1–A3, độ nhạy và đo chi phí theo thời gian thực còn lại. Dành thời gian chấm sau khóa và in. Bỏ phần tùy chọn trước, báo bảng run còn thiếu, không bù bằng số lịch sử. Dùng bản đã kiểm chứng để diễn tập khi nhánh mới gặp lỗi, ghi rõ model nào thực sự phục vụ.
