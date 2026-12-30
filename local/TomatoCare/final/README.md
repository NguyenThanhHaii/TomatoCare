# TomatoCare · S4–S6

PowerShell, D:\AI_Projects. Python 3.13.14, torch 2.8.0+cu128, torchvision 0.23.0+cu128, timm 1.0.32. Các bản còn lại trong TC09/work/environment.txt. Giữ cấu trúc thư mục như máy gốc. Khi tái lập dùng bản sao có TC09_U trống, work chỉ có dữ liệu S0–S3 và không có ZIP đầu ra. Dùng đúng nguồn của HEAD và final trong gói. Không chạy với -O.

~~~powershell
$py=".\tc09_local\venv\Scripts\python.exe"
$env:TEMP=$env:TMP="D:\AI_Projects\tc09_local"
$env:TORCH_HOME="$env:TEMP\torch"
$env:HF_HOME="$env:TEMP\hf"
& $py -B -u TomatoCare/final/inputs.py *> tc09_local/features.log
& $py -B -u TomatoCare/final/train.py ULP M0 M1 M2 M3 *> tc09_local/main.log
& $py -B TC09/tools/collect.py TC09_B model
& $py -B -u TomatoCare/final/selection.py *> tc09_local/selection.log
& $py -B -u TomatoCare/final/candidate.py *> tc09_local/candidate.log
& $py -B TomatoCare/final/pack.py main
~~~

Kiểm tra exit code 0 sau từng lệnh. inputs kiểm hash ảnh và tạo cache FP32 theo thứ tự split.csv. Đo đối chiếu 16 ảnh đầu mỗi tập với forward đủ mạng. order_N.npy là chỉ số từ 0 vào các hàng train, chia liên tục theo batch, không bỏ batch cuối. Cache đầu vào Stage 4 chỉ dùng khi các lớp trước đó đóng băng. Chạy lại train với cùng mã sẽ bỏ qua done có SHA đúng. Nếu ngắt giữa chừng lưu riêng thư mục run chưa hoàn tất rồi chạy lại mã đó từ đầu. Mỗi best.pth chứa toàn mạng, dùng strict=True. Logit i tương ứng hàng i của predictions.csv. Không đổi đầu vào, thứ tự hay code khi resume. selection gọi verify.py trước khi xét nhóm 360. candidate gọi policy.py, dùng API preprocess trực tiếp và thử ONNX ngoại tuyến, không gọi HTTP. Tệp ONNX chỉ xuất logits. Nếu tái chạy candidate, dùng thư mục kết quả mới để bảo toàn phép đo cũ.

## Nhóm phụ sau ZIP chính

~~~powershell
& $py -B -u TomatoCare/final/legacy.py *> tc09_local/legacy.log
& $py -B -u TomatoCare/final/train.py A1 A2 A3 LR1 LR2 BS1 BS2 AUG1 AUG2 *> tc09_local/supplementary.log
& $py -B -u TomatoCare/final/audit_runs.py ULP M0 M1 M2 M3 R0 A1 A2 A3 LR1 LR2 BS1 BS2 AUG1 AUG2 *> tc09_local/replay.log
& $py -B -u TomatoCare/final/numeric.py *> tc09_local/numeric.log
& $py -B TomatoCare/final/pack.py aux
~~~

Lượt gốc chạy hai lệnh đầu trong hai tiến trình độc lập. Log nhánh phụ ban đầu mang tên aux.log, đổi tên khi đóng gói để tương thích Windows. audit_runs.py kiểm SHA của ZIP chính gốc trước khi so sánh. Để tái lập trên máy khác cần giữ nguyên bản ZIP này ở đường dẫn TC09/TC09_S4-S6.zip. R0 dùng train_ids.csv theo thứ tự metadata gốc và RandomSampler, 2 worker, rút sanity batch trước epoch 1, không sử dụng cache. Chỉ so sánh R0 trong phạm vi Val 816 riêng. AUG dùng ảnh Train RGB trong RAM, thực hiện lại biến đổi và trích đặc trưng mỗi batch. Các nhánh A chỉ thay thành phần sau khi tải strict ULP, không nối tiếp. Kiểm lại toàn mạng bằng batch 32 từ ảnh gốc sau khi huấn luyện.
