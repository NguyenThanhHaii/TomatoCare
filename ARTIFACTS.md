# Artifact và nguồn gốc

Đường dẫn bên dưới tính từ local/ của bản nộp, tương ứng D:/AI_Projects trên máy demo. Hash tham chiếu từ model_contract.json, protocol.json S8 và .ui05_weights/sha256.json. So sánh bằng Get-FileHash -Algorithm SHA256 trước khi chạy. Không lấy tệp từ nguồn không rõ xuất xứ.

- **Có trong Source** · hợp đồng M2, models.json, snapshot Validation, mã nguồn và bốn hình minh họa được ghi nguồn. Không kèm dữ liệu thực nghiệm hoặc trọng số.
- **Cấp riêng từ máy demo** · UI cần hai tệp đầu bảng. Bản Render lấy cùng tệp tại bucket private tc-m2. Lab còn cần TC09_B/B01 đến B10, mỗi thư mục có head.pt và done.json lấy từ kết quả Kaggle của nhóm. Các best.pth phục vụ nghiên cứu, không cần cho UI. Chỉ sao chép khi được chủ sở hữu cho phép.
- **Tải từ nguồn gốc** · [TorchVision](https://docs.pytorch.org/vision/stable/models.html) theo enum trong research_local/models.json. artifacts.py kiểm tra head, lấy backbone từ cache hoặc URL chính thức và tạo local/.ui05_weights/sha256.json. Đối chiếu bảng trước khi mở Lab.
- **Huấn luyện riêng** · [UniRepLKNet-A ImageNet](https://huggingface.co/DingXiaoH/UniRepLKNet/tree/main), unireplknet_a_in1k_224_acc77.03.pth trong cache Hugging Face hoặc truyền đường dẫn checkpoint. SHA-256 theo TC09_U/cache.json là a0ef11d8514590413a11493850e4882bb2c15c4c0203f97481158c7c58d76128. Mã thực nghiệm tham khảo trong TC09 và TomatoCare/final, cần bộ dữ liệu, môi trường, log và manifest gốc. Thiếu các đầu vào này thì chỉ build, chạy test độc lập và xem báo cáo có sẵn. Không tái chọn M2 bằng Test.

|Tệp|SHA-256|
|---|---|
|`TC09_U/M2/candidate.onnx`|`a763909c359cc88fc640290b91dc990c6e80e8ffd6400fb71ff62636e6459098`|
|`TC09/work/policy.json`|`2eed1e3c457f7ca9c1b383cea0c3a2732b6e4cacb88625f46f09c2b8dfa87a6a`|
|`TC09_B/B01/done.json`|`7422d8f1ae0fab8f84e349ccfd56ba4337d8dc62fe822ba217b5f952a0dcdb9a`|
|`TC09_B/B01/head.pt`|`3184b1bb566ad1dbccf48ed571fcfcb3b82016465e18ceb5b6dc1a4664c73d15`|
|`TC09_B/B02/done.json`|`ac74fc399fbfca920a5e5bb00c69ffc47218340dd666ab3664875976ab1c8688`|
|`TC09_B/B02/head.pt`|`eee18568710067b672deadd36149f02a86668824a275821c2f9401ed4705c2d3`|
|`TC09_B/B03/done.json`|`f2d1031df17238574ff8d7866725a892595be2ffcdc55c10a9859232165b989e`|
|`TC09_B/B03/head.pt`|`063f01f7674329c5baa1f55f89c6e3eeb2e1cd537a544c572c05ffc0d938060e`|
|`TC09_B/B04/done.json`|`3e817fed61a4bb0238c04dd879a814dde2e3fb527bfcc229737b8293ef820ee1`|
|`TC09_B/B04/head.pt`|`e94da215c0641872c65e578bf4d60f8cd820e2e058bd59ffd6a89e091788a860`|
|`TC09_B/B05/done.json`|`31057f8d9ca7be3e75d2153e4892dae06e511e4f8b70cf0a3a4660c2af9b0d48`|
|`TC09_B/B05/head.pt`|`176de2549ef1ac04de0286b52b3e1e6a4bb72fb058ec900c1db7f2e1f3192c05`|
|`TC09_B/B06/done.json`|`0c85de47c317f95b21020313affd34bf1c63764c677b7099327e94835c31754a`|
|`TC09_B/B06/head.pt`|`03d11c78393e0118822cf2512ff2c0bb4f67f9f036e33822894c68d9e0e405d1`|
|`TC09_B/B07/done.json`|`303c5dcfee8e3bbcc76579461063829346d289a6eff720b897372f260cbcfb23`|
|`TC09_B/B07/head.pt`|`2f428cfe9507ba36f5852950af191a31c6f30f1c458f21ea492b242763d77ecb`|
|`TC09_B/B08/done.json`|`8ff6c69b7814a0e46269131cfb5102da15396ae148373a8dd9714903eff5ab6f`|
|`TC09_B/B08/head.pt`|`26eee7f84112bacf116e904974f6da8138e6f63a70260f8328bfbae7d6277f50`|
|`TC09_B/B09/done.json`|`be51371d959a6e6af02ed7eb129b95eb04ea53e9ff0f7be3581cf62bda1f37f1`|
|`TC09_B/B09/head.pt`|`e59564027d65c01a05779ab3ae0e65212e5dd030a358da37b9f6c3f5212ab119`|
|`TC09_B/B10/done.json`|`eee22dc9cd22744396279213f3cbbfbfe4d9b7669a23e92b18ea922219c77d48`|
|`TC09_B/B10/head.pt`|`977c35ef45a8143306876e8e72db267404353e3a1854102d18a4a084ce1c0c92`|
|`TC09_U/ULP/done.json`|`ad66ac763d241ad606c6508966bcbed086e6b134a640e72f7d7f03ec355942fa`|
|`TC09_U/ULP/best.pth`|`5ad681626c2b7e0d36a35d4df8284b94f27505f554701ea03a50b86ccedf0cbe`|
|`TC09_U/M0/done.json`|`a29607a6a6e27171333aeae2e940fefcfe3d84661894305b9433d2a0e67855df`|
|`TC09_U/M0/best.pth`|`5964e7c4ed4828468f6140dd914834d42220226a7f7c661fdbca951017b3b159`|
|`TC09_U/M1/done.json`|`403df52b0df65c3aedd532d6129f44ae8934e4a3a87c6397f0cc9c212305ea88`|
|`TC09_U/M1/best.pth`|`76701deb271c11821644c93c40a4aa0a7e95f21a14fdd47f07530aa695b8e0cd`|
|`TC09_U/M2/done.json`|`e8fdc51c2ad478f9b859dac4c2f1a88ee44862bf60c50d16bc9343455c764f76`|
|`TC09_U/M2/best.pth`|`fbb1438ff5dab2f9d7bf787bb832c8949a9843111cc692c4f320073c11707a48`|
|`TC09_U/M3/done.json`|`43a8446f2134b825cd41622d3d29339fffcb529a437a35ee32070fa018811ab6`|
|`TC09_U/M3/best.pth`|`3725e3ac7a5e189bc2ba369e165300455ea9bbe5e713383a4ffbd20dc2a6503c`|
|`.ui05_weights/resnet18-f37072fd.pth`|`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`|
|`.ui05_weights/resnet34-b627a593.pth`|`b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f`|
|`.ui05_weights/resnet50-11ad3fa6.pth`|`11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`|
|`.ui05_weights/mobilenet_v2-7ebf99e0.pth`|`7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f`|
|`.ui05_weights/mobilenet_v3_small-047dcff4.pth`|`047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`|
|`.ui05_weights/shufflenetv2_x1-5666bf0f80.pth`|`5666bf0f80d1e7f8fb61f6a65742b9c27c37f3208c1f087cdcd7c1ec1aa8b848`|
|`.ui05_weights/efficientnet_b0_rwightman-7f5810bc.pth`|`7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`|
|`.ui05_weights/densenet121-a639ec97.pth`|`a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395`|
|`.ui05_weights/regnet_x_400mf-62229a5f.pth`|`62229a5ff3d944ad793b874a78d77a2b32fae1d392b4084b3449316e58fd3e5a`|
|`.ui05_weights/squeezenet1_1-b8a52dc0.pth`|`b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b`|
