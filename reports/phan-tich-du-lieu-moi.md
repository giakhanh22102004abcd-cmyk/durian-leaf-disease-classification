# Thêm dữ liệu mới: mười một lần học, học được gì, sai ở đâu, vì sao

Ngày 09/12/2026. Câu hỏi: tìm bộ ảnh mới nhất, huấn luyện lại, xem có tốt hơn không, để công cụ dùng được ở bất kỳ vườn nào.

**Tóm tắt.** Mô hình bản 2 đúng 98,0% trên ảnh cùng kiểu với lúc học. Đem chấm trên ảnh vườn khác thì chỉ còn 39,9%, mà vẫn tỏ ra chắc chắn. Trên lá hái đặt trên nền trơn thì còn 32,7%. Tăng cường ảnh (nén, nhiễu, mờ, lệch màu) không sửa được chuyện này. Thêm một kiểu ảnh khác cũng chỉ nhích kiểu ảnh chưa thấy lên 2 đến 4 điểm. Cách duy nhất thấy hiệu quả là có ảnh của chính kiểu chụp đó trong lúc học. Bản 3 học cả bốn bộ ảnh: đúng 98,5% ở vườn DurianLDD (bản 2: 42,5%) và 94,9% ở lá hái trên nền trơn (bản 2: 37,4%). Trên ảnh cũ bản 3 đúng 97,2%, chênh với bản 2 không có ý nghĩa thống kê (p = 0,12). Bản 3 biết thêm lớp thứ 16 là rầy nhảy, đúng 98,9%.

## 1. Bốn bộ ảnh

| Bộ | Kiểu chụp | Ảnh dùng được | Lớp | Giấy phép |
| --- | --- | --- | --- | --- |
| Mendeley bản 5 (Bình Phước, Tiền Giang) | chụp cận một lá trên cây, 400 px | 2.595 | 6 lớp lá | CC BY 4.0 |
| Vĩnh Long | ngoài vườn: lá, trái, cành, thân | 4.749 | 10 lớp | CC BY 4.0 |
| DurianLDD (Nguyen-Tat & Nong, *Displays* 2026) | lá trên cây chụp xa, nhiều lá một khung, 224 px, vườn Đông Nam Bộ | 4.314 | 4 lớp lá chung + **rầy nhảy** | CC BY 4.0 |
| VNDurLeaf (Kaggle nguynphancminh) | lá hái rời đặt trên giấy, nền xanh, gạch đỏ | 1.475 | 6 lớp như Mendeley | Apache 2.0 |

Soát trùng trước khi dùng:

- **DurianLDD:** 122 ảnh trùng với ảnh Mendeley, trong đó 23 ảnh là bản của ảnh nằm trong tập kiểm thử bản 2. Cả 122 ảnh bị loại. Ngoài ra 1 ảnh trùng hẳn và 3 cặp gần trùng nằm hai bên phép chia của tác giả, nên cả nhóm được dồn về tập test.
- **VNDurLeaf:**
  - Nhiều ảnh là bản xoay hoặc lật của cùng một ảnh. Chúng được gom bằng độ giống DINOv2 từ 0,975 trở lên. Ngưỡng này lấy từ 122 cặp trùng thật DurianLDD–Mendeley: 5% thấp nhất ở 0,975, trung vị 0,984.
  - Không ảnh nào trùng dữ liệu cũ: độ giống lớn nhất dưới 0,90.
  - Với lá nằm giữa nền trơn, mã băm dHash báo trùng nhầm: những cặp "trùng" theo dHash có độ giống trung vị chỉ 0,06.
- **Các bộ khác trên Kaggle:** đa số là bản đăng lại của Mendeley, Vĩnh Long hoặc DurianLDD, hoặc ảnh để nhận giống cây, hoặc hackathon không ghi tên lớp. Không bộ nào dùng được.

## 2. Mười một lần học, từng lần một

Cột "Ảnh cũ" là tập test của bản 2 (1.472 ảnh). DurianLDD và VNDurLeaf là độ đúng trên 4 hoặc 6 lớp chung. Chữ đậm là kiểu ảnh mà lần đó **không được học**, tức "vườn lạ".

| # | Lần học | Học những bộ nào | Ảnh cũ | DurianLDD | VNDurLeaf | Mendeley khi bị giấu |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Bản 2 (mốc) | Mendeley, Vĩnh Long | 98,0% | **39,9%** | **32,7%** | - |
| 2 | Đặc trưng đóng băng + hồi quy logistic (ConvNeXt / DINOv2) | Mendeley, Vĩnh Long | 94,4 / 93,5% | **32,0 / 46,0%** | - | - |
| 3 | Như lần 2, thêm DurianLDD | thêm DurianLDD | 91,7 / 92,3% | 86,6 / 84,8% | - | - |
| 4 | Như lần 2, bỏ Mendeley | Vĩnh Long, DurianLDD | - | 86,7 / 84,8% | - | **26,4 / 26,4%** |
| 5 | Tăng cường mới, dữ liệu cũ (e1) | Mendeley, Vĩnh Long | 97,7% | **40,6%** | **29,6%** | - |
| 6 | Bỏ Mendeley, cách cũ (e2 base) | Vĩnh Long, DurianLDD | - | 98,7% | **14,6%** | **17,0%** |
| 7 | Bỏ Mendeley, cách mới (e2 field) | Vĩnh Long, DurianLDD | - | 98,4% | **25,8%** | **26,6%** |
| 8 | Giấu DurianLDD (L1) | Mendeley, Vĩnh Long, VNDurLeaf | 97,4% | **44,9%** | 94,5% | - |
| 9 | Giấu VNDurLeaf (L2) | Mendeley, Vĩnh Long, DurianLDD | 97,2% | 98,9% | **31,5%** | - |
| 10 | Giấu Mendeley (L3) | Vĩnh Long, DurianLDD, VNDurLeaf | - | 99,0% | 94,1% | **30,2%** |
| 11 | **Bản 3** (F), cùng một lần giữ lại phần ảnh để chỉnh độ tin | cả bốn bộ | 97,2% | 98,5% | 94,9% | - |

### Lần 1. Bản 2 chấm trên vườn lạ

- **Học được:** đúng 98,0% trên ảnh cùng kiểu với lúc học. Bản chạy trên web (ONNX, CPU) khớp với lúc chấm trên GPU ở 99,95% số ảnh, nên con số vườn lạ dưới đây chính là thứ người dùng gặp.
- **Không làm được:** ở vườn DurianLDD chỉ đúng 39,9%. Đốm Phomopsis đúng 2,5%, đốm rong 10,6%, lá khỏe 50,6%. Tệ hơn, nó vẫn "chắc chắn" với 86% số ảnh, mà trong số đó chỉ 41% đúng. 804/912 ảnh rầy nhảy, một lớp nó chưa biết, bị gọi là cháy lá với độ chắc cao.
- **Vì sao:**
  1. 2.655/4.314 ảnh bị dồn về "cháy lá". Vùng chú ý trải khắp khung hình, không bám vào vết bệnh nào. Trong ảnh cũ, "cháy lá" là lớp tản rộng thứ hai (độ tản 0,192), trong khi "lá khỏe" hẹp nhất (0,096). Vì thế ảnh nào lạ mắt cũng rơi vào cháy lá. Kiểu sai này đã gặp ở phép thử chéo nguồn của bản 2: 253 và 271 ảnh thán thư bị gọi là cháy lá.
  2. Phomopsis bị gọi là "loét lá" (244 ảnh). Vùng chú ý nằm đúng trên đốm, chỉ gọi sai tên, vì hai bệnh trông rất giống nhau.
  3. Không phải do ảnh nhỏ: ảnh cũ thu về 160 px vẫn đúng 97%. Không phải do nền đất đỏ: tỉ lệ đất trong khung không khớp với kiểu sai. Ảnh DurianLDD chụp xa, nhiều lá, tối và mờ hơn: năng lượng chi tiết nhỏ 8,5–9%, so với 13–20% ở ảnh Mendeley.

### Lần 2–4. Không huấn luyện lại mạng (đặc trưng đóng băng)

- **Học được:** đây là cách rẻ nhất, vài phút là xong. Học thêm DurianLDD thì vườn đó lên 85–87%.
- **Không làm được:**
  - Học một vườn, chấm vườn kia: hỏng theo **cả hai chiều** (32–46% và 26%).
  - Đem cả hai vườn vào học thì ảnh cũ tụt xuống 92%.
- **Vì sao:** mạng đóng băng chưa từng được dạy nhìn vết bệnh sầu riêng. Nó phân biệt bằng những nét chung của cả khung ảnh, nên "kiểu chụp" chiếm phần lớn.

### Lần 5. Tăng cường ảnh mạnh hơn

Thêm vào lúc học: ảnh nén như gửi qua Zalo, ảnh nhỏ, nhiễu hạt, lệch cân bằng trắng, sai phơi sáng.

- **Học được:** bền hơn hẳn với ảnh xấu. Ở mức nặng, so với bản 2:

  | Ảnh xấu | Lần 5 | Bản 2 |
  | --- | --- | --- |
  | Nhiễu hạt | 96,9% | 38,4% |
  | Nén JPEG | 95,8% | 82,2% |
  | Nhòe | 94,3% | 77,2% |
  | Cháy sáng | 93,1% | 89,0% |
  | Ám màu | 95,4% | 91,6% |

  Trên ảnh sạch chỉ kém 0,3 điểm.
- **Không làm được:** vườn lạ không khá lên: 40,6%, so với 39,9% của bản 2.
- **Vì sao:** vườn lạ khác ở cảnh chụp (xa hay gần, một hay nhiều lá, trên cây hay đặt trên giấy), không khác ở chất lượng ảnh. **Kết luận:** giữ cách tăng cường này vì nó làm mô hình bền với ảnh xấu, nhưng không trông vào nó để sửa lỗi vườn lạ.

### Lần 6–7. Học DurianLDD, bỏ Mendeley (đo chiều ngược)

- **Học được:**
  - DurianLDD 98,4–98,7%, Vĩnh Long 98,4%.
  - Thán thư của Mendeley vẫn đúng 100%, dù chỉ học thán thư của Vĩnh Long.
- **Không làm được:** ảnh Mendeley chưa học (4 lớp chung) chỉ đúng 17,0% với cách tăng cường cũ, 26,6% với cách mới. VNDurLeaf 14,6% và 25,8%.
- **Vì sao:** giống lần 1, theo chiều ngược lại. Theo chiều này, cách tăng cường mới giúp được khoảng 10 điểm, vì ảnh học (DurianLDD) mờ hơn ảnh chấm.

### Lần 8–10. Giấu một kiểu ảnh, học ba bộ còn lại

- **Học được:** kiểu ảnh nào có trong lúc học thì đúng 94–99%.
- **Không làm được:** kiểu ảnh bị giấu chỉ đúng 30–45%. Thêm một kiểu ảnh khác chỉ nhích kiểu chưa thấy +2 đến +4 điểm:
  - DurianLDD: 40,6% → 44,9%
  - VNDurLeaf: 29,6% → 31,5%
  - Mendeley: 26,6% → 30,2%
- **Vì sao:** ba kiểu chụp quá khác nhau, và mỗi kiểu một nhóm người chụp. Ba kiểu ảnh chưa đủ để mô hình rút ra "vết bệnh trông thế nào" mà bỏ qua cảnh chụp.

### Lần 11. Bản 3: học cả bốn bộ, 16 lớp

- **Kết quả trên tập test của cả bốn nguồn** (2.637 ảnh chưa học):

  | Nguồn | Đúng |
  | --- | --- |
  | Chung bốn nguồn | **97,4%** (khoảng tin cậy 96,8–98,0) |
  | Mendeley | 96,2% |
  | Vĩnh Long | 97,8% |
  | DurianLDD | 98,5% |
  | VNDurLeaf | 94,9% |
  | Rầy nhảy | 98,9% |

- **Nhiệt độ và ngưỡng** chọn trên phần ảnh giữ lại, không đụng tới tập test: 0,624 và 76%. Mô hình đủ chắc với 98,0% số ảnh, và trong nhóm đó đúng 98,4%.
- **So với bản 2 trên ảnh cũ:** 97,2% so với 98,0%. Có 26 ảnh chỉ bản 2 đúng và 15 ảnh chỉ bản 3 đúng; phép kiểm McNemar cho p = 0,12, không có ý nghĩa thống kê. Chỗ kém rõ nhất là cháy lá Mendeley (90,7%): 6 ảnh bị gọi là thán thư, vì hai bệnh đều có mảng nâu và VNDurLeaf có nhiều lá thán thư kiểu đó.
- **Độ bền với ảnh xấu** (mức nặng, trên test bản 2):

  | Ảnh xấu | Bản 3 | Bản 2 |
  | --- | --- | --- |
  | Nhiễu hạt | 97,3% | 38,4% |
  | Nén JPEG | 95,2% | 82,2% |
  | Nhòe | 94,2% | 77,2% |
  | Cháy sáng | 92,2% | 89,0% |
  | Ám màu | 96,1% | 91,6% |
  | Thiếu sáng | 97,1% | 95,8% |
  | Ảnh nhỏ | 96,9% | 95,5% |

- **16 ảnh mẫu trên web:** bản 3 đúng và chắc 14 ảnh, sai mà vẫn chắc 2 ảnh (nấm hồng thành đốm rong, bồ hóng thành bọ trĩ). Bản 2: 14 đúng, 1 chưa chắc, 1 sai.
- **Bản chạy trên web:** khớp với lúc chấm trên GPU ở 400/400 ảnh.

## 3. Tổng hợp: những gì đã chứng minh, không cần thử lại

1. **Muốn dùng được ở một kiểu chụp thì kiểu đó phải có trong lúc học.** Kiểu đã học: 94–99%. Kiểu chưa học: 26–46%, dù mạng đóng băng hay tinh chỉnh, dù tăng cường cách cũ hay cách mới.
2. **Tăng cường ảnh mạnh: giữ.** Nó làm mô hình bền với ảnh nén, nhiễu, mờ, nhưng không sửa được lỗi vườn lạ.
3. **Đặc trưng đóng băng kém tinh chỉnh** 4–6 điểm trên ảnh cũ và không khá hơn ở vườn lạ. Không cần thử lại.
4. **Ngưỡng tin cậy không cứu được vườn lạ.** Vẫn giữ 95% ảnh quen thì chỉ chặn được 41% ảnh vườn lạ (tốt nhất là năng lượng hoặc logit, AUROC 0,83). Đo độ giống với ảnh đã học (DINOv2) chặn được 0,7%. Mô hình sai ở vườn lạ mà vẫn tỏ ra chắc.
5. **Thêm một kiểu ảnh chỉ giúp kiểu chưa thấy +2 đến +4 điểm.** Đừng chờ mô hình tự "hiểu" vườn mới. Phải có ảnh của vườn đó.
6. **Mọi số liệu ở trên đều xem lại được mà không phải huấn luyện lại.** Kết quả của từng lần được lưu trong `data/processed/deep/more_data/<tên>.npz` (cùng `.json` và `.pt`). `python -X utf8 scripts/08_more_data.py report` dựng lại toàn bộ bảng trong vài giây, ghi vào `reports/more_data.json`.

## 4. Muốn tốt hơn nữa thì làm gì

1. **Ảnh thật từ vườn của người dùng.** Đây là cách có tác dụng nhất. Thêm nút "kết quả này đúng hay sai", giữ lại ảnh bị báo sai, gán nhãn với cán bộ kỹ thuật, rồi học lại. Mỗi vườn hay mỗi kiểu chụp mới chỉ cần vài trăm ảnh là lên mức 94–99% như ở lần 8–11.
2. **Hướng dẫn chụp trên web.** Dặn chụp cận một lá, lá chiếm gần hết khung hình. Đó là kiểu ảnh mô hình đã học nhiều nhất. Dòng giới hạn mới trên web đã nói điều này.
3. **Thêm bộ ảnh từ nước khác.** Bộ ảnh của Thái Lan trên Roboflow (Kasetsart, Burapha) cần tài khoản Roboflow mới tải được.
4. **Ảnh chụp cả cây hoặc từ máy bay không người lái** là kiểu hoàn toàn khác. Bản 3 chưa học kiểu này, và theo mục 3 thì nhiều khả năng nó sẽ sai.

Phép thử sau bản 3, với ảnh không có cây, lá đặt trên giấy và hai vườn chưa từng thấy, nằm ở [báo cáo ngoài phòng thí nghiệm](ngoai-phong-thi-nghiem.md).

## 5. Tệp và lệnh

- Mã:
  - `src/durian_leaf/deep/external.py`: bộ ảnh thêm, soát trùng, chia tập, bộ đệm ghép.
  - `src/durian_leaf/deep/finetune.py`: hàm `field_augment`.
  - `scripts/08_more_data.py`: các lệnh `prepare`, `eval`, `train`, `robust`, `card`, `report`.
- Mô hình: `models/durian_v3.onnx` và `models/durian_v3.json`. Web dùng bản 3 qua `src/durian_leaf/serve/api.py`.
- Lệnh tạo lại bản 3:
  ```
  python -X utf8 scripts/08_more_data.py prepare
  python -X utf8 scripts/08_more_data.py train --name F_all_field_holdout --sources mendeley_v5,vinhlong,durianldd,vndurleaf --recipe field --classes 16 --holdout
  python -X utf8 scripts/08_more_data.py train --name F_all_field --sources mendeley_v5,vinhlong,durianldd,vndurleaf --recipe field --classes 16 --export durian_v3
  python -X utf8 scripts/08_more_data.py card --final F_all_field --holdout F_all_field_holdout --out durian_v3
  ```
  Mỗi lần huấn luyện mất khoảng 25–30 phút trên GPU 4 GB.
