# Ra khỏi phòng thí nghiệm: ảnh không có cây, lá đặt trên giấy, vườn chưa từng thấy

Ngày 27/12/2026. Câu hỏi: người dùng thật sẽ gửi cả những ảnh không giống bốn bộ ảnh đã học. Khi đó công cụ trả lời ra sao, và sửa được gì mà không phải huấn luyện lại?

**Tóm tắt**

- **Ảnh không có cây.** Bản 3 gọi tên một bệnh sầu riêng cho 51,4% ảnh đời thường (người, xe, đồ vật). Bản 3.1 còn 0,5%. Đổi lại, 3 trên 3.812 ảnh sầu riêng bị loại nhầm.
- **Lá đặt trên giấy.** Bản 3 chỉ trả kết quả cho 54,3% số ảnh kiểu này vì coi ảnh sáng là "quá chói". Bản 3.1 trả kết quả cho 92,3%, trong đó 97,0% đúng.
- **Vườn chưa từng thấy.** Phân biệt lá khỏe với lá bệnh đúng 99,3% và 96,7% ở hai bộ ảnh. Gọi đúng tên bệnh thì tùy bệnh: đốm rong 66,0% và 100%, cháy lá 52,0% và 29,5%.
- **Trọng số mô hình không đổi.** Phần mới là một tệp 5 KB, tính trên đặc trưng mô hình đã có sẵn nên thời gian xem một ảnh không tăng.

Mọi con số dưới đây nằm trong [`outside.json`](outside.json), do [`scripts/09_outside.py`](../scripts/09_outside.py) ghi ra.

## 1. Ảnh không có cây

### Vấn đề

Mô hình phải chọn một trong 16 lớp cho mọi ảnh, kể cả ảnh một ly cà phê (bọ trĩ, độ chắc 78,6%). Ngưỡng 0,76 không chặn được, vì mô hình chắc với ảnh lạ không kém với ảnh thật. Nâng ngưỡng cũng không phải cách sửa:

| Chỉ nâng ngưỡng | Ảnh đời thường bị gọi tên bệnh | Ảnh sầu riêng còn được trả kết quả |
| --- | ---: | ---: |
| 0,76 | 55,6% | 88,9% |
| 0,95 | 24,9% | 74,9% |
| 0,99 | 5,3% | 44,1% |

Bảng này chỉ xét xác suất, chưa tính bước kiểm tra ảnh mờ, tối, chói.

### Cách làm

- **Đặc trưng:** trung bình toàn ảnh của tầng 3 (384 số) và tầng 4 (768 số) trong chính mô hình ConvNeXt-Tiny đang dùng.
- **Đầu nhận ra:** một hồi quy logistic, 1.153 số, học để tách "có cây" khỏi "không có cây".
  - Không có cây: 931 ảnh, mỗi loại đồ vật hoặc con vật của ImageNet một ảnh. 69 lớp có cây, quả, nấm hoặc sâu bọ bị bỏ ra.
  - Có cây: 2.687 ảnh lá, trái, cành, vỏ cây và sâu hại từ sáu nguồn ở mục 5.
- **Ngưỡng:** −1 thay vì 0, vì loại nhầm ảnh sầu riêng của nhà vườn tệ hơn để lọt một ảnh lạ.
- **Ghép vào mô hình:** mảnh ONNX 5 KB (`models/durian_v3.scope.onnx`) được nối vào mô hình lúc ứng dụng mở. Tệp 56 MB giữ nguyên, và [kiểm thử](../tests/test_scope.py) xác nhận điểm của 16 lớp không đổi một bit nào.
- **Khi không nhận ra cây:** ứng dụng không gọi tên bệnh, không đưa phần trăm, chỉ cách chụp lại. Người trồng có thể bấm "Đúng là sầu riêng, vẫn xem". Kết quả khi đó ghi "Chỉ để tham khảo" và không bao giờ được tính là chắc.

### Kết quả

Tất cả ảnh trong hai bảng này không được dùng để học bước nhận ra cây.

| Ảnh không có cây: bị gọi tên một bệnh | Số ảnh | Bản 3 | Bản 3.1 |
| --- | ---: | ---: | ---: |
| Ảnh đời thường, COCO val2017 | 1.000 | 51,4% | **0,5%** |
| Loại đồ vật, con vật chưa học của ImageNet | 931 | 47,0% | **4,0%** |

Cả 5 ảnh COCO còn lọt đều có cây cỏ thật trong khung hình, như cú đậu trên cành cây hay ngựa vằn trên đồng cỏ. Với ImageNet, đầu nhận ra được học trên nửa số lớp rồi đo trên nửa kia, sau đó đổi vai.

| Ảnh sầu riêng: bị loại nhầm | Số ảnh | Nhầm |
| --- | ---: | ---: |
| Chợ Lách, Bến Tre (UIT) | 450 | 0 |
| Lá cầm trên tay, chụp bằng điện thoại | 1.000 | 2 |
| Tập thử Durian_Leaf_Disease | 190 | 0 |
| VNDurLeaf, lá hái đặt trên nền trơn | 2.134 | 1 |
| Lá, trái, cành, thân và rệp (Smart Chomka) | 38 | 0 |
| **Tổng** | **3.812** | **3** |

Hai ảnh điện thoại bị loại gồm một ảnh nhòe hẳn và một ảnh chụp mặt đất, không có lá.

![Điểm của ảnh đời thường và ảnh sầu riêng](figures/ngoai_phong_thi_nghiem.png)

### Điểm yếu: phải từng thấy bộ phận đó của cây

Khi giấu hẳn một loại ảnh lúc học rồi thử đúng loại đó, đầu nhận ra loại nhầm 1/17 ảnh mẫu của ứng dụng, 16/100 ảnh trái sầu riêng và 26/63 ảnh vỏ cây. Vì vậy ảnh trái và vỏ cây được giữ trong phần học. Bộ phận chưa có ảnh nào, như rễ hay hoa, vẫn có thể bị loại nhầm. Nút "vẫn xem" để dành cho trường hợp này.

### Đã thử và bỏ

- **Dùng điểm có sẵn của mô hình.** AUROC khi tách ảnh đời thường khỏi ảnh sầu riêng: xác suất cao nhất 0,82, logit cao nhất 0,80, năng lượng 0,79. Đầu nhận ra đạt 0,9996.
- **Thêm một đầu tách "lá sầu riêng" khỏi "lá cây khác".** Khi thử lần lượt trên từng vườn chưa thấy, đầu này loại nhầm 5–87% ảnh sầu riêng ở ngưỡng 0 và 1–35% ở ngưỡng −2. Mỗi vườn một kiểu chụp, nên nó học kiểu chụp thay vì học lá. Vì vậy lá của cây khác vẫn đi qua: 55,5% trong 236 ảnh PlantDoc bị gọi tên một bệnh sầu riêng. Bản 3 là 46,6%; tỉ lệ tăng vì giới hạn độ sáng ở mục 2 nhận thêm ảnh nền trắng.

## 2. Lá đặt trên giấy

Trước khi xem bệnh, ứng dụng chặn ảnh quá nhỏ, mờ, tối hoặc chói. Bản 3 dùng lại giới hạn của bản 2, tính từ hai bộ ảnh đầu tiên, khi chưa có ảnh nào chụp lá trên giấy. Bản 3 đã học thêm kiểu ảnh này và gọi đúng, nhưng giới hạn cũ vẫn bắt chụp lại.

Giới hạn mới nới ra cho vừa phần ảnh VNDurLeaf dùng để học: độ sáng trung bình tối đa từ 170,9 lên 213,8 trên thang 255. Các giới hạn khác giữ nguyên.

| 326 ảnh kiểm thử VNDurLeaf | Bản 3 | Bản 3.1 |
| --- | ---: | ---: |
| Được trả kết quả | 54,3% | **92,3%** |
| Đúng trong số được trả kết quả | 95,5% | **97,0%** |

Để chắc rằng ảnh chói thật không bị cho qua bừa, 40 ảnh lá khỏe và đốm rong của Durian Diseases được tăng sáng dần. Gấp 2,6 lần, mô hình vẫn gọi đúng cả 40 ảnh, trong khi giới hạn cũ sẽ bắt chụp lại 60%. Gấp 4,5 lần, mô hình còn đúng 93%.

## 3. Hai vườn chưa từng thấy

Hai bộ ảnh có nhãn, không nằm trong bốn nguồn đã học. Để chắc rằng đây không phải ảnh đăng lại, đặc trưng của chúng được so với DurianLDD và VNDurLeaf. Độ giống lớn nhất là 0,95 và 0,91, trong khi hai bản chép của cùng một ảnh đạt từ 0,99.

| | Chợ Lách, Bến Tre (UIT) | Durian Diseases (Roboflow) |
| --- | ---: | ---: |
| Số ảnh | 450 | 420 |
| Phân biệt khỏe với bệnh | **99,3%** | **96,7%** |
| Lá khỏe gọi đúng là khỏe | 98,7% | 97,1% |
| Đốm rong gọi đúng tên | 66,0% | 100% |
| Cháy lá gọi đúng tên | 52,0% | 29,5% |

- **Cháy lá** hay bị gọi là thán thư: 40/150 ảnh ở Chợ Lách và 72/105 ảnh ở bộ kia. Hai bệnh đều tạo mảng khô nâu, và nhãn của hai bộ này không tách thán thư thành lớp riêng.
- **Đốm rong** ở Chợ Lách bị gọi là nấm hồng ở 33/150 ảnh.
- Bộ Durian Diseases còn 105 ảnh ghi chung là "Leaf Spot", không ứng với một lớp nào của dự án. Mô hình gọi 11 ảnh trong số đó là lá khỏe.

**Kết luận:** ở vườn mới, câu "lá này có bệnh hay không" đáng tin hơn hẳn câu "bệnh gì". Tên bệnh cần đối chiếu với dấu hiệu trên cây.

## 4. Chưa làm được

- **Chưa chạy lại tập kiểm thử của Mendeley và Vĩnh Long với bước mới.** Phép thử này chạy trên máy của GitHub, và Mendeley từ chối cho máy đó tải ảnh (mã 403). Độ đúng 2.569/2.637 vẫn giữ nguyên vì trọng số không đổi. Số ảnh được trả kết quả (2.585) có thể lệch đi một ít.
- **Ít ảnh trái, cành, thân để đo.** Trong 3.812 ảnh sầu riêng ở mục 1, chỉ bộ Smart Chomka có các bộ phận này.
- **Lá cây khác.** Xem mục 1, phần đã thử và bỏ.

## 5. Nguồn ảnh

Ảnh không nằm trong kho mã. Mỗi kho GitHub được ghim đúng một phiên bản trong `SOURCES`.

| Dùng để | Nguồn | Số ảnh | Giấy phép tác giả ghi |
| --- | --- | ---: | --- |
| Học, không có cây; đo chéo | [ImageNet, mỗi lớp một ảnh](https://github.com/EliSchwartz/imagenet-sample-images) | 931 | nghiên cứu |
| Học, có cây | [DurianLDD, bản chép trên GitHub](https://github.com/Ahmadaduwa/durianLeafDisease) | 1.000 | CC BY 4.0 |
| Học, có cây | [Durian Diseases của Roboflow](https://github.com/wenjuanLiu518/Durian_Leaf_Disease) | 420 | CC BY 4.0 |
| Học, có cây | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 236 | CC BY 4.0 |
| Học, có cây | [Ảnh minh họa các bộ dữ liệu trên trang AgML](https://github.com/Project-AgML/project-agml.github.io) | 914 | theo từng bộ |
| Học, có cây | [Trái sầu riêng](https://github.com/faizrahmadani/model-cnn-gambar-durian) | 100 | không ghi |
| Học, có cây | [Ảnh mẫu của ứng dụng](../web/samples) | 17 | CC BY 4.0 |
| Chỉ đo | [COCO val2017](https://cocodataset.org/) | 1.000 | ảnh Flickr |
| Chỉ đo | [Sầu riêng Chợ Lách, UIT](https://github.com/ptatien0307/detect_disease_on_durian_leaf) | 450 | không ghi |
| Chỉ đo | [Lá sầu riêng chụp bằng điện thoại](https://github.com/vietquang200456-art/Data_Durian_leaf) | 1.000 | không ghi |
| Chỉ đo | [Tập thử Durian_Leaf_Disease](https://github.com/wenjuanLiu518/Durian_Leaf_Disease) | 190 | không ghi |
| Chỉ đo | [VNDurLeaf](https://www.kaggle.com/datasets/nguynphancminh/durianleafsubset2) | 2.134 | Apache 2.0 |
| Chỉ đo | [Ảnh trong ứng dụng Smart Chomka](https://github.com/yeabkhemra/smart-chomka) | 38 | chủ ảnh giữ quyền |

## 6. Chạy lại

Không cần GPU. Lệnh `features` chạy mô hình trên từng ảnh nên lâu nhất; các lệnh sau xong trong vài giây.

```bash
python -m pip install -r requirements.txt pandas==2.2.2 scikit-learn==1.5.0 onnx==1.18.0 matplotlib==3.9.0
python scripts/09_outside.py fetch
python scripts/09_outside.py features
python scripts/09_outside.py quality
python scripts/09_outside.py scope
python scripts/09_outside.py orchards
python scripts/09_outside.py figure
```

Kết quả đã được tính lại trên một máy khác từ cùng bộ đặc trưng và trùng khớp.
