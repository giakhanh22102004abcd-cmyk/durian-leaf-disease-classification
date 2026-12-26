[![Phân loại bệnh trên cây sầu riêng · Đặng Gia Khánh](docs/images/portfolio-cover.jpg)](https://giakhanh22102004abcd-cmyk.github.io/#du-an-leaf)

# Phân loại bệnh trên cây sầu riêng

[Portfolio](https://giakhanh22102004abcd-cmyk.github.io/) · [Dự án trên website](https://giakhanh22102004abcd-cmyk.github.io/#du-an-leaf) · [Nhật ký dự án](https://app.notion.com/p/Ph-n-lo-i-b-nh-l-s-u-ri-ng-1a99a2d450698315b3a981f905a10451) · [CV PDF](https://giakhanh22102004abcd-cmyk.github.io/assets/Dang-Gia-Khanh-CV.pdf)

**Cây nào trong vườn cần kiểm tra trước?** Người trồng gửi ảnh lá, trái, cành hoặc thân. Ứng dụng gợi ý tình trạng gần nhất, đánh dấu vùng ảnh ảnh hưởng đến dự đoán và đề nghị chụp lại khi điểm tin cậy thấp. Ảnh không có cây thì ứng dụng nói rõ và không gọi tên bệnh. Với nhiều ảnh, người trồng có thể xem theo nhóm tình trạng.

**Đặng Gia Khánh** · Trưởng nhóm · Đồ án AIL303m, Đại học FPT Đà Nẵng · Phiên bản 3.1

[![Kiểm thử tự động](https://github.com/giakhanh22102004abcd-cmyk/durian-leaf-disease-classification/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/giakhanh22102004abcd-cmyk/durian-leaf-disease-classification/actions/workflows/ci.yml)

## Chạy thử trên CPU

Kho đã có mô hình ONNX bản 3 và ảnh mẫu. Từ thư mục gốc, dùng môi trường ảo Python 3.12 đã kích hoạt và chạy hai lệnh sau.

```bash
python -m pip install -r requirements.txt
python -m uvicorn durian_leaf.serve.api:app --app-dir src --host 127.0.0.1 --port 8532
```

Mở [ứng dụng](http://127.0.0.1:8532/) và thử [ảnh lá mẫu](web/samples/anthracnose.jpg). Để thử trực tiếp API, mở [tài liệu tương tác](http://127.0.0.1:8532/api/docs), chọn `POST /api/diagnose` rồi gửi ảnh vào trường `file`. Bỏ trống vùng trồng để chạy mà không gọi dịch vụ thời tiết.

<details>
<summary>Kiểm tra mô hình thật qua API và chạy bộ kiểm thử</summary>

```bash
python -m pip install -r requirements-test.txt
python -m pytest tests/test_onnx_api.py
python -m pytest
```

[Ca kiểm thử ONNX](tests/test_onnx_api.py) nạp trọng số trong kho, kiểm tra 16 lớp, ngưỡng 0,76 và kết quả thán thư trên ảnh mẫu kèm ảnh vùng chú ý. Đây là phép kiểm tra tích hợp cho một ảnh. Độ chính xác trên tập kiểm thử được báo cáo riêng bên dưới.

[Ca kiểm thử giao diện](tests/test_page.py) mở trang thật trên Chrome ở 12 cỡ màn hình. Để chạy ca này, cài thêm `python -m pip install playwright`. Máy không có Chrome thì ca này tự bỏ qua.

</details>

## Kết quả và phạm vi

Mô hình ConvNeXt-Tiny phân loại đúng **2.569/2.637 ảnh kiểm thử (97,4%)** thuộc 16 lớp. Macro-F1 đạt **0,977**. Bốn nguồn đóng góp 13.133 ảnh sau khi làm sạch. Mỗi nguồn đều có ảnh trong tập huấn luyện và tập kiểm thử.

| Nguồn ảnh | Đúng / tổng | Độ chính xác |
| --- | ---: | ---: |
| Mendeley v5 | 503 / 523 | 96,2% |
| Vĩnh Long | 928 / 949 | 97,8% |
| DurianLDD | 879 / 892 | 98,5% |
| VNDurLeaf | 259 / 273 | 94,9% |
| **Cả bốn bộ** | **2.569 / 2.637** | **97,4%** |

Mendeley v5 gồm ảnh cận một lá trên cây. Ảnh Vĩnh Long bao gồm cả trái, cành và thân tại vườn. DurianLDD có nhiều lá trong một khung, còn VNDurLeaf ghi lại lá đã hái trên nền trơn.

Điểm tổng hợp phản ánh bốn nguồn đã biết. Phần dưới đo riêng những ảnh không giống ảnh đã học.

## Khi ảnh không giống ảnh đã học

Người dùng thật còn gửi ảnh chụp nhầm, lá đặt trên giấy và lá ở vườn khác. Bản 3.1 đo cả ba trường hợp và sửa hai trường hợp đầu. Trọng số mô hình giữ nguyên.

| Phép thử | Bản 3 | Bản 3.1 |
| --- | ---: | ---: |
| 1.000 ảnh đời thường bị gọi tên một bệnh sầu riêng | 51,4% | **0,5%** |
| 326 ảnh lá hái đặt trên nền trơn được trả kết quả | 54,3% | **92,3%** |

![Ứng dụng trả lời "Không nhận ra cây trong ảnh" khi nhận ảnh một ly cà phê](assets/screenshots/khong-nhan-ra-cay.png)

- **Ảnh không có cây.** Mô hình luôn phải chọn một trong 16 lớp, nên ly cà phê trong hình trên từng bị gọi là bọ trĩ với độ chắc 78,6%. Bản 3.1 thêm một bước nhỏ để nhận ra ảnh không có cây, học trên đặc trưng sẵn có của mô hình. Bước này loại nhầm **3 trên 3.812** ảnh sầu riêng không dùng để học nó. Nếu bị loại nhầm, người trồng bấm “Đúng là sầu riêng, vẫn xem”.
- **Lá đặt trên giấy.** Bản 3 coi ảnh sáng là “quá chói” và bắt chụp lại, dù mô hình gọi đúng. Bản 3.1 nới giới hạn độ sáng theo chính bộ ảnh này. Trong số ảnh được trả kết quả, 97,0% đúng.
- **Vườn chưa từng thấy.** Trên 450 ảnh ở Chợ Lách, Bến Tre và 420 ảnh Durian Diseases, mô hình phân biệt lá khỏe với lá bệnh đúng **99,3%** và **96,7%**. Gọi đúng tên bệnh thì khó hơn: lá cháy chỉ đúng tên ở 52,0% và 29,5% số ảnh, phần còn lại chủ yếu bị gọi là thán thư.

[Cách đo, nguồn ảnh và những cách đã thử rồi bỏ](reports/ngoai-phong-thi-nghiem.md)

## Cách kiểm chứng

[Huấn luyện ConvNeXt-Tiny](scripts/08_more_data.py#L96-L132) · [Nhận ra ảnh không có cây](src/durian_leaf/deep/scope.py) · [API nhận ảnh](src/durian_leaf/serve/api.py#L111) · [Cấu hình và kết quả](models/durian_v3.json)

<details>
<summary>Kiểm tra số ảnh đúng trước và sau khi áp dụng ngưỡng 0,76 bằng Python</summary>

Chạy đoạn sau từ thư mục gốc với Python 3. Đoạn mã tính lại số lượng từ tỉ lệ đã lưu, không cần tải ảnh hay trọng số.

```python
import json
from pathlib import Path

m = json.loads(Path("models/durian_v3.json").read_text(encoding="utf-8"))["headline"]
sources = m["by_source"].values()
total = sum(s["n"] for s in sources)
correct = sum(round(s["accuracy"] * s["n"]) for s in sources)
accepted = round(total * m["coverage"])
accepted_correct = round(accepted * m["selective_accuracy"])
print(correct, total, accepted_correct, accepted, total - accepted)
```

Trên toàn bộ tập kiểm thử, mô hình phân loại đúng **2.569/2.637** ảnh. Khi áp dụng ngưỡng, ứng dụng trả kết quả cho **2.585** ảnh, trong đó **2.544** ảnh đúng và **41** ảnh sai. Ứng dụng yêu cầu chụp lại **52** ảnh còn lại. Vì vậy, độ chính xác 98,4% chỉ áp dụng cho nhóm được trả kết quả.

</details>

1. Đọc mục `headline` trong [thông số bản 3](models/durian_v3.json). Cộng số ảnh đúng của bốn nguồn rồi chia cho tổng số ảnh để kiểm tra độ chính xác chung.
2. Mở [kết quả từng thí nghiệm](reports/more_data.json). So sánh cùng khóa `ldd_test_shared` hoặc `v2_test` giữa `v2` và `F_all_field` để giữ nguyên mẫu và tập nhãn khi so sánh.
3. Xem [quy trình làm sạch dữ liệu và 11 lượt huấn luyện](reports/phan-tich-du-lieu-moi.md). Mục 5 ghi lệnh chuẩn bị dữ liệu, hiệu chỉnh, huấn luyện và xuất mô hình ONNX.

![Giao diện kết quả, tình trạng gợi ý và việc cần kiểm tra](assets/screenshots/ket-qua.png)

## Vì sao bổ sung ảnh từ hai nguồn mới?

Bản 2 đạt 98,0% trên tập kiểm thử ban đầu. Khi đưa mô hình sang bộ ảnh có nhiều lá trong một khung, kết quả giảm mạnh. Nhóm bổ sung ảnh huấn luyện từ DurianLDD và VNDurLeaf rồi đo lại trên **cùng những ảnh kiểm thử**.

| Tập kiểm thử | Bản 2 | Bản 3 |
| --- | ---: | ---: |
| DurianLDD · 709 ảnh | 42,5% | **98,4%** |
| Tập cũ · 1.472 ảnh | **98,0%** | 97,2% |

Trên 709 ảnh DurianLDD có nhãn chung, số ảnh đúng tăng từ **301 lên 698**. Trên tập cũ, số ảnh đúng giảm từ 1.442 xuống 1.431, tức sai thêm 11 ảnh.

Con số **98,5%** ở bảng đầu tính trên cả 892 ảnh DurianLDD, bao gồm lớp rầy nhảy được bổ sung trong bản 3.

Trước khi huấn luyện, nhóm loại 122 ảnh DurianLDD trùng với Mendeley. Với VNDurLeaf, nhóm dùng đặc trưng DINOv2 để gom các bản xoay hoặc lật của cùng một ảnh vào cùng phần dữ liệu.

## Khi nào ứng dụng đề nghị chụp lại?

Mô hình nhận ảnh 320 × 320 px. Sau bước hiệu chỉnh, ứng dụng chỉ tự động đưa ra tên tình trạng khi điểm cao nhất đạt ít nhất 0,76. Trong tập kiểm thử, **2.585 ảnh** vượt ngưỡng, gồm **2.544 ảnh đúng (98,4%)**. Có 52 ảnh dưới ngưỡng. Một ảnh vượt ngưỡng vẫn có thể bị phân loại sai. Các số này tính cho riêng mô hình; trước đó ứng dụng còn xem ảnh có cây, đủ lớn, đủ nét và đủ sáng hay không.

![Vùng ảnh mô hình dựa vào](reports/figures/vung_chu_y.png)

Vùng sáng cho biết chi tiết nào ảnh hưởng đến dự đoán. Người trồng có thể đối chiếu vùng này với triệu chứng quan sát được. Câu hỏi về canh tác và thời tiết đi vào một bộ quy tắc riêng để sắp xếp việc cần kiểm tra.

<details>
<summary>So sánh mô hình, hiệu chỉnh và kiểm thử độ bền ở bản 2</summary>

Nhóm báo cáo macro-F1 trung bình ± độ lệch chuẩn qua năm phần kiểm định chéo ở **bản 2**. Cột 6 lớp chỉ xét lá. Cột 15 lớp xét các tình trạng trên toàn cây. Dấu “—” chỉ phép thử chưa có số liệu.

| Phương pháp | 6 lớp | 15 lớp |
| --- | ---: | ---: |
| Hồi quy logistic | 0,817 ± 0,018 | — |
| SVM | 0,829 ± 0,023 | — |
| Gradient Boosting | 0,848 ± 0,017 | — |
| DINOv2 | 0,928 ± 0,010 | 0,928 ± 0,007 |
| ConvNeXt-Tiny | 0,934 ± 0,010 | 0,940 ± 0,009 |
| **Tinh chỉnh toàn mạng** | **0,964 ± 0,007** | **0,971 ± 0,004** |

Ba dòng đầu dùng đặc trưng thủ công. Với DINOv2 và ConvNeXt-Tiny, nhóm giữ nguyên bộ trích đặc trưng và chỉ huấn luyện lớp cuối. Dòng cuối cho thấy kết quả khi tinh chỉnh toàn bộ ConvNeXt-Tiny.

![Ma trận nhầm lẫn trên tập kiểm thử (bản 2)](reports/figures/ma_tran_nham_lan.png)

![Độ tin cậy trước và sau hiệu chỉnh](reports/figures/hieu_chinh.png)

![Đổi độ phủ lấy độ chính xác](reports/figures/nguong_tin_cay.png)

![Độ chính xác khi ảnh bị hỏng (bản 2)](reports/figures/dieu_kien_chup.png)

</details>

<details>
<summary>Xem giao diện hỏi thêm thông tin và nhóm ảnh theo tình trạng</summary>

![Khối câu hỏi cho người trồng và phần phân tích vì sao](assets/screenshots/vi-sao.png)

![Nên làm gì: việc chung theo thứ tự, rồi việc riêng của các lý do hợp với dữ kiện](assets/screenshots/nen-lam.png)

![Xem cả vườn một lượt: gom ảnh cùng bệnh, xếp việc gấp lên trước](assets/screenshots/ca-vuon.png)

</details>

## Giới hạn khi dùng tại vườn

- Mỗi ảnh chỉ nhận một nhãn. Mô hình chưa đo mức độ bệnh hoặc phát hiện nhiều tình trạng đồng thời.
- Chỉ có ảnh lá trong lớp khỏe mạnh. Ảnh thân hoặc trái khỏe vẫn có thể bị gán nhầm một tên bệnh.
- Mười trong 16 lớp chỉ xuất hiện ở một nguồn ảnh. Mô hình có thể học cả phông nền và cách chụp.
- Ứng dụng chưa phân biệt được sầu riêng với cây khác. Trong 236 ảnh lá cây khác, 55,5% vẫn bị gọi tên một bệnh sầu riêng.
- Bước nhận ra ảnh không có cây mới đo trên rất ít ảnh trái, cành và thân, và chưa chạy lại trên tập kiểm thử của Mendeley và Vĩnh Long.
- Bộ quy tắc về thời tiết, mức ưu tiên và nguyên nhân gợi ý chưa được kiểm chứng với nhà vườn. Cần người có chuyên môn xác nhận tại chỗ. Công cụ không kê đơn thuốc.

## Nguồn dữ liệu và giấy phép

- [Durian Leaf Disease Dataset, Mendeley v5](https://doi.org/10.17632/pxzvksbwnj.5) · CC BY 4.0
- [Bộ ảnh bệnh và sâu hại sầu riêng Vĩnh Long](https://doi.org/10.17632/mhjwyb5p48.1) · CC BY 4.0
- [DurianLDD](https://www.kaggle.com/datasets/cthng123/durian-leaf-disease-dataset) · [Bài báo về bộ ảnh](https://doi.org/10.1016/j.displa.2026.103451) · CC BY 4.0
- [VNDurLeaf](https://www.kaggle.com/datasets/nguynphancminh/durianleafsubset2) · Apache 2.0
- Ảnh dùng để học và đo bước nhận ra ảnh không có cây: [13 nguồn kèm phiên bản và giấy phép](reports/ngoai-phong-thi-nghiem.md#5-nguồn-ảnh)
- Ảnh ly cà phê trong hình minh họa: Rachel Michetti, CC0, lấy từ scikit-image
- [Open-Meteo](https://open-meteo.com/) cung cấp dữ liệu thời tiết.

Kho mã dùng giấy phép MIT. Ảnh gốc do từng nguồn phân phối theo điều kiện riêng.

[README trước khi biên tập](https://github.com/giakhanh22102004abcd-cmyk/durian-leaf-disease-classification/blob/e19fb34d4eb142bbc8fa6307c7c0791ecd44e26f/README.md)

---

[Đặng Gia Khánh](https://giakhanh22102004abcd-cmyk.github.io/) · [Liên hệ](https://giakhanh22102004abcd-cmyk.github.io/#lien-he) · [GitHub](https://github.com/giakhanh22102004abcd-cmyk)
