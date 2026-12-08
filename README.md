<div align="center">

# Chẩn đoán bệnh sầu riêng từ ảnh

**Chụp một tấm ảnh: biết cây đang bị gì, vì sao bị, và việc nào cần làm trước.**

[Bài viết kỹ thuật đầy đủ trên Notion](https://www.notion.so/42dadf769ce0812b96e7c41a2f222d75) · [Hồ sơ tác giả](https://github.com/giakhanh22102004abcd-cmyk) · Vai trò: **Trưởng nhóm**

| **98,0%** | **0,980** | **15** | **98,8%** |
|:---:|:---:|:---:|:---:|
| độ chính xác trên 1.472 ảnh chưa từng thấy | macro-F1 kiểm thử | tình trạng trên lá, trái, cành, thân | đúng khi công cụ dám nói chắc (98,7% số ảnh) |

</div>

![Màn hình kết quả: tên bệnh, vì sao cây bị, việc nên làm](assets/screenshots/ket-qua.png)

## Phiên bản 2 đã đi xa đến đâu

Phiên bản 1 của kho này phân loại lá sầu riêng bằng đặc trưng thủ công và học máy cổ điển, đạt F1 0,82. Phiên bản 2 làm lại từ dữ liệu:

| | Phiên bản 1 | Phiên bản 2 |
| :--- | :--- | :--- |
| Nhận biết được | 7 lớp, chỉ trên lá chụp cận | **15 tình trạng** trên lá, trái, cành, thân, cả ảnh chụp ngoài vườn |
| Dữ liệu | 1 bộ, khoảng 2.559 ảnh | **2 bộ, 7.344 ảnh** sau khi làm sạch, chia tập chống rò rỉ |
| Mô hình | 5 mô hình cổ điển trên đặc trưng thủ công | **ConvNeXt-Tiny tinh chỉnh toàn mạng**, so công bằng với 5 mô hình khác trên cùng 5 fold |
| Kết quả | F1 0,82 | **macro-F1 0,980** trên 1.472 ảnh kiểm thử chấm đúng một lần |
| Trên cùng 523 ảnh lá kiểm thử | mốc cổ điển dựng lại tốt nhất: macro-F1 0,856 (Gradient Boosting) | **macro-F1 0,981** |
| Khi không chắc | vẫn trả lời | **nói rõ "chưa chắc"** và hướng dẫn chụp lại |
| Sau tên bệnh | hết | **phân tích vì sao cây bị** từ 8 câu hỏi cho người trồng và thời tiết 7 ngày, rồi xếp việc gấp hay chưa |
| Giao diện | không có | **web viết cho bà con trồng sầu riêng**: không mã, không thuật ngữ |

## Kết quả

### Ba hướng mô hình, một phép so sánh công bằng

Mọi mô hình được chấm trên **cùng 5 fold**, chia theo nhóm ảnh gần trùng để một tấm ảnh và bản sao của nó không bao giờ nằm ở hai phía. Mô hình được chọn bằng kiểm định chéo; tập kiểm thử chỉ được mở **một lần**, sau khi mọi quyết định đã chốt.

![So sánh các mô hình qua kiểm định chéo 5 fold](reports/figures/so_sanh_mo_hinh.png)

| Phạm vi | Mô hình | Hướng | macro-F1, 5 fold |
| :--- | :--- | :--- | :---: |
| 6 lớp lá | Logistic Regression trên 674 đặc trưng thủ công | Học máy cổ điển | 0,817 ± 0,018 |
| 6 lớp lá | SVM (RBF) trên 674 đặc trưng thủ công | Học máy cổ điển | 0,829 ± 0,023 |
| 6 lớp lá | Hist Gradient Boosting trên 674 đặc trưng thủ công | Học máy cổ điển | 0,848 ± 0,017 |
| 6 lớp lá | DINOv2 ViT-S/14 đóng băng + hồi quy logistic | Học máy trên đặc trưng học sâu | 0,928 ± 0,010 |
| 6 lớp lá | ConvNeXt-Tiny đóng băng + hồi quy logistic | Học máy trên đặc trưng học sâu | 0,934 ± 0,010 |
| 6 lớp lá | ConvNeXt-Tiny tinh chỉnh (mô hình 15 lớp, chấm trên ảnh lá) | Học sâu | 0,964 ± 0,007 |
| 15 tình trạng | DINOv2 ViT-S/14 đóng băng + hồi quy logistic | Học máy trên đặc trưng học sâu | 0,928 ± 0,007 |
| 15 tình trạng | ConvNeXt-Tiny đóng băng + hồi quy logistic | Học máy trên đặc trưng học sâu | 0,940 ± 0,009 |
| 15 tình trạng | **ConvNeXt-Tiny tinh chỉnh toàn mạng** | Học sâu | **0,971 ± 0,004** |

Ba bậc thang rất rõ. Đặc trưng thủ công dừng ở 0,85. Chỉ thay bằng đặc trưng của một mạng đã học trên ảnh lớn, giữ nguyên hồi quy logistic, là lên 0,93 - 0,94. Tinh chỉnh toàn mạng ConvNeXt-Tiny (12 epoch, ảnh 256 px, MixUp / CutMix, làm trơn nhãn, AdamW, chạy gọn trên GPU 4 GB) cộng thêm 0,03 nữa: **0,971 ± 0,004** trên 15 tình trạng, cũng là mô hình dao động ít nhất giữa các fold. Chấm riêng trên ảnh lá, mô hình 15 lớp này vẫn vượt mọi mô hình chỉ học 6 lớp lá.

### Trên 1.472 ảnh chưa từng thấy

| Thước đo | Kết quả | Khoảng tin cậy 95% (bootstrap) |
| :--- | :---: | :---: |
| Accuracy | **98,0%** | 97,2% - 98,7% |
| macro-F1 | **0,980** | 0,973 - 0,987 |
| Precision / Recall (macro) | 0,980 / 0,981 | |
| Số ảnh sai | 30 / 1.472 | |

Điểm kiểm thử cao hơn điểm kiểm định chéo (0,971) vì mô hình cuối học trên toàn bộ 5.872 ảnh phát triển, nhiều hơn mỗi mô hình fold một phần tư. Khi so với mô hình khác, con số nên dùng là 0,971 của kiểm định chéo; còn 0,980 là điểm của đúng mô hình đang chạy trên web.

![F1 của từng tình trạng trên tập kiểm thử](reports/figures/f1_tung_lop.png)

![Ma trận nhầm lẫn trên tập kiểm thử](reports/figures/ma_tran_nham_lan.png)

- Lớp khó nhất là **nấm hồng** (F1 0,954). Cặp nhầm nhiều nhất là nấm hồng với nứt thân chảy nhựa (4 ảnh một chiều, 2 ảnh chiều kia): cả hai đều nằm trên vỏ thân, cành. Gần như mọi lỗi rơi vào những tình trạng trên cùng một bộ phận cây và trông giống nhau bằng mắt.
- 99/99 ảnh lá khỏe được nhận đúng; ngược lại có 1 ảnh vàng lá bị gọi là lá khỏe.
- Theo nguồn ảnh: 97,9% trên ảnh lá chụp cận, 98,0% trên ảnh ngoài vườn.
- Trên đúng 523 ảnh lá kiểm thử, mô hình sâu đúng ở 68 ảnh mà Gradient Boosting sai, và chỉ sai ở 4 ảnh mà Gradient Boosting đúng (kiểm định McNemar, p ≈ 5·10⁻¹⁶).
- Gộp 5 mô hình fold cho 98,2% / 0,983, nhưng chạy chậm gấp năm lần, nên web dùng một mô hình cuối.

### Biết lúc nào nên nói "chưa chắc"

Một công cụ cho người trồng mà lúc nào cũng trả lời chắc nịch thì nguy hiểm. Ở đây xác suất được hiệu chỉnh (chia nhiệt độ) và có một ngưỡng chấp nhận; cả hai con số chỉ được chọn trên dự đoán ngoài fold, rồi áp nguyên lên tập kiểm thử.

![Độ tin cậy trước và sau hiệu chỉnh](reports/figures/hieu_chinh.png)

![Đổi độ phủ lấy độ chính xác](reports/figures/nguong_tin_cay.png)

Nhiệt độ T = 0,64 và ngưỡng 76% được chọn trên 5.872 dự đoán ngoài fold, với mục tiêu: nhóm được tự kết luận phải đúng từ 98% trở lên. Áp nguyên lên tập kiểm thử, công cụ tự kết luận **1.453 ảnh (98,7%) và đúng 98,8%**; 19 ảnh còn lại được chuyển cho người xem. Trong 19 ảnh đó có 12 ảnh mô hình đã đoán sai: ngưỡng chặn được 12 trong 30 lỗi, đổi lại 7 ảnh đúng phải nhờ người xem.

Trước hiệu chỉnh, mô hình tự báo khiêm tốn hơn thực tế (1.276 ảnh báo khoảng 89% nhưng đúng 99%), hệ quả quen thuộc của làm trơn nhãn và MixUp. Sau hiệu chỉnh, sai số xác suất (ECE) giảm từ 0,106 xuống **0,006**, nên con số "độ chắc" trên web là con số tin được.

### Ảnh chụp ngoài vườn không đẹp như ảnh trong bộ dữ liệu

Bảy kiểu hỏng ảnh thường gặp (thiếu sáng, cháy sáng, nhòe, nhiễu, nén JPEG mạnh, ám màu, độ phân giải thấp), mỗi kiểu ba mức, áp lên toàn bộ tập kiểm thử:

![Độ chính xác khi ảnh bị hỏng](reports/figures/dieu_kien_chup.png)

Mô hình chịu tốt thiếu sáng (95,8% ở mức nặng), độ phân giải thấp (95,5%) và ám màu (91,6%). Điểm yếu là **nhiễu hạt** (80,2% ở mức vừa, 38,4% ở mức nặng) và **ảnh nhòe nặng** (77,2%), đúng kiểu ảnh hay gặp khi chụp trong tán tối hoặc rung tay. Vì vậy web kiểm tra độ nét, độ sáng của ảnh trước khi xem (ngưỡng lấy từ chính ảnh phát triển) và nhắc bà con chụp chỗ đủ sáng, giữ chắc tay.

### Mô hình nhìn vào đâu

![Vùng ảnh mô hình dựa vào](reports/figures/vung_chu_y.png)

Bản đồ này được kiểm chứng, không chỉ để trang trí: che 20% số ô sáng nhất làm xác suất của lớp được chọn giảm trung bình **0,20** và đổi kết luận ở **18,3%** số ảnh; che 20% số ô ngẫu nhiên chỉ giảm 0,03 và đổi kết luận 2,2%. Vùng sáng nằm đúng trên các đốm rong và các đám rệp sáp. Web hiện bản đồ này cạnh ảnh để bà con tự đối chiếu chỗ công cụ nhìn.

## Điều tìm ra trong dữ liệu

Trước khi huấn luyện, toàn bộ 8.032 tệp ảnh của hai bộ dữ liệu được băm nội dung và so ảnh gần trùng. Kết quả đáng giá hơn dự tính:

- Bộ ảnh ngoài vườn có **467 nhóm ảnh trùng hoàn toàn** (1.151 tệp); 684 tệp thừa bị loại.
- Trong đó **206 ảnh nằm ở hơn một tập Train / Validation / Test của chính tác giả** (588 tệp). Ai dùng nguyên phép chia gốc sẽ chấm điểm trên ảnh đã thấy lúc huấn luyện.
- 4 ảnh bị loại vì cùng một ảnh mà mang hai nhãn bệnh khác nhau.
- 168 nhóm ảnh gần trùng (353 ảnh) được giữ cùng một phía của phép chia.

Còn lại **7.344 ảnh**: 5.872 để phát triển (5 fold) và 1.472 để kiểm thử.

Hai bộ dữ liệu chỉ chung nhau đúng một lớp (thán thư), nên 14 trong 15 lớp chỉ đến từ một nguồn ảnh. Nguy cơ mô hình "học kiểu ảnh" thay vì học bệnh được đo riêng:

Thán thư là lớp duy nhất có ở cả hai nguồn. Phép thử: bỏ toàn bộ ảnh thán thư của một nguồn ra khỏi huấn luyện, rồi xem mô hình còn nhận ra thán thư của nguồn đó không. Kết quả nói thẳng: chỉ **20,5%** (ảnh ngoài vườn) và **24,7%** (ảnh lá chụp cận); phần lớn bị gọi là cháy lá. Kiểu ảnh của mỗi nguồn ảnh hưởng mạnh đến kết luận. Trên tập kiểm thử điều này không lộ ra (chỉ 8 trong 1.472 ảnh bị đoán sang lớp của nguồn kia) vì ảnh kiểm thử cùng kiểu với ảnh huấn luyện. Với ảnh của một vườn khác, một điện thoại khác, độ chính xác có thể thấp hơn các con số ở trên. (Phép thử này dùng đặc trưng DINOv2 đóng băng để chạy được trên máy 4 GB.)

## Từ tên bệnh đến việc cần làm

Mô hình chỉ lo một việc: nhìn ảnh và nhận ra cây đang bị gì. Phần còn lại là một lớp phân tích minh bạch, viết bằng lời của người làm vườn.

![Khối câu hỏi cho người trồng và phần phân tích vì sao](assets/screenshots/vi-sao.png)

Mỗi tấm ảnh đi qua năm câu hỏi, câu nào cũng hiện câu trả lời và tiêu chí:

| | Câu hỏi | Tiêu chí |
| :---: | :--- | :--- |
| 1 | Ảnh có đủ rõ không? | Đủ lớn, đủ nét, đủ sáng so với chính những ảnh công cụ đã học |
| 2 | Cây đang bị gì? | Tình trạng giống nhất trong 15 tình trạng |
| 3 | Kết quả có chắc không? | Độ chắc từ 76% trở lên mới kết luận; thấp hơn thì nói "chưa chắc" |
| 4 | Vì sao cây bị? | So 50 lý do thường gặp với điều người trồng cho biết và thời tiết 7 ngày |
| 5 | Nên làm gì, gấp không? | Bệnh càng nặng, thời tiết càng thuận cho bệnh thì càng phải làm sớm |

Bước 4 là phần mới nhất. Khi chụp ảnh, người trồng bấm trả lời tám câu ngắn: mấy ngày qua có mưa không, nhiều hay ít; nắng có gắt không; đất quanh gốc khô hay sũng nước; bón phân lần gần nhất khi nào; có phun thuốc không; tán rậm hay thoáng; cây đang ra đọt, ra hoa hay nuôi trái; có nhiều kiến không. Mỗi câu trả lời là một dữ kiện. Với lá bị cháy khô chẳng hạn, công cụ không dừng ở cái tên "cháy lá" mà xếp sáu lý do: thiếu nước và nắng gắt, rễ yếu vì đất úng, bón phân hay phun thuốc quá tay, thiếu kali, nước tưới bị mặn, nấm. Lý do nào hợp với dữ kiện thì lên đầu và ghi rõ hợp ở điểm nào; lý do nào trái với dữ kiện thì xuống cuối. Mỗi lý do đều kèm cách tự kiểm tra ngoài vườn, và lý do nào hợp với dữ kiện còn kéo theo việc riêng vào phần "Nên làm gì". Lá vàng ở một cây hơn 3 tháng chưa bón phân, chẳng hạn, nhận thêm dòng: *"Nếu đúng là thiếu đạm: khi đã chắc rễ còn khỏe, bón bổ sung phân có đạm, chia nhỏ nhiều lần."*

![Nên làm gì: việc chung theo thứ tự, rồi việc riêng của các lý do hợp với dữ kiện](assets/screenshots/nen-lam.png)

Hai nguyên tắc được giữ chặt và có kiểm thử: câu trả lời và thời tiết **không bao giờ** làm đổi kết quả xem ảnh, và không được dùng để "cứu" một kết quả chưa chắc.

![Xem cả vườn một lượt: gom ảnh cùng bệnh, xếp việc gấp lên trước](assets/screenshots/ca-vuon.png)

## Giới hạn, nói thẳng

- **Tập kiểm thử cùng phân phối với tập huấn luyện:** cùng hai bộ dữ liệu, ảnh ngoài vườn đều từ một vườn ở Vĩnh Long. Chưa có phép thử trên ảnh của vườn khác.
- **Lối tắt theo nguồn ảnh là có thật** (phép thử thán thư ở trên): 14 trong 15 tình trạng chỉ có ở một kiểu ảnh.
- **Không có lớp "bệnh khác" hay "không phải sầu riêng":** ảnh lạ vẫn bị gọi bằng một trong 15 tên. Ngưỡng tin cậy giảm bớt rủi ro này nhưng không loại bỏ được.
- **Nhiễu hạt nặng** làm độ chính xác tụt mạnh; web kiểm tra độ nét và độ sáng nhưng chưa đo độ nhiễu.
- **Phần "vì sao cây bị", mức gấp và áp lực bệnh theo thời tiết** là hệ luật viết từ kiến thức canh tác phổ biến: minh bạch, có kiểm thử, nhưng chưa được đối chiếu với số ca bệnh thật ngoài vườn.
- Với đốm nâu khô cành và loét lá, đốm viền vàng, tác giả bộ dữ liệu không nêu tác nhân gây bệnh, nên web nói rõ là chưa chắc nguyên nhân.
- Một ví dụ thật trên web: trong 16 ảnh mẫu (đều thuộc tập kiểm thử), 14 ảnh đúng và chắc, 1 ảnh công cụ nói "chưa chắc", 1 ảnh bồ hóng bị gọi nhầm là bọ trĩ với độ chắc 89%.
- Công cụ không kê đơn thuốc.

## Dữ liệu

| Bộ dữ liệu | Nội dung | Giấy phép |
| :--- | :--- | :--- |
| [Durian Leaf Disease Dataset, bản 5](https://doi.org/10.17632/pxzvksbwnj.5) (Mendeley Data) | 6 lớp ảnh lá chụp cận, 2.595 ảnh | CC BY 4.0 |
| [Bộ ảnh bệnh và sâu hại sầu riêng Vĩnh Long, bản 1](https://doi.org/10.17632/mhjwyb5p48.1) (Mendeley Data) | 10 lớp ảnh chụp ngoài vườn | CC BY 4.0 |

Thời tiết lấy từ [Open-Meteo](https://open-meteo.com/). Ảnh gốc không nằm trong kho này; kho chỉ chứa mã, mô hình đã xuất, số liệu đánh giá và hình.

<sub>Công cụ hỗ trợ ra quyết định cho người trồng; không thay cán bộ bảo vệ thực vật và không kê đơn thuốc.</sub>
