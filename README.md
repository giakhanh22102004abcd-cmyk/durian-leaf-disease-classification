# Chẩn đoán sầu riêng: chụp một tấm ảnh, biết cây bị gì và vì sao

Một tấm ảnh điện thoại chụp gần một chiếc lá, một trái hay một đoạn thân. Từ chừng đó, công cụ nói cho người trồng biết cây đang ở tình trạng nào trong 15 tình trạng, hỏi thêm vài câu về mưa nắng, đất và phân bón để xét vì sao cây bị, rồi xếp việc nào cần làm trước. Trên 1.472 ảnh chưa từng thấy lúc học, công cụ gọi đúng **98,0%**; khi nó nói "khá chắc" (98,7% số ảnh), nó đúng **98,8%**. Cách làm của bản 1, dựng lại và đem ra đúng phép thử ấy trên ảnh lá, chỉ đúng 85,7%.

> Bản 2 của đồ án môn AIL303m (Khoa Trí tuệ nhân tạo, Trường Đại học FPT, cơ sở Đà Nẵng): làm lại từ đầu trên hai bộ dữ liệu mới, thêm yếu tố môi trường, huấn luyện và chấm điểm theo cách khắt khe nhất mà dữ liệu cho phép. Mọi con số bên dưới do chính kho mã này sinh ra; bảng gốc nằm trong `reports/tables` và `reports/evidence.json`. Cách làm từng bước có trong [bài viết kỹ thuật trên Notion](https://www.notion.so/42dadf769ce0812b96e7c41a2f222d75).
>
> [Hồ sơ tác giả](https://github.com/giakhanh22102004abcd-cmyk) · Vai trò: **Trưởng nhóm**

![Màn hình kết quả: tên bệnh, vì sao cây bị, việc nên làm](assets/screenshots/ket-qua.png)

## Những con số đáng nói nhất

| | |
| :--- | :--- |
| Dữ liệu mới | 7.344 ảnh sau khi làm sạch, từ hai bộ dữ liệu công khai: ảnh lá chụp cận và ảnh chụp ngoài một vườn ở Vĩnh Long. 15 tình trạng trên lá, trái, cành và thân, kể cả lá khỏe. |
| Gọi đúng trên ảnh chưa từng thấy | **98,0%** trên 1.472 ảnh (khoảng tin cậy 95%: 97,2% đến 98,7%), macro-F1 0,980 |
| Khi công cụ nói "khá chắc" | 98,7% số ảnh, và trong số đó đúng **98,8%**. 19 ảnh còn lại được nói thẳng là "chưa chắc" |
| Cùng phép thử, cách làm quen thuộc | Đặc trưng thủ công và học máy cổ điển: 85,7% trên cùng 523 ảnh lá, so với **97,9%** |
| Độ chắc nói ra là độ chắc thật | Sai lệch giữa độ chắc báo ra và tỉ lệ đúng thật (ECE) giảm từ 0,106 xuống **0,006** |
| Chạy trên máy thường | Mô hình 56 MB chạy trên CPU, không cần card đồ họa; trùng kết luận 100% với bản gốc trên 300 ảnh |
| Độ tin của mã | 30 kiểm thử tự động |

## Vì sao tin được con số này

**Thi thật, không thi thử.** 1.472 ảnh kiểm thử bị khóa lại từ đầu. Mọi lựa chọn (mô hình nào, học bao lâu, ngưỡng bao nhiêu) chỉ dựa trên 5.872 ảnh còn lại, chia làm 5 phần để mỗi phần lần lượt làm đề thi thử. Tập kiểm thử chỉ được mở đúng một lần, khi mọi thứ đã chốt. Điểm thi thật (0,980) cao hơn điểm thi thử (0,971) vì mô hình cuối được học trên cả 5.872 ảnh, nhiều hơn mỗi lần thi thử một phần tư; khi so với mô hình khác, con số nên dùng là 0,971.

**Dọn đề trước khi thi.** Băm nội dung toàn bộ 8.032 tệp ảnh của hai bộ dữ liệu cho ra một phát hiện quan trọng: bộ ảnh ngoài vườn có 467 nhóm ảnh trùng hệt nhau (1.151 tệp), và **206 ảnh nằm cùng lúc ở hơn một tập Train / Validation / Test của chính tác giả**. Ai dùng nguyên phép chia gốc sẽ chấm điểm trên những ảnh mô hình đã thấy khi học. 684 tệp thừa bị loại, 4 ảnh mang hai nhãn bệnh khác nhau bị bỏ, và 168 nhóm ảnh gần giống nhau (353 ảnh) luôn nằm cùng một phía khi chia.

**Hơn cũ thật, không phải hơn do may.** Trên cùng 523 ảnh lá, mô hình mới đúng ở 68 ảnh mà cách cũ sai, và chỉ sai ở 4 ảnh mà cách cũ đúng. Khả năng chênh lệch ấy chỉ do may rủi nhỏ hơn một phần triệu tỉ (kiểm định McNemar, p ≈ 5·10⁻¹⁶).

**Sai thì sai ở đâu.** 30 trong 1.472 ảnh bị gọi sai, và gần như lỗi nào cũng rơi vào hai tình trạng trên cùng một bộ phận cây, trông giống nhau bằng mắt. Khó nhất là nấm hồng (F1 0,954), hay bị nhầm với nứt thân chảy nhựa vì cả hai cùng nằm trên vỏ thân, cành. Cả 99 ảnh lá khỏe đều được nhận đúng. Ảnh lá chụp cận đúng 97,9%, ảnh ngoài vườn đúng 98,0%.

![F1 của từng tình trạng trên tập kiểm thử](reports/figures/f1_tung_lop.png)

![Ma trận nhầm lẫn trên tập kiểm thử](reports/figures/ma_tran_nham_lan.png)

## Ba ý tưởng làm nên kết quả

**1. Dạy lại cả mạng, không chỉ lớp cuối.** Ba bậc thang rất rõ. Đặc trưng thủ công (màu sắc, kết cấu, hình dạng) dừng ở 0,85. Chỉ cần thay bằng đặc trưng của một mạng đã học trên hàng triệu ảnh, giữ nguyên bộ phân loại đơn giản, là lên 0,93 đến 0,94. Dạy lại toàn bộ mạng ConvNeXt-Tiny trên ảnh sầu riêng cộng thêm 0,03 nữa, và cũng là cách dao động ít nhất giữa 5 lần thi thử. Mười hai lượt học, ảnh 256 px, ảnh được trộn với nhau (MixUp, CutMix) để mô hình không học thuộc, tất cả chạy gọn trên một card đồ họa 4 GB.

![So sánh các mô hình qua kiểm định chéo 5 fold](reports/figures/so_sanh_mo_hinh.png)

| Cách làm (macro-F1, trung bình 5 lần thi thử) | Chấm trên 6 lớp lá | Chấm trên 15 tình trạng |
| :--- | :---: | :---: |
| Đặc trưng thủ công + hồi quy logistic | 0,817 ± 0,018 | |
| Đặc trưng thủ công + SVM | 0,829 ± 0,023 | |
| Đặc trưng thủ công + Gradient Boosting | 0,848 ± 0,017 | |
| Mạng học sẵn DINOv2, chỉ học lớp cuối | 0,928 ± 0,010 | 0,928 ± 0,007 |
| Mạng học sẵn ConvNeXt-Tiny, chỉ học lớp cuối | 0,934 ± 0,010 | 0,940 ± 0,009 |
| **Dạy lại cả mạng ConvNeXt-Tiny** | **0,964 ± 0,007** | **0,971 ± 0,004** |

**2. Một mô hình cho cả vườn, không chỉ cho lá.** Hai bộ dữ liệu được gộp thành 15 tình trạng: bệnh trên lá, thối trái, nứt thân chảy nhựa, nấm hồng, rệp sáp, bọ trĩ, vàng lá... Chấm riêng trên ảnh lá, mô hình 15 tình trạng này vẫn vượt mọi mô hình chỉ học 6 lớp lá.

**3. Biết lúc nào nên nói "chưa chắc".** Một công cụ cho người trồng mà lúc nào cũng trả lời chắc nịch thì nguy hiểm. Trước khi chỉnh, mô hình tự báo khiêm tốn hơn thực tế: 1.276 ảnh báo chắc khoảng 89% nhưng thật ra đúng 99%. Độ chắc được hiệu chỉnh lại, rồi đặt một ngưỡng 76%: dưới ngưỡng, công cụ nói "chưa chắc" và hướng dẫn chụp lại. Cả hai con số chỉ được chọn trên các lần thi thử, rồi áp nguyên lên tập kiểm thử: công cụ tự kết luận 1.453 ảnh (98,7%) và đúng 98,8%. Trong 19 ảnh nó nhường lại cho người xem, có 12 ảnh mô hình đã đoán sai.

![Độ tin cậy trước và sau hiệu chỉnh](reports/figures/hieu_chinh.png)

![Đổi độ phủ lấy độ chính xác](reports/figures/nguong_tin_cay.png)

## Yếu tố môi trường: dùng đúng chỗ của nó

Mô hình chỉ lo một việc: nhìn ảnh và nhận ra cây đang bị gì. Mưa nắng, đất và phân bón không nằm trong ảnh, nên chúng được dùng ở bước sau, để trả lời câu người trồng thật sự hỏi: **vì sao cây bị, và có gấp không.**

Khi chụp ảnh, người trồng bấm trả lời tám câu ngắn: mấy ngày qua có mưa không, nhiều hay ít; nắng có gắt không; đất quanh gốc khô hay sũng nước; bón phân lần gần nhất khi nào; có phun thuốc không; tán rậm hay thoáng; cây đang ra đọt, ra hoa hay nuôi trái; có nhiều kiến không. Mỗi câu trả lời là một dữ kiện. Với lá cháy khô chẳng hạn, công cụ không dừng ở cái tên "cháy lá" mà xét sáu lý do: thiếu nước và nắng gắt, rễ yếu vì đất úng, bón phân hay phun thuốc quá tay, thiếu kali, nước tưới bị mặn, nấm. Lý do nào hợp với dữ kiện thì lên đầu và ghi rõ hợp ở điểm nào; lý do nào trái với dữ kiện thì xuống cuối. Cả thảy 50 lý do, lý do nào cũng kèm cách tự kiểm tra ngoài vườn.

![Khối câu hỏi cho người trồng và phần phân tích vì sao](assets/screenshots/vi-sao.png)

Lý do hợp với dữ kiện còn kéo theo việc riêng vào phần "Nên làm gì". Lá vàng ở một cây hơn 3 tháng chưa bón phân, chẳng hạn, nhận thêm dòng: *"Nếu đúng là thiếu đạm: khi đã chắc rễ còn khỏe, bón bổ sung phân có đạm, chia nhỏ nhiều lần."* Thời tiết 7 ngày của vùng trồng (Open-Meteo), hoặc câu trả lời về mưa nếu người trồng đã cho biết, quyết định việc nào làm ngay, việc nào làm trong tuần.

![Nên làm gì: việc chung theo thứ tự, rồi việc riêng của các lý do hợp với dữ kiện](assets/screenshots/nen-lam.png)

Hai nguyên tắc được giữ chặt và có kiểm thử: câu trả lời và thời tiết **không bao giờ** làm đổi kết quả xem ảnh, và không được dùng để "cứu" một kết quả chưa chắc.

## Một phát hiện đáng giá: mô hình học cả kiểu ảnh

Hai bộ dữ liệu chỉ chung nhau đúng một tình trạng là thán thư; 14 tình trạng còn lại chỉ đến từ một nguồn ảnh. Vậy mô hình học bệnh, hay học "ảnh này của bộ nào"? Phép thử: bỏ toàn bộ ảnh thán thư của một nguồn ra khỏi lúc học, rồi xem mô hình còn nhận ra thán thư của nguồn đó không. Câu trả lời nói thẳng: chỉ **20,5%** (ảnh ngoài vườn) và **24,7%** (ảnh lá chụp cận), phần lớn bị gọi là cháy lá. Kiểu ảnh của mỗi nguồn ảnh hưởng mạnh đến kết luận.

Trên tập kiểm thử điều này không lộ ra (chỉ 8 trong 1.472 ảnh bị đoán sang tình trạng của nguồn kia), vì ảnh kiểm thử cùng kiểu với ảnh học. Với ảnh của một vườn khác, một chiếc điện thoại khác, độ chính xác có thể thấp hơn các con số ở trên. Đó là lý do công cụ có ngưỡng "chưa chắc", và thêm ảnh từ nhiều vườn là việc nên làm đầu tiên ở bản kế tiếp.

## Chụp xấu thì sao

Ảnh chụp ngoài vườn không đẹp như ảnh trong bộ dữ liệu. Bảy kiểu hỏng ảnh thường gặp, mỗi kiểu ba mức, được áp lên toàn bộ tập kiểm thử:

| Kiểu ảnh hỏng | Nhẹ | Vừa | Nặng |
| :--- | :---: | :---: | :---: |
| Thiếu sáng | 97,8% | 97,1% | 95,8% |
| Độ phân giải thấp | 97,8% | 97,2% | 95,5% |
| Ám màu | 97,6% | 95,8% | 91,6% |
| Cháy sáng | 97,6% | 96,1% | 89,0% |
| Nén JPEG mạnh | 96,1% | 92,5% | 82,2% |
| Nhòe | 97,8% | 95,6% | 77,2% |
| Nhiễu hạt | 94,6% | 80,2% | **38,4%** |

Thiếu sáng hay ảnh nhỏ không đáng ngại. Điểm yếu là nhiễu hạt và nhòe nặng, đúng kiểu ảnh hay gặp khi chụp trong tán tối hoặc rung tay. Vì vậy web kiểm tra độ nét, độ sáng của ảnh trước khi xem, và nhắc bà con chụp chỗ đủ sáng, giữ chắc tay.

![Độ chính xác khi ảnh bị hỏng](reports/figures/dieu_kien_chup.png)

## Mô hình nhìn vào đâu

![Vùng ảnh mô hình dựa vào](reports/figures/vung_chu_y.png)

Bản đồ này được kiểm chứng, không chỉ để trang trí: che 20% số ô sáng nhất làm độ chắc của tình trạng được chọn giảm trung bình **0,20** và đổi kết luận ở **18,3%** số ảnh; che 20% số ô ngẫu nhiên chỉ giảm 0,03 và đổi kết luận 2,2%. Vùng sáng nằm đúng trên các đốm rong và các đám rệp sáp. Web hiện bản đồ này cạnh ảnh để bà con tự đối chiếu chỗ công cụ nhìn.

## Nói thẳng về giới hạn

- **Mới có ảnh của một vườn ngoài trời.** Ảnh ngoài vườn đều từ một vườn ở Vĩnh Long, và tập kiểm thử cùng kiểu với tập học. Chưa có phép thử trên ảnh của vườn khác.
- **Mô hình học cả kiểu ảnh** (phép thử thán thư ở trên): 14 trong 15 tình trạng chỉ có ở một kiểu ảnh.
- **Không có tình trạng "bệnh khác" hay "không phải sầu riêng".** Ảnh lạ vẫn bị gọi bằng một trong 15 tên; ngưỡng "chưa chắc" giảm bớt rủi ro này nhưng không loại bỏ được.
- **Chỉ lá mới có ảnh "khỏe".** Công cụ học "khỏe" từ ảnh chụp cận lá trên cây; không có ảnh trái, thân hay cành khỏe. Chụp một trái hay một đoạn thân lành, công cụ vẫn phải chọn một tên bệnh như thối trái hay nứt thân, trừ khi nó không đủ chắc và nói "chưa chắc". Rủi ro báo nhầm này chưa được đo.
- **Ảnh nhiễu hạt và ảnh bị nén** làm độ chính xác tụt mạnh: nhiễu nặng còn 38,4%, nén mạnh còn 82,2%. Web kiểm tra độ nét và độ sáng nhưng chưa đo độ nhiễu và mức nén. Nhiễu còn làm ảnh trông "nét" hơn với phép đo độ nét, nên ảnh chụp lúc trời tối có thể lọt qua; ảnh gửi qua Zalo hay Messenger thường đã bị nén lại.
- **Mỗi ảnh chỉ một tên, không đo bệnh nặng hay nhẹ.** Ngoài vườn các vấn đề hay đi cùng nhau (rệp sáp tiết chất ngọt, rồi bồ hóng mọc trên đó), nhưng công cụ chỉ trả về một tên. Mức "làm ngay hay theo dõi" dựa vào loại bệnh và thời tiết, không dựa vào bệnh đã lan bao nhiêu trên cây.
- **Phần "vì sao cây bị", mức gấp và áp lực bệnh theo thời tiết** là hệ luật viết từ kiến thức canh tác phổ biến: minh bạch, có kiểm thử, nhưng chưa được đối chiếu với số ca bệnh thật ngoài vườn.
- Với đốm nâu khô cành và loét lá, đốm viền vàng, tác giả bộ dữ liệu không nêu tác nhân gây bệnh, nên web nói rõ là chưa chắc nguyên nhân.
- Một ví dụ thật trên web: trong 16 ảnh mẫu (đều thuộc tập kiểm thử), 14 ảnh đúng và chắc, 1 ảnh công cụ nói "chưa chắc", 1 ảnh bồ hóng bị gọi nhầm là bọ trĩ với độ chắc 89%.
- **Chưa thử với nhà vườn thật.** Kiểm thử chỉ bảo đảm web không dùng từ kỹ thuật, chưa chứng minh bà con hiểu và làm theo được. Web cũng chưa có nút "kết quả này đúng hay sai" để gom lỗi mà học lại.
- Công cụ không kê đơn thuốc.

## Ứng dụng web cho người trồng

Trang web viết cho bà con trồng sầu riêng: không mã, không tên tiếng Anh, không thuật ngữ. Chụp hoặc tải ảnh lên, trả lời vài câu nếu muốn, rồi nhận tên bệnh theo cách gọi ở vườn, vì sao cây bị, việc nên làm theo thứ tự và gấp hay chưa. Mỗi tấm ảnh đi qua năm câu hỏi, câu nào cũng hiện câu trả lời và tiêu chí:

| | Câu hỏi | Tiêu chí |
| :---: | :--- | :--- |
| 1 | Ảnh có đủ rõ không? | Đủ lớn, đủ nét, đủ sáng so với chính những ảnh công cụ đã học |
| 2 | Cây đang bị gì? | Tình trạng giống nhất trong 15 tình trạng |
| 3 | Kết quả có chắc không? | Độ chắc từ 76% trở lên mới kết luận; thấp hơn thì nói "chưa chắc" |
| 4 | Vì sao cây bị? | So 50 lý do thường gặp với điều người trồng cho biết và thời tiết 7 ngày |
| 5 | Nên làm gì, gấp không? | Bệnh càng nặng, thời tiết càng thuận cho bệnh thì càng phải làm sớm |

Muốn xem cả vườn, bà con chụp nhiều cây một lượt (tối đa 60 ảnh). Công cụ gom các ảnh cùng bệnh, đếm số ảnh mỗi bệnh và xếp việc gấp lên trước. 16 ảnh mẫu được xem xong trong khoảng 6,5 giây, chỉ bằng CPU.

![Xem cả vườn một lượt: gom ảnh cùng bệnh, xếp việc gấp lên trước](assets/screenshots/ca-vuon.png)

## So với bản 1

| | Bản 1 | Bản 2 |
| :--- | :--- | :--- |
| Dữ liệu | 1 bộ, khoảng 2.559 ảnh lá chụp cận | 2 bộ, 7.344 ảnh sau khi làm sạch, cả ảnh chụp ngoài vườn |
| Nhận biết được | 7 lớp, chỉ trên lá | 15 tình trạng trên lá, trái, cành, thân |
| Mô hình | 5 mô hình cổ điển trên đặc trưng thủ công | Dạy lại cả mạng ConvNeXt-Tiny, so công bằng với 5 cách làm khác |
| Kết quả | F1 0,82 | macro-F1 0,980 trên 1.472 ảnh chưa từng thấy |
| Trên cùng 523 ảnh lá kiểm thử | Cách cũ dựng lại tốt nhất: macro-F1 0,856 | macro-F1 0,981 |
| Yếu tố môi trường | Không có | 8 câu hỏi cho người trồng và thời tiết 7 ngày, dùng để xét vì sao và mức gấp |
| Khi không chắc | Vẫn trả lời | Nói rõ "chưa chắc" và hướng dẫn chụp lại |
| Câu trả lời cho người dùng | Tên lớp của một ảnh | Tên bệnh, vì sao bị, việc nên làm, gấp hay chưa, xem cả vườn |

## Nguồn dữ liệu và giấy phép

- [Durian Leaf Disease Dataset, bản 5](https://doi.org/10.17632/pxzvksbwnj.5) (Mendeley Data), CC BY 4.0: 6 lớp ảnh lá chụp cận, 2.595 ảnh.
- [Bộ ảnh bệnh và sâu hại sầu riêng Vĩnh Long, bản 1](https://doi.org/10.17632/mhjwyb5p48.1) (Mendeley Data), CC BY 4.0: 10 lớp ảnh chụp ngoài vườn.
- Thời tiết: [Open-Meteo](https://open-meteo.com/).
- Ảnh gốc không nằm trong kho này; kho chỉ chứa mã, mô hình đã xuất, số liệu đánh giá và hình.
- Mã nguồn: MIT.

<sub>Công cụ hỗ trợ ra quyết định cho người trồng; không thay cán bộ bảo vệ thực vật và không kê đơn thuốc.</sub>
