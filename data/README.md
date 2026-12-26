# Dữ liệu

Kho mã này **không chứa ảnh gốc** của hai bộ dữ liệu. Chỉ có 16 ảnh mẫu trong `web/samples/` (lấy từ phần
kiểm thử, mô hình chưa từng thấy khi huấn luyện) để người dùng thử ứng dụng.

## Hai nguồn ảnh, cùng giấy phép CC BY 4.0

| | Bộ ảnh lá (phòng thu) | Bộ ảnh vườn Vĩnh Long |
| :--- | :--- | :--- |
| Tên gốc | A Durian Leaf Image Dataset of Common Diseases in Vietnam for Agricultural Diagnosis | Image Dataset of Ten Durian Diseases Captured in Real-Field Conditions from a Family Orchard in Vinh Long, Vietnam |
| Nơi lưu trữ | Mendeley Data, phiên bản 5 | Mendeley Data, phiên bản 1 |
| DOI | [10.17632/pxzvksbwnj.5](https://doi.org/10.17632/pxzvksbwnj.5) | [10.17632/mhjwyb5p48.1](https://doi.org/10.17632/mhjwyb5p48.1) |
| Tác giả | Nguyen Thanh Truong, Nguyen Xuan Linh, Cap Pham Dinh Thang, Le Tuong (ĐHQG TP.HCM) | Tan Nguyen (Trường ĐH Công nghệ Thông tin) |
| Nơi chụp | Bình Phước và Tiền Giang, tháng 1/2025 | Một vườn gia đình và bốn vườn lân cận ở Vĩnh Long, chụp bằng iPhone 14 |
| Nội dung | 6 lớp trên lá, ảnh vuông 400 x 400 | 10 lớp trên lá, cành, thân, trái; ảnh chụp tại vườn, nền phức tạp |
| Số tệp ảnh | 2.595 | 5.437 (sau khi gộp 14 cặp trùng tên khác đuôi) |
| Giấy phép | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Cả hai bộ được dùng lại theo đúng điều khoản ghi công. Mô tả nơi chụp và thiết bị ở bảng trên là theo lời
tác giả từng bộ dữ liệu.

## Những thay đổi dự án đã làm trên dữ liệu

- **Thu nhỏ ảnh vườn**: cạnh dài tối đa 1.024 px, lưu JPEG chất lượng 92. Bộ gốc 5,4 GB còn 642 MB; mã băm MD5
  của từng tệp gốc được giữ trong `manifest.csv` để việc dò ảnh trùng vẫn dựa trên tệp gốc.
- **Bỏ ảnh trùng hoàn toàn**: giữ một bản cho mỗi nội dung (684 tệp bị loại, tất cả ở bộ Vĩnh Long).
- **Bỏ ảnh gần trùng mang hai nhãn**: 4 ảnh.
- **Chia lại tập** theo nhóm ảnh gần trùng, không dùng cách chia gốc của tác giả.
- **Gộp nhãn** hai bộ thành 15 lớp; thán thư là lớp duy nhất có ở cả hai nguồn.

## Điều tìm thấy khi kiểm tra dữ liệu

| Phát hiện | Con số |
| :--- | ---: |
| Nhóm ảnh trùng hoàn toàn (cùng MD5) trong bộ Vĩnh Long | 467 nhóm, 1.151 tệp |
| Ảnh xuất hiện ở hơn một thư mục Train / Validation / Test của tác giả | 206 ảnh (588 tệp) |
| Ảnh trùng hoàn toàn trong bộ lá phiên bản 5 | 0 |
| Nhóm ảnh gần trùng (dHash 64 bit, lệch tối đa 6 bit) còn lại sau khi lọc | 168 nhóm, 353 ảnh |
| Ảnh xoay hoặc lật của nhau (dấu hiệu tăng cường sẵn) | 18 cặp nghi vấn trên 4.749 ảnh vườn, 0 ở bộ lá |

Ý nghĩa: nếu giữ nguyên cách chia gốc của bộ Vĩnh Long, **206 ảnh kiểm thử hoặc kiểm định đã có mặt trong tập
huấn luyện**, điểm số sẽ đẹp hơn thực tế. Vì vậy mọi con số của dự án được tính trên cách chia mới.

## Dữ liệu sau khi làm sạch: 7.344 ảnh, 15 lớp

| Lớp | Nguồn | Ảnh giữ lại | Phát triển | Kiểm thử |
| :--- | :--- | ---: | ---: | ---: |
| Lá khỏe | lá | 484 | 385 | 99 |
| Đốm rong (tảo) | lá | 462 | 368 | 94 |
| Cháy lá | lá | 439 | 353 | 86 |
| Thán thư | lá | 401 | 322 | 79 |
| Đốm lá Phomopsis | lá | 411 | 326 | 85 |
| Cháy lá Rhizoctonia | lá | 398 | 318 | 80 |
| Thán thư | vườn | 522 | 419 | 103 |
| Bọ trĩ | vườn | 341 | 272 | 69 |
| Đốm nâu, khô cành (stem blight) | vườn | 530 | 424 | 106 |
| Loét lá, đốm viền vàng (canker) | vườn | 457 | 366 | 91 |
| Nấm hồng | vườn | 512 | 413 | 99 |
| Nứt thân chảy nhựa | vườn | 524 | 420 | 104 |
| Rệp sáp | vườn | 484 | 384 | 100 |
| Thối trái | vườn | 343 | 272 | 71 |
| Bồ hóng | vườn | 526 | 422 | 104 |
| Vàng lá | vườn | 510 | 408 | 102 |
| **Tổng** | | **7.344** | **5.872** | **1.472** |

- **Phát triển (80%)**: chia 5 phần để kiểm định chéo; mọi lựa chọn mô hình, nhiệt độ hiệu chỉnh và ngưỡng tin
  cậy chỉ dùng phần này.
- **Kiểm thử (20%)**: chỉ chạm tới một lần, sau khi mọi lựa chọn đã chốt.
- Ảnh gần trùng luôn nằm cùng một phía; phép chia làm riêng cho từng nguồn nên thêm nguồn mới không làm đổi
  phép chia của nguồn cũ.

## Giới hạn của dữ liệu

- Trừ thán thư, mỗi lớp chỉ đến từ **một nguồn**: mô hình có thể học kiểu ảnh của nguồn thay vì triệu chứng.
  Dự án đo rủi ro này riêng (kiểm thử chéo nguồn trên lớp thán thư).
- Nhãn `canker` và `stem_blight` của bộ Vĩnh Long không kèm tác nhân gây bệnh; dự án đặt tên theo đúng triệu
  chứng nhìn thấy trong ảnh và ghi rõ "chưa nêu trong bộ dữ liệu".
- Ảnh lớp bọ trĩ phần lớn là ảnh cận cảnh côn trùng, không phải triệu chứng trên lá.
- Không có lớp "không phải sầu riêng". Ngưỡng tin cậy một mình không chặn được ảnh lạ, nên từ bản 3.1 có một bước
  riêng nhận ra ảnh không có cây. Nguồn ảnh của bước này nằm trong
  [báo cáo ngoài phòng thí nghiệm](../reports/ngoai-phong-thi-nghiem.md#5-nguồn-ảnh).
