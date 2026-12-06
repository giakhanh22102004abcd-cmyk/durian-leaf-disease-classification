<div align="center">

# Durian Leaf Disease Classification

**Phân loại bệnh lá sầu riêng bằng đặc trưng thủ công và học máy cổ điển, không cần GPU**

[Bài viết đầy đủ trên Notion](https://www.notion.so/42dadf769ce0812b96e7c41a2f222d75) · [Hồ sơ tác giả](https://github.com/giakhanh22102004abcd-cmyk) · Vai trò: **Trưởng nhóm**

| **0,82** | **0,83** | **0,83** | **~2.559** |
|:---:|:---:|:---:|:---:|
| F1-score | Precision | Recall | ảnh lá, 7 lớp |

</div>

> **Trạng thái:** mã nguồn đang được dọn để đưa lên kho này. README trình bày bài toán, phương pháp và kết quả của dự án.

## Tóm tắt

Dự án phân loại 7 lớp (6 loại bệnh và lá khỏe) trên khoảng 2.559 ảnh lá sầu riêng với một ràng buộc tự đặt: không dùng học sâu, chỉ dùng đặc trưng thủ công và học máy cổ điển. Mỗi ảnh được mô tả bằng đặc trưng kết cấu (LBP, GLCM/Haralick), hình dạng (HOG, ORB) và màu sắc, nén bằng PCA giữ 90% phương sai. Năm mô hình được so sánh trên cùng bộ đặc trưng; mô hình tốt nhất đạt F1 0,82.

## 1. Giới thiệu

**Bài toán.** Nhìn ảnh một chiếc lá sầu riêng, xác định lá khỏe hay đang mắc loại bệnh nào trong 6 loại, để nhà vườn phát hiện sớm và khoanh vùng xử lý.

**Mục tiêu.**

1. Thiết kế bộ đặc trưng thủ công mô tả kết cấu, hình dạng, màu sắc của vết bệnh.
2. Giảm chiều mà vẫn giữ phần lớn thông tin.
3. So sánh 5 mô hình học máy cổ điển trên cùng bộ đặc trưng.
4. Phân tích lớp nào hay bị nhầm.

## 2. Phương pháp và kiến trúc

Ảnh lá → Trích đặc trưng → Ghép vector → PCA 90% phương sai → 5 mô hình → Chọn theo F1 → Phân tích lỗi.

| Đặc trưng | Bắt được gì | Lý do chọn |
|---|---|---|
| LBP | Kết cấu bề mặt: đốm, vằn, vết khô | Bền với thay đổi độ sáng |
| GLCM / Haralick | Độ tương phản, độ đồng nhất vùng bệnh | Quan hệ giữa các điểm ảnh lân cận |
| HOG | Hình dạng, đường viền vết bệnh | Ổn định với nhiễu nhỏ |
| ORB | Điểm đặc trưng nổi bật | Ổn định khi lá xoay |
| Thống kê màu | Vàng, nâu, xám của lá bệnh | Dấu hiệu rõ nhất bằng mắt |

Mô hình so sánh: SVM, KNN, Random Forest, Logistic Regression (mốc), Gradient Boosted Trees. t-SNE dùng để quan sát độ tách lớp trước khi huấn luyện.

## 3. Kết quả

| Thước đo | Mô hình tốt nhất |
|---|---|
| F1-score | 0,82 |
| Precision | 0,83 |
| Recall | 0,83 |

## 4. Giới hạn và hướng tiếp theo

**Giới hạn.**

- Đặc trưng thủ công nhạy với ánh sáng và nền ảnh.
- Chưa so sánh trực tiếp với CNN trên cùng dữ liệu.

**Hướng tiếp theo.**

1. So sánh với CNN học chuyển giao trên cùng dữ liệu.
2. Thêm bước tách lá khỏi nền.
3. Kiểm thử trên ảnh chụp thực tế ngoài vườn.

## 5. Tài liệu tham khảo

1. Ojala T., Pietikäinen M., Mäenpää T. (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.* IEEE TPAMI.
2. Haralick R. M., Shanmugam K., Dinstein I. (1973). *Textural Features for Image Classification.* IEEE Trans. SMC.
3. Dalal N., Triggs B. (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR.
4. Rublee E. et al. (2011). *ORB: An Efficient Alternative to SIFT or SURF.* ICCV.
5. van der Maaten L., Hinton G. (2008). *Visualizing Data using t-SNE.* JMLR.
6. Cortes C., Vapnik V. (1995). *Support-Vector Networks.* Machine Learning.
7. Breiman L. (2001). *Random Forests.* Machine Learning.
8. Friedman J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics.
