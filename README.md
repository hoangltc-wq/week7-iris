# Bài tập Week 7: Phân loại hoa Iris bằng k-NN và MLP

Họ tên: Cao Tiến Lâm Hoàng  MSSV: 26022853
Link GitHub: https://github.com/hoangltc-wq/week7-iris

## 1. Cách chạy
    pip install pandas scikit-learn
    python code/iris_knn_mlp.py

## 2. Phương pháp
Dữ liệu Iris: 150 mẫu, 4 đặc trưng, 3 loài. Chia train/test 70/30 (random_state=42, stratify).
k-NN dùng k=5. MLP có 2 lớp ẩn (16, 8), đầu vào được chuẩn hóa.

## 3. Kết quả
| Mô hình | Accuracy trên test | Kiểm tra chéo 5 phần |
|---|---|---|
| k-NN | 0,978 (44/45) | 0,973 ± 0,025 |
| MLP | 0,956 (43/45) | 0,967 ± 0,030 |

k-NN nhầm 1 mẫu virginica thành versicolor, MLP nhầm 2 mẫu.
Chênh lệch chỉ 1 mẫu nên chưa đủ kết luận k-NN tốt hơn. Với bộ dữ liệu nhỏ, mô hình đơn giản đã đủ tốt.

## 4. Câu hỏi thảo luận
**Khi nào nên dùng hệ chuyên gia thay vì học máy?**
Khi luật rõ ràng và ổn định, phạm vi hẹp, có ít dữ liệu và cần giải thích được vì sao ra kết luận.

**Vì sao học sâu cần nhiều dữ liệu và tính toán?**
Mạng có rất nhiều tham số và phải tự học đặc trưng, nên ít dữ liệu dễ quá khớp. Huấn luyện gồm rất nhiều phép nhân ma trận, cần GPU/TPU.

**Ba phương pháp khác nhau thế nào?**
Hệ chuyên gia dùng luật do con người viết. Học máy tự rút quy luật từ dữ liệu. Học sâu là một nhánh của học máy, dùng mạng nơ-ron nhiều lớp để tự học đặc trưng.
