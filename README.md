# PHÁT HIỆN VÀ ĐẾM ĐỐI TƯỢNG THEO THỜI GIAN THỰC BẰNG YOLO
## 1. Giới thiệu
Dự án xây dựng hệ thống phát hiện, theo dõi và đếm đối tượng theo thời gian thực bằng mô hình YOLO11n kết hợp thuật toán ByteTrack.
Trong phạm vi đề tài, hệ thống tập trung phát hiện, phân loại và đếm 5 loại phương tiện giao thông:
- Ambulance (Xe cứu thương)
- Bus (Xe buýt)
- Car (Ô tô)
- Motorcycle (Xe máy)
- Truck (Xe tải)
## 2. Công nghệ sử dụng
- Python 3.12
- YOLO11n
- Ultralytics
- PyTorch
- OpenCV
- ByteTrack
- Roboflow
## 3. Cấu trúc dự án
```text
Traffic-Detection-Code/
│
├── train.py
├── count_vehicles.py
├── count_vehicles_v2.py
├── requirements.txt
├── .gitignore
└── README.md
```
## 4. Chức năng chính
- Huấn luyện mô hình YOLO11n trên bộ dữ liệu phương tiện giao thông.
- Phát hiện và phân loại phương tiện trong video.
- Theo dõi phương tiện bằng ByteTrack.
- Gán ID cho từng phương tiện.
- Đếm phương tiện khi đi qua đường đếm.
- Thống kê số lượng phương tiện theo từng loại.
- Hiển thị kết quả và tốc độ xử lý FPS.
## 5. Cài đặt và sử dụng
### Bước 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```
### Bước 2. Huấn luyện mô hình
```bash
python train.py
```
### Bước 3. Chạy chương trình đếm phương tiện
```bash
python count_vehicles_v2.py
```
Lưu ý: Cần chuẩn bị bộ dữ liệu, trọng số mô hình và video đầu vào theo đúng đường dẫn được khai báo trong mã nguồn.
## 6. Kết quả
Hệ thống xuất video kết quả có hiển thị:
- Khung giới hạn đối tượng phát hiện.
- Nhãn phân loại phương tiện.
- ID theo dõi của từng phương tiện.
- Đường đếm phương tiện.
- Số lượng phương tiện theo từng loại.
- Tốc độ xử lý FPS.
## 7. Tác giả
Nhóm sinh viên thực hiện: Đặng Văn Huấn, Đào Ngọc Chiến, Phùng Thanh Đạt, Nguyễn Đức Giang, Nguyễn Ngọc Hiến
Trường CNTT & TT - Đại học Công nghiệp Hà Nội (HaUI)