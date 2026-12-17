import cv2
import time
from ultralytics import YOLO
from collections import defaultdict, Counter
# ==============================
# 1. KHAI BAO DUONG DAN
# ==============================
MODEL_PATH = r"C:\TTNT\Traffic-Detection-Code\runs\detect\train_yolo11n_roboflow_v3\weights\best.pt"
VIDEO_PATH = r"C:\TTNT\Traffic-Detection-Code\Video giao thông\5638-183850414.mp4"
# Luu thanh video moi, khong ghi de ket qua cu
OUTPUT_PATH = r"C:\TTNT\Traffic-Detection-Code\runs\detect\video_test3.mp4"
# Vi tri duong dem ngang
LINE_Y = 450
CONFIDENCE = 0.15
# ==============================
# 2. TAI MO HINH
# ==============================
print("Dang tai mo hinh YOLO11n V3...")
model = YOLO(MODEL_PATH)
print("Da tai mo hinh thanh cong!")
# ==============================
# 3. MO VIDEO
# ==============================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError("Khong mo duoc video!")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_video = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps_video,
    (width, height)
)
if not out.isOpened():
    raise RuntimeError("Khong tao duoc video dau ra!")
# ==============================
# 4. KHAI BAO BO DEM
# ==============================
vehicle_counts = defaultdict(int)
# Luu vi tri truoc do cua tung ID
previous_positions = {}
# Luu ID da duoc dem
counted_ids = set()
# Luu lich su nhan dien cua tung ID
class_votes = defaultdict(Counter)
frame_count = 0
start_time = time.time()
# ==============================
# 5. XU LY VIDEO
# ==============================
print("Bat dau nhan dien va dem phuong tien...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    # YOLO + ByteTrack
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONFIDENCE,
        verbose=False
    )
    result = results[0]
    # Ve bounding box va ID
    annotated_frame = result.plot()
    # Kiem tra ID tracking
    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.int().cpu().tolist()
        print(
    f"Frame {frame_count}: "
    f"So phuong tien dang tracking = {len(track_ids)}"
)
        class_ids = result.boxes.cls.int().cpu().tolist()
        for box, track_id, class_id in zip(
            boxes, track_ids, class_ids
        ):
            x1, y1, x2, y2 = box
            # Tinh tam phuong tien
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            class_name = model.names[class_id]
            # Ghi nhan loai phuong tien theo tung ID
            class_votes[track_id][class_name] += 1
            # ==============================
            # KIEM TRA PHUONG TIEN QUA VACH
            # ==============================
            if track_id in previous_positions:
                previous_y = previous_positions[track_id]
                # Kiem tra ca hai huong di chuyen
                crossed = (
                    previous_y < LINE_Y <= center_y
                    or previous_y > LINE_Y >= center_y
                )
                # Moi ID chi duoc dem mot lan
                if crossed and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    # Lay nhan xuat hien nhieu nhat cua ID
                    final_class = class_votes[track_id].most_common(1)[0][0]
                    vehicle_counts[final_class] += 1
                    print(
    f"Frame {frame_count}: "
    f"ID {track_id} - {class_name} DA QUA VACH"
)
            # Cap nhat vi tri hien tai
            previous_positions[track_id] = center_y

            # Ve tam phuong tien
            cv2.circle(
                annotated_frame,
                (center_x, center_y),
                4,
                (0, 255, 255),
                -1
            )
    # ==============================
    # 6. VE DUONG DEM
    # ==============================
    cv2.line(
        annotated_frame,
        (0, LINE_Y),
        (width, LINE_Y),
        (0, 0, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        "COUNTING LINE",
        (20, LINE_Y - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )
    # ==============================
    # 7. HIEN THI THONG KE
    # ==============================
    total_count = sum(vehicle_counts.values())
    elapsed = time.time() - start_time
    current_fps = (
        frame_count / elapsed if elapsed > 0 else 0
    )
    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (380, 265),
        (0, 0, 0),
        -1
    )
    cv2.putText(
        annotated_frame,
        "VEHICLE COUNTING",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        f"Car: {vehicle_counts['Car']}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        f"Motorcycle: {vehicle_counts['Motorcycle']}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        f"Bus: {vehicle_counts['Bus']}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        f"Truck: {vehicle_counts['Truck']}",
        (20, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        f"Ambulance: {vehicle_counts['Ambulance']}",
        (20, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )
    cv2.putText(
        annotated_frame,
        f"Total: {total_count} | FPS: {current_fps:.2f}",
        (20, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )
    # Luu frame
    out.write(annotated_frame)
    # Thong bao tien do
    if frame_count % 100 == 0:
        print(
            f"Da xu ly {frame_count}/{total_frames} frames"
        )
# ==============================
# 8. KET THUC
# ==============================
cap.release()
out.release()
# Tinh thoi gian xu ly toan bo video
elapsed_total = time.time() - start_time
# Tinh FPS trung binh
average_fps = (
    frame_count / elapsed_total
    if elapsed_total > 0 else 0
)
print("\n===== KET QUA THUC NGHIEM =====")
print(f"So khung hinh video: {total_frames}")
print(f"So khung hinh da xu ly: {frame_count}")
print(f"Thoi gian xu ly: {elapsed_total:.2f} giay")
print(f"FPS trung binh: {average_fps:.2f} FPS")
print("Thiet bi xu ly: CPU")
print("\n===== KET QUA DEM PHUONG TIEN =====")
for name in [
    "Car",
    "Motorcycle",
    "Bus",
    "Truck",
    "Ambulance"
]:
    print(f"{name}: {vehicle_counts[name]}")
print(f"Tong so phuong tien: {sum(vehicle_counts.values())}")
print(f"\nVideo ket qua: {OUTPUT_PATH}")
print("HOAN THANH!")
