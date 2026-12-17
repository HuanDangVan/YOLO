
import cv2
import time
from ultralytics import YOLO
from collections import defaultdict

# ==============================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ==============================

MODEL_PATH = r"C:\TTNT\Traffic-Detection-Code\runs\detect\train_yolo11n_roboflow_v3\weights\best.pt"

VIDEO_PATH = r"C:\TTNT\Traffic-Detection-Code\Video giao thông\2165-155327596.mp4"

OUTPUT_PATH = r"C:\TTNT\Traffic-Detection-Code\runs\detect\count_video_v3.mp4"

# Vị trí đường đếm ngang
LINE_Y = 500

CONFIDENCE = 0.25

# ==============================
# 2. TẢI MÔ HÌNH
# ==============================

print("Dang tai mo hinh YOLO11n V3...")

model = YOLO(MODEL_PATH)

print("Da tai mo hinh thanh cong!")

# ==============================
# 3. MỞ VIDEO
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
# 4. KHAI BÁO BỘ ĐẾM
# ==============================

vehicle_counts = defaultdict(int)

previous_positions = {}

counted_ids = set()

frame_count = 0

start_time = time.time()

# ==============================
# 5. XỬ LÝ VIDEO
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

    # Vẽ bounding box và ID
    annotated_frame = result.plot()

    # Kiểm tra ID tracking
    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.int().cpu().tolist()
        class_ids = result.boxes.cls.int().cpu().tolist()

        for box, track_id, class_id in zip(
            boxes, track_ids, class_ids
        ):

            x1, y1, x2, y2 = box

            # Tâm phương tiện
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            class_name = model.names[class_id]

            # Kiểm tra phương tiện đi qua vạch từ trên xuống
            if track_id in previous_positions:

                previous_y = previous_positions[track_id]

                if (
                    previous_y < LINE_Y
                    and center_y >= LINE_Y
                    and track_id not in counted_ids
                ):

                    vehicle_counts[class_name] += 1
                    counted_ids.add(track_id)

                    print(
                        f"Da dem: ID {track_id} - {class_name}"
                    )

            previous_positions[track_id] = center_y

            # Vẽ tâm đối tượng
            cv2.circle(
                annotated_frame,
                (center_x, center_y),
                4,
                (0, 255, 255),
                -1
            )

    # ==============================
    # 6. VẼ ĐƯỜNG ĐẾM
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
    # 7. HIỂN THỊ THỐNG KÊ
    # ==============================

    total_count = sum(vehicle_counts.values())

    elapsed = time.time() - start_time

    current_fps = frame_count / elapsed if elapsed > 0 else 0

    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (350, 230),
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
        f"Total: {total_count} | FPS: {current_fps:.2f}",
        (20, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    # Lưu frame
    out.write(annotated_frame)

    # Thông báo tiến độ
    if frame_count % 100 == 0:
        print(
            f"Da xu ly {frame_count}/{total_frames} frames"
        )

# ==============================
# 8. KẾT THÚC
# ==============================

cap.release()
out.release()

print("\n===== KET QUA DEM PHUONG TIEN =====")

for name in ["Car", "Motorcycle", "Bus", "Truck", "Ambulance"]:
    print(f"{name}: {vehicle_counts[name]}")

print(f"Tong so phuong tien: {sum(vehicle_counts.values())}")

print(f"FPS trung binh: {frame_count / (time.time() - start_time):.2f}")

print(f"Video ket qua: {OUTPUT_PATH}")

print("HOAN THANH!")
