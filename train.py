
from ultralytics import YOLO

# Load mô hình YOLO11 Nano pretrained
model = YOLO("yolo11n.pt")

# Huấn luyện trên dataset Roboflow Version 3
model.train(
    data=r"C:\TTNT\Traffic-Detection.v3i.yolov8\data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    workers=0,
    device="cpu",
    project=r"C:\TTNT\Traffic-Detection-Code\runs\detect",
    name="train_yolo11n_roboflow_v3",
    patience=30,
    plots=True,
    seed=0
)
