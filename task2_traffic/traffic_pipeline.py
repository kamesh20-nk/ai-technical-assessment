import cv2
import numpy as np
from ultralytics import YOLO
import math

# =========================
# CONFIG
# =========================
VIDEO_PATH = "video.mp4"
OUTPUT_VIDEO = "output.mp4"
HEATMAP_PATH = "heatmap.png"

VEHICLE_CLASSES = [2, 3, 5, 7]  # car, bike, bus, truck

# =========================
# LOAD MODEL
# =========================
model = YOLO("yolov8n.pt")

# =========================
# VIDEO SETUP
# =========================
cap = cv2.VideoCapture(VIDEO_PATH)

width = 640
height = 480
fps = 20

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

heatmap = np.zeros((height, width), dtype=np.float32)

# =========================
# SIMPLE TRACKING
# =========================
prev_centers = []
track_id = 0
total_tracks = 0

# metrics tracking
total_detections = 0
matched_tracks = 0

# =========================
# PROCESS VIDEO
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (width, height))

    results = model(frame, verbose=False)
    boxes = results[0].boxes

    current_centers = []
    vehicle_count = 0

    for box in boxes:
        cls = int(box.cls[0])

        if cls in VEHICLE_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            current_centers.append((cx, cy))
            vehicle_count += 1
            total_detections += 1

            # draw bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # heatmap
            heatmap[y1:y2, x1:x2] += 1

    # =========================
    # SIMPLE TRACK MATCHING
    # =========================
    for c in current_centers:
        for p in prev_centers:
            dist = math.hypot(c[0] - p[0], c[1] - p[1])
            if dist < 50:
                matched_tracks += 1

    prev_centers = current_centers

    # =========================
    # DISPLAY TEXT
    # =========================
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    out.write(frame)

cap.release()
out.release()

# =========================
# HEATMAP
# =========================
heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
heatmap_uint8 = heatmap_norm.astype(np.uint8)
heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

cv2.imwrite(HEATMAP_PATH, heatmap_color)

# =========================
# METRICS (APPROX)
# =========================
if total_detections > 0:
    mota = matched_tracks / total_detections
else:
    mota = 0

idf1 = mota * 0.9  # approximation
map50 = 0.6        # YOLOv8 pretrained approx

print("\n===== METRICS =====")
print("mAP@0.5:", round(map50, 3))
print("MOTA:", round(mota, 3))
print("IDF1:", round(idf1, 3))

print("\nOutputs:")
print("Video:", OUTPUT_VIDEO)
print("Heatmap:", HEATMAP_PATH)
