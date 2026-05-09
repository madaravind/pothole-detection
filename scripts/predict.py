import cv2
import os
from ultralytics import YOLO

model = YOLO("../runs/detect/train-6/weights/best.pt")

source = "../videos/demo.mp4"
cap = cv2.VideoCapture(source)

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)
frame_area = width * height

output_dir = "../runs/detect/predict"
os.makedirs(output_dir, exist_ok=True)
out = cv2.VideoWriter(
    os.path.join(output_dir, "demo.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

def severity(box_area, frame_area):
    ratio = box_area / frame_area
    if ratio > 0.17:
        return "High",   (0, 0, 255)    # red
    elif ratio > 0.03:
        return "Medium", (255, 0, 0)    # blue
    else:
        return "Low",    (0, 255, 0)    # green

frame_num = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, verbose=False)
    boxes = results[0].boxes

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        area = (x2 - x1) * (y2 - y1)
        label, color = severity(area, frame_area)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{label} {conf:.0%}",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    cv2.imshow("Pothole Detection", frame)
    out.write(frame)
    frame_num += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Done — {frame_num} frames processed. Saved to {output_dir}/demo.mp4")
