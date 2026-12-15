from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
CUSTOM_WEIGHTS = BASE_DIR / "models" / "best.pt"
ROOT_WEIGHTS = BASE_DIR / "best.pt"

ENV_RELEVANT_COCO_CLASSES = {
    "bottle",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "orange",
    "backpack",
    "handbag",
    "suitcase",
    "umbrella",
    "cell phone",
    "book",
}


class EcoDetector:
    def __init__(self):
        self.using_custom = False
        if CUSTOM_WEIGHTS.exists():
            self.model = YOLO(str(CUSTOM_WEIGHTS))
            self.using_custom = True
        elif ROOT_WEIGHTS.exists():
            self.model = YOLO(str(ROOT_WEIGHTS))
            self.using_custom = True
        else:
            try:
                self.model = YOLO("yolo26n.pt")
            except Exception:
                self.model = YOLO("yolov8n.pt")

    def analyze_frame(self, frame_bgr, conf=0.35, alert_threshold=3):
        results = self.model.predict(source=frame_bgr, conf=conf, verbose=False)
        result = results[0]
        names = result.names

        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                label = names.get(cls_id, str(cls_id))
                score = round(float(box.conf[0].item()), 3)

                if not self.using_custom and label not in ENV_RELEVANT_COCO_CLASSES:
                    continue

                x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "label": label,
                        "confidence": score,
                        "bbox": f"({x1}, {y1}, {x2}, {y2})",
                    }
                )

        annotated = result.plot()
        alert_triggered = len(detections) >= alert_threshold
        return annotated, detections, alert_triggered