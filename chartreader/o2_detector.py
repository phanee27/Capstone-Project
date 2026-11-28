"""O2 - chart component detection (YOLO11n trained in the O2 notebook; classes bar, line, data_point, text)."""
from pathlib import Path


class ComponentDetector:
    def __init__(self, weights, device="cpu", conf=0.25, iou=0.7, imgsz=640):
        from ultralytics import YOLO
        if not Path(weights).is_file():
            raise FileNotFoundError(f"O2 weights not found: {weights}")
        self.model = YOLO(str(weights))
        names = self.model.names
        self.names = {int(k): v for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
        if not {"bar", "line", "data_point", "text"} <= set(self.names.values()):
            raise ValueError(f"These weights are not the O2 detector (classes {self.names}).")
        self.device = 0 if device == "cuda" else device
        self.conf, self.iou, self.imgsz = conf, iou, imgsz

    def predict(self, image_path):
        r = self.model.predict(source=str(image_path), imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               device=self.device, verbose=False)[0]
        dets = []
        if r.boxes is not None:
            for xyxy, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                dets.append({"class": self.names[int(c)], "confidence": round(float(cf), 4),
                             "bbox": [round(float(v), 2) for v in xyxy]})
        counts = {}
        for d in dets:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
        return {"detections": dets, "counts": counts}
