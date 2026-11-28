"""O4 - text roles and axes. Wraps o4_inference.py (unchanged) and the trained o4_predictor_models.joblib."""
from pathlib import Path

from . import o4_inference as O4I


class TextRoleAnalyzer:
    def __init__(self, models_path=None, mode="learned"):
        self.mode, self.note = mode, ""
        if mode == "learned" and models_path and Path(models_path).is_file():
            self.pred = O4I.load_o4(str(models_path))
        else:
            if mode == "learned":
                self.note = f"O4 models not found at {models_path}: using the rule-based O4."
            self.mode = "rules"
            self.pred = O4I.O4Predictor(*([None] * 10))

    def predict(self, ocr_items, chart_type=None, image_id="image"):
        out, _ = self.pred.predict(ocr_items, chart_type=chart_type, mode=self.mode, image_id=image_id)
        out["o4_mode"] = self.mode
        return out
