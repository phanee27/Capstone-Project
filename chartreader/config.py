"""Configuration and device selection."""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "models": {"o1": "models/best_adamw.pth", "o2": "models/best.pt", "o4": "models/o4_predictor_models.joblib"},
    "device": "auto",
    "o2": {"conf": 0.25, "iou": 0.7, "imgsz": 640},
    "ocr": {"max_side": 1600, "mode": "subprocess", "reread_vertical_text": True},
    "o4": {"mode": "learned"},
    "o5": {"variant": "C2", "tol_px": 5.0, "realworld": True, "final": "realworld"},
    "warnings": {"o1_min_confidence": 0.6, "o5_min_confidence": 0.5},
    "output_dir": "results",
    "accessibility": {"audio": True, "voice": None, "rate": 175},
}


def load_config(path=None):
    cfg = json.loads(json.dumps(DEFAULTS))
    path = Path(path) if path else PROJECT_ROOT / "config.json"
    if path.is_file():
        user = json.load(open(path))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    for k, v in cfg["models"].items():
        p = Path(v)
        cfg["models"][k] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    out = Path(cfg["output_dir"])
    cfg["output_dir"] = str(out if out.is_absolute() else PROJECT_ROOT / out)
    return cfg


def pick_device(pref="auto"):
    """'mps' on Apple Silicon (M1-M4), 'cuda' on NVIDIA, else 'cpu'."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if pref and pref != "auto":
        return pref
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
