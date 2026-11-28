"""Check that Python, the libraries and the three model files are ready.  Run:  python check_setup.py"""
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chartreader.config import load_config, pick_device  # noqa: E402

ok = True
def line(status, msg):
    global ok
    ok &= status != "FAIL"
    print(f"[{status:4s}] {msg}")


print("Python", sys.version.split()[0], "|", platform.platform())
if sys.version_info < (3, 10):
    line("FAIL", "Python 3.10+ needed (3.12 recommended)")
for mod, why in [("numpy", ""), ("pandas", ""), ("scipy", "O5 matching"), ("PIL", "images"), ("matplotlib", "redrawn chart"),
                 ("sklearn", "O4 models"), ("joblib", "O4 models"), ("torch", "O1"), ("torchvision", "O1"), ("ultralytics", "O2"),
                 ("paddle", "O3"), ("paddleocr", "O3"), ("gradio", "web app (optional)")]:
    try:
        m = importlib.import_module(mod)
        line("OK", f"{mod} {getattr(m, '__version__', '')}")
    except Exception as e:
        line("WARN" if mod == "gradio" else "FAIL", f"{mod} missing ({why}): {repr(e)[:120]}")
try:
    import sklearn
    if sklearn.__version__ != "1.6.1":
        line("WARN", f"scikit-learn {sklearn.__version__}: the O4 models were trained with 1.6.1 (pip install scikit-learn==1.6.1)")
except Exception:
    pass
print("device:", pick_device())
cfg = load_config()
for k, name in [("o1", "O1 best_adamw.pth"), ("o2", "O2 best.pt"), ("o4", "O4 o4_predictor_models.joblib")]:
    p = Path(cfg["models"][k])
    line("OK" if p.is_file() else ("WARN" if k == "o4" else "FAIL"),
         f"{name}: {p}" + ("" if p.is_file() else "  <- missing (see models/README.md)"))
p = Path(cfg["models"]["o1"])
try:
    if p.is_file():
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        print("       O1 class order in checkpoint:", ck.get("class_names") if isinstance(ck, dict) else "n/a")
except Exception as e:
    line("WARN", f"could not read the O1 checkpoint: {e!r}")
try:
    from chartreader.o4_text_roles import TextRoleAnalyzer
    a = TextRoleAnalyzer(cfg["models"]["o4"], "learned")
    line("OK" if a.mode == "learned" else "WARN", f"O4 loads in {a.mode} mode {a.note}")
except Exception as e:
    line("FAIL", f"O4 models do not load: {e!r}")
try:
    from chartreader import realworld
    line("OK", f"O5 real-world layer {realworld.__version__} (config o5.realworld = {cfg['o5'].get('realworld', True)}, reported: {cfg['o5'].get('final', 'realworld')})")
except Exception as e:
    line("FAIL", f"O5 real-world layer does not import: {e!r}")
print("\nAll set." if ok else "\nFix the FAIL lines above (see README.md, 'Setup').")
