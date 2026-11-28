"""ChartReader: O1 -> O2 -> O3 -> O4 -> O5 on one image, with outputs for every objective and the final chart information.

    from chartreader import ChartReader
    reader = ChartReader()                      # uses config.json and the files in models/
    result = reader.run("my_chart.png")         # dict; also writes results/my_chart/...
    print(result["chart_information"]["summary"])
"""
import json
import time
import traceback
from pathlib import Path

import numpy as np

from .config import load_config, pick_device
from . import o5_extractor as X
from .elements import o4_to_ticks, o2_to_elements
from . import report, visualize, realworld, accessible
from .image_input import PreparedImage

CHART_TYPES = list(X.CHART_TYPES)
APP_VERSION = "1.3.1"                                # single source: chartreader.__version__ and app.py read this


def _o5_cfg(variant, tol):
    base = {"C2": dict(rule="pixel", robust=False, log_min_ratio=1.0),
            "C3": dict(rule="pixel", robust=True, log_min_ratio=10.0)}.get(variant, dict(rule="pixel", robust=False, log_min_ratio=1.0))
    return {**X.DEFAULT_CFG, **base, "tol_px": float(tol), "parser": "new", "bar_rule": "far"}


def accessible_audio(text, path, cfg=None):
    """Read the description aloud into a .wav file with the voice built into macOS ('say' + 'afconvert').
    Returns the file path, or None when those tools are not there (Linux, Windows) or fail."""
    import shutil
    import subprocess
    cfg = cfg or {}
    if not (shutil.which("say") and shutil.which("afconvert")):
        return None
    aiff = Path(path).with_suffix(".aiff")
    try:
        cmd = ["say", "-o", str(aiff), "-r", str(int(cfg.get("rate", 175)))]
        if cfg.get("voice"):
            cmd += ["-v", str(cfg["voice"])]
        subprocess.run(cmd + [text], check=True, timeout=120, capture_output=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(aiff), str(path)], check=True, timeout=60, capture_output=True)
        aiff.unlink(missing_ok=True)
        return str(path)
    except Exception:
        return None


class ChartReader:
    def __init__(self, config_path=None, o1=None, o2=None, ocr=None, o4=None, verbose=True):
        """Components load on first use. o1/o2/ocr/o4 can be passed in (e.g. for tests)."""
        self.cfg = load_config(config_path)
        self.device = None
        self._o1, self._o2, self._ocr, self._o4 = o1, o2, ocr, o4
        self._errors = {}
        self.verbose = verbose

    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ------------------------------------------------------------------ lazy components
    def _dev(self):
        if self.device is None:
            self.device = pick_device(self.cfg["device"])
            self._log("device:", self.device)
        return self.device

    def get_o1(self):
        if self._o1 is None and "o1" not in self._errors:
            try:
                from .o1_classifier import ChartTypeClassifier
                self._o1 = ChartTypeClassifier(self.cfg["models"]["o1"], self._dev())
                self._log("O1 loaded; classes:", self._o1.classes)
            except Exception as e:
                self._errors["o1"] = repr(e)
        return self._o1

    def get_o2(self):
        if self._o2 is None and "o2" not in self._errors:
            try:
                from .o2_detector import ComponentDetector
                c = self.cfg["o2"]
                self._o2 = ComponentDetector(self.cfg["models"]["o2"], self._dev(), c["conf"], c["iou"], c["imgsz"])
                self._log("O2 loaded")
            except Exception as e:
                self._errors["o2"] = repr(e)
        return self._o2

    def get_ocr(self):
        if self._ocr is None and "ocr" not in self._errors:
            try:
                from .o3_ocr import OCREngine
                self._ocr = OCREngine(self.cfg["ocr"]["max_side"], self.cfg["ocr"]["mode"],
                                      reread_vertical=self.cfg["ocr"].get("reread_vertical_text", True))
            except Exception as e:
                self._errors["ocr"] = repr(e)
        return self._ocr

    def get_o4(self):
        if self._o4 is None and "o4" not in self._errors:
            try:
                from .o4_text_roles import TextRoleAnalyzer
                self._o4 = TextRoleAnalyzer(self.cfg["models"]["o4"], self.cfg["o4"]["mode"])
                if self._o4.note:
                    self._log(self._o4.note)
            except Exception as e:
                self._errors["o4"] = repr(e)
        return self._o4

    def close(self):
        if self._ocr is not None and hasattr(self._ocr, "close"):
            self._ocr.close()

    # ------------------------------------------------------------------ one image
    def run(self, image_path, chart_type=None, out_dir=None, save=True):
        """chart_type: None = use O1; or one of vertical_bar, horizontal_bar, line, scatter, dot to override O1."""
        image_path = Path(image_path)
        prep = PreparedImage(image_path)          # upright, transparency on white; O2/O3 read prep.path (same pixels)
        img = prep.img
        rgb = np.asarray(img)
        R = {"image": image_path.name, "image_size": list(img.size), "objectives": {}, "timing_seconds": {}, "warnings": [],
             "_image_path": str(image_path), "app_version": APP_VERSION}
        if prep.notes:
            R["input_preparation"] = prep.notes
        T = R["timing_seconds"]
        W = self.cfg["warnings"]

        def stage(name, fn):
            t0 = time.perf_counter()
            try:
                out = fn()
            except Exception as e:
                out = {"error": repr(e)[:400]}
                self._log(f"{name} failed:", repr(e)[:200])
                if self.verbose:
                    traceback.print_exc()
            T[name] = round(time.perf_counter() - t0, 3)
            R["objectives"][name] = out
            return out

        # ---------------- O1 chart type
        def do_o1():
            m = self.get_o1()
            pred = m.predict(img) if m is not None else None
            if chart_type:
                return {"chart_type": chart_type, "source": "set by user", "model_prediction": pred}
            if pred is None:
                raise RuntimeError(f"O1 model unavailable ({self._errors.get('o1')}); pass a chart type to continue.")
            return {**pred, "source": "O1 model"}
        o1 = stage("O1_chart_type", do_o1)
        ct = o1.get("chart_type")
        if ct and o1.get("source") == "O1 model":
            if o1.get("confidence", 1) < W["o1_min_confidence"]:
                R["warnings"].append(f"O1 is unsure of the chart type ({o1['confidence']:.2f}); you can set it by hand.")
            if ct == "horizontal_bar":
                R["warnings"].append("O1 had low horizontal_bar precision on real charts (3.17% on Benetech); check the chart type.")

        # ---------------- O2 components
        def do_o2():
            m = self.get_o2()
            if m is None:
                raise RuntimeError(f"O2 model unavailable: {self._errors.get('o2')}")
            return m.predict(prep.path)

        # ---------------- O3 OCR
        def do_o3():
            m = self.get_ocr()
            if m is None:
                raise RuntimeError(f"OCR unavailable: {self._errors.get('ocr')}")
            items = m.read(prep.path)
            return {"engine": "PaddleOCR", "n_text": len(items), "items": items}
        try:
            o2 = stage("O2_components", do_o2)
            o3 = stage("O3_ocr", do_o3)
        finally:
            prep.close()                           # the temporary copy (if any) is only needed by O2 and O3

        # ---------------- O4 text roles and axes
        def do_o4():
            m = self.get_o4()
            if m is None:
                raise RuntimeError(f"O4 unavailable: {self._errors.get('o4')}")
            return m.predict(o3.get("items", []), chart_type=ct, image_id=image_path.stem)
        o4 = stage("O4_text_roles", do_o4)

        # ---------------- O5 calibration and data extraction
        def do_o5():
            if not ct:
                raise RuntimeError("no chart type")
            ticks = o4_to_ticks(o4) if "error" not in o4 else {}
            elements, note = o2_to_elements(ct, o2, ticks, rgb) if "error" not in o2 else ({}, "no O2 output")
            cfg = _o5_cfg(self.cfg["o5"]["variant"], self.cfg["o5"]["tol_px"])
            titles = {"chart": o4.get("chart_title"), "x": (o4.get("axis_titles") or {}).get("horizontal_axis"),
                      "y": (o4.get("axis_titles") or {}).get("vertical_axis")}
            res = X.extract_chart(ct, ticks, elements, cfg, titles=titles)
            js = X.to_json(res, image_id=image_path.stem,
                           extra={"o5_config": f"{self.cfg['o5']['variant']} at {self.cfg['o5']['tol_px']} px", "element_note": note})
            js["_elements"] = {k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in elements.items()}
            return js
        o5 = stage("O5_data_extraction", do_o5)

        # ---------------- O5 real-world layer (v1.1): tick selection, plot area, printed values, multi-series, variants
        rw = {}
        if self.cfg["o5"].get("realworld", True):
            def do_rw():
                if not ct:
                    raise RuntimeError("no chart type")
                g = lambda d: d if isinstance(d, dict) and "error" not in d else {}
                return realworld.extract(ct, g(o1), g(o2), g(o3), g(o4), rgb, {"tol_px": self.cfg["o5"]["tol_px"]})
            rw = stage("O5_realworld", do_rw)

        # ---------------- which O5 result is reported
        want = self.cfg["o5"].get("final", "realworld")
        rw_ok = rw.get("status") in ("ok", "no_axes:printed_values", "relative_only") and rw.get("rows")
        if want == "realworld" and rw_ok and not (rw.get("status") != "ok" and o5.get("status") == "ok"):
            R["final_source"] = "real-world layer"
            R["warnings"] += rw.get("warnings", [])
            if rw.get("status") == "relative_only":
                R["warnings"].append("No value axis could be read: only the bars' lengths relative to the longest bar are given.")
            elif rw.get("status") != "ok":
                R["warnings"].append("No chart values could be read; only the numbers printed on the image are listed.")
            elif rw.get("confidence") is not None and rw["confidence"] < W["o5_min_confidence"]:
                R["warnings"].append(f"Low O5 confidence ({rw['confidence']:.2f}); check the values against the image.")
            if rw.get("mode") == "line":
                R["warnings"].append("Line values are read by tracing the line's pixels (exploratory method).")
        else:
            R["final_source"] = "baseline O5"
            if o5.get("element_note") and "exploratory" in o5["element_note"]:
                R["warnings"].append("Line values are read by tracing the line's pixels (exploratory method).")
            if o5.get("status") and o5["status"] != "ok":
                R["warnings"].append(f"O5 could not extract reliable values: {o5['status']}.")
            elif o5.get("confidence") is not None and o5["confidence"] < W["o5_min_confidence"]:
                R["warnings"].append(f"Low O5 confidence ({o5['confidence']:.2f}); check the values against the image.")

        R["chart_information"] = report.build_chart_information(R)
        try:                                         # plain-language description for screen readers
            R["chart_information"]["accessible_text"] = accessible.describe(R["chart_information"])
        except Exception as e:
            R["chart_information"]["accessible_text"] = {"short": R["chart_information"].get("summary") or "", "full": "",
                                                         "error": repr(e)}
        if save:
            # 'chart.png' and 'chart.jpg' must not share a folder (one result would overwrite the other)
            sfx = image_path.suffix.lower().lstrip(".")
            out = Path(out_dir) if out_dir else Path(self.cfg["output_dir"]) / (f"{image_path.stem}_{sfx}" if sfx else image_path.stem)
            out.mkdir(parents=True, exist_ok=True)
            R["output_files"] = self.save(R, img, out)
        return R

    def save(self, R, img, out):
        files = {}
        try:                                         # keep a copy of the input: replay.py can re-run O5 without O1-O3
            src = Path(R.get("_image_path", ""))
            for old_copy in out.glob("input.*"):          # only the app's own earlier copies
                old_copy.unlink()
            if src.is_file():
                (out / f"input{src.suffix.lower() or '.png'}").write_bytes(src.read_bytes())
        except Exception as e:
            self._log("could not copy the input image:", repr(e))
        clean = json.loads(json.dumps(R, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        clean.pop("_image_path", None)
        for k in ("O5_data_extraction",):
            clean["objectives"].get(k, {}).pop("_elements", None)
        (out / "result.json").write_text(json.dumps(clean, indent=1, ensure_ascii=False)); files["json"] = str(out / "result.json")
        (out / "chart_information.json").write_text(json.dumps(clean["chart_information"], indent=1, ensure_ascii=False))
        files["chart_information"] = str(out / "chart_information.json")
        csv = report.data_csv(R)
        if csv:
            (out / "data.csv").write_text(csv); files["csv"] = str(out / "data.csv")
        (out / "report.md").write_text(report.to_markdown(R)); files["report"] = str(out / "report.md")
        acc = (R["chart_information"].get("accessible_text") or {}).get("full")
        if acc:
            (out / "accessible_summary.txt").write_text(acc + "\n"); files["accessible_text"] = str(out / "accessible_summary.txt")
            if self.cfg.get("accessibility", {}).get("audio", True):
                wav = accessible_audio(acc, out / "accessible_summary.wav", self.cfg.get("accessibility", {}))
                if wav:
                    files["accessible_audio"] = wav
        try:
            visualize.annotate(img, R).save(out / "annotated.png"); files["annotated"] = str(out / "annotated.png")
        except Exception as e:
            self._log("annotation image failed:", repr(e))
        try:
            if visualize.reconstruct(R, out / "reconstructed.png"):
                files["reconstructed"] = str(out / "reconstructed.png")
        except Exception as e:
            self._log("reconstructed chart failed:", repr(e))
        return files
