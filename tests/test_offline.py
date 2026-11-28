"""Offline test of the whole pipeline WITHOUT the trained models: O1/O2/OCR are replaced by stand-ins that replay the
recorded boxes of tests/fixtures/*.json; the real O4 (rule mode) and the real O5 run on top.
It checks that every objective produces output, the files are written, and the values come out right.
    python tests/make_examples.py && python tests/test_offline.py"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chartreader import ChartReader  # noqa: E402
from chartreader.o4_text_roles import TextRoleAnalyzer  # noqa: E402


class FakeO1:
    def __init__(self, ct): self.ct = ct
    def predict(self, img): return {"chart_type": self.ct, "confidence": 0.97, "probabilities": {self.ct: 0.97}}


class FakeO2:
    def __init__(self, fx): self.fx = fx
    def predict(self, path):
        dets = [{"class": "text", "confidence": 0.9, "bbox": t["bbox"]} for t in self.fx["texts"]]
        el = self.fx["elements"]
        if self.fx["chart_type"] == "line":
            c = np.array([e["center"] for e in el])
            dets.append({"class": "line", "confidence": 0.9, "bbox": [c[:, 0].min() - 3, c[:, 1].min() - 3, c[:, 0].max() + 3, c[:, 1].max() + 3]})
        else:
            dets += [{"class": e["class"], "confidence": 0.9, "bbox": e["bbox"]} for e in el]
        counts = {}
        for d in dets:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
        return {"detections": dets, "counts": counts}


class FakeOCR:
    def __init__(self, fx): self.fx = fx
    def read(self, path): return [{"text": t["text"], "confidence": 0.99, "bbox": t["bbox"]} for t in self.fx["texts"]]
    def close(self): pass


def check(name, R, fx):
    ci, ct, tr = R["chart_information"], fx["chart_type"], fx["truth"]
    assert all("error" not in R["objectives"][k] for k in R["objectives"]), {k: v.get("error") for k, v in R["objectives"].items()}
    assert ci["extraction_status"] == "ok", ci["extraction_status"]
    if ct in ("vertical_bar", "horizontal_bar", "line"):
        key = "value" if ct != "line" else "y"; cat = "category" if ct != "line" else "x"
        got = {str(r[cat]): r[key] for r in ci["data"]}
        span = max(tr["values"]) - min(min(tr["values"]), 0)
        errs = [abs(got[c] - v) / span for c, v in zip(tr["categories"], tr["values"]) if c in got]
        found = len(errs) / len(tr["values"])
        print(f"   {name}: {found:.0%} of categories found, max error {max(errs):.2%} of the value range")
        assert found >= 0.9 and max(errs) < 0.03
    elif ct == "scatter":
        px = np.array([[r["x"], r["y"]] for r in ci["data"]]); tx = np.c_[tr["x"], tr["y"]]
        d = np.abs(px[:, None, :] - tx[None, :, :]) / np.ptp(tx, 0)
        err = d.max(2).min(1).max()
        print(f"   {name}: {len(px)} points, worst point error {err:.2%} of the axis range")
        assert len(px) == len(tx) and err < 0.03
    else:
        got = {r["category"]: r["count"] for r in ci["data"]}
        ok = [got.get(c) == n for c, n in zip(tr["categories"], tr["counts"])]
        print(f"   {name}: counts exact for {sum(ok)}/{len(ok)} categories")
        assert all(ok)
    for k in ("json", "chart_information", "csv", "report", "annotated", "reconstructed"):
        assert Path(R["output_files"][k]).is_file(), k


def main():
    fixtures = sorted((ROOT / "tests" / "fixtures").glob("*.json"))
    assert fixtures, "run tests/make_examples.py first"
    o4 = TextRoleAnalyzer(None, "rules")
    for f in fixtures:
        fx = json.load(open(f))
        reader = ChartReader(o1=FakeO1(fx["chart_type"]), o2=FakeO2(fx), ocr=FakeOCR(fx), o4=o4, verbose=False)
        R = reader.run(ROOT / "examples" / f"{f.stem}.png", out_dir=ROOT / "results" / "offline_test" / f.stem)
        print(f"{f.stem}: {R['chart_information']['summary']}")
        check(f.stem, R, fx)
    print("\nOFFLINE TEST PASSED")


if __name__ == "__main__":
    main()
