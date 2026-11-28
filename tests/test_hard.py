"""Score the baseline O5 and the real-world layer on the nine hard charts (tests/make_hard_examples.py first).
O1/O2/OCR are stand-ins that replay the recorded boxes (with the injected O2 errors); O4 runs in rule mode.
A point counts as correct when its category (and series, if any) is right and its value is within 2% of the value
span of the chart.          python tests/make_hard_examples.py && python tests/test_hard.py
"""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chartreader import ChartReader  # noqa: E402
from chartreader.o4_text_roles import TextRoleAnalyzer  # noqa: E402


class FakeO1:
    def __init__(self, ct): self.ct = ct
    def predict(self, img): return {"chart_type": self.ct, "confidence": 0.95, "probabilities": {self.ct: 0.95}}


class FakeO2:
    def __init__(self, fx): self.fx = fx
    def predict(self, path):
        counts = {}
        for d in self.fx["detections"]:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
        return {"detections": self.fx["detections"], "counts": counts}


class FakeOCR:
    def __init__(self, fx): self.fx = fx
    def read(self, path): return [{"text": t["text"], "confidence": 0.98, "bbox": t["bbox"]} for t in self.fx["texts"]]
    def close(self): pass


def truth_points(tr):
    """-> {series: {category: value}}  (a category 'J#0' means: label 'J' at position 0, for repeated labels)"""
    if "series" in tr:
        return {s: {str(k): float(v) for k, v in d.items()} for s, d in tr["series"].items()}
    return {"*": {str(c): float(v) for c, v in zip(tr["categories"], tr["values"])}}


def pred_points(rows, key_cat, key_val, positional=False):
    out = {}
    for k, r in enumerate(rows):
        c, v = r.get(key_cat), r.get(key_val)
        if positional and c is not None:
            c = f"{c}#{k}"
        if c is None or v is None:
            continue
        out.setdefault(str(r.get("series", "*")), {})[str(c)] = float(v)
    return out


def score(T, P):
    vals = [v for d in T.values() for v in d.values()]
    span = max(vals) - min(min(vals), 0)
    n = sum(len(d) for d in T.values())
    ts, ps = list(T), list(P)
    best = (0, 0, [])
    # series names may differ: try every assignment of predicted series to true series, keep the best
    for perm in permutations(ps, min(len(ts), len(ps))) if ps else [()]:
        found = correct = 0; errs = []
        for t, p in zip(ts, perm):
            for c, v in T[t].items():
                if c in P[p]:
                    found += 1; e = abs(P[p][c] - v) / span; errs.append(e); correct += e <= 0.02
        if (correct, found) > best[:2]:
            best = (correct, found, errs)
    correct, found, errs = best
    return {"n": n, "found": found, "correct": correct, "median_err": float(np.median(errs)) if errs else None,
            "names_ok": sorted(ps) == sorted(ts) if len(ts) > 1 else None}


def main():
    fixtures = sorted((ROOT / "tests" / "hard_fixtures").glob("*.json"))
    assert fixtures, "run tests/make_hard_examples.py first"
    o4 = TextRoleAnalyzer(None, "rules")
    tot = {"base": [0, 0], "rw": [0, 0]}
    print(f"{'chart':32s} {'points':>6s} | {'baseline O5: found / correct':30s} | {'real-world layer: found / correct':34s} | notes")
    for f in fixtures:
        fx = json.load(open(f))
        reader = ChartReader(o1=FakeO1(fx["chart_type"]), o2=FakeO2(fx), ocr=FakeOCR(fx), o4=o4, verbose=False)
        R = reader.run(ROOT / "tests" / "hard_examples" / f"{f.stem}.png", out_dir=ROOT / "results" / "hard_test" / f.stem)
        T = truth_points(fx["truth"])
        b = R["objectives"]["O5_data_extraction"]; rw = R["objectives"].get("O5_realworld", {})
        bct = b.get("chart_type")
        if bct == "dot":
            Pb = {}
        elif bct == "scatter":
            Pb = {}
        else:
            Pb = pred_points([{**r, "series": "*"} if "series" not in r or len(T) == 1 else {**r, "series": str(r["series"])}
                              for r in b.get("data") or []], "category", "value")
        mode = rw.get("mode")
        ck, vk = {"line": ("x", "y"), "dot_count": ("category", "count")}.get(mode, ("category", "value"))
        positional = any("#" in c for d in T.values() for c in d)
        Pr = pred_points([{**r, "series": r.get("series", "*")} if len(T) > 1 else {**r, "series": "*"} for r in rw.get("rows") or []], ck, vk, positional)
        sb, sr = score(T, Pb), score(T, Pr)
        for k, s in (("base", sb), ("rw", sr)):
            tot[k][0] += s["found"]; tot[k][1] += s["correct"]
        fmt = lambda s: f"{s['found']:3d} / {s['correct']:3d}" + (f"  (median err {s['median_err']:.2%})" if s["median_err"] is not None else "")
        nm = "" if sr["names_ok"] is None else ("series names right" if sr["names_ok"] else f"series names: {sorted(Pr)}")
        print(f"{f.stem:32s} {sb['n']:6d} | {b.get('status', '')[:14]:14s} {fmt(sb):15s} | {rw.get('status', '')[:8]:8s} {fmt(sr):25s} | {nm}")
        for n_ in rw.get("notes", []):
            print(f"{'':42s}- {n_}")
    n = sum(sum(len(d) for d in truth_points(json.load(open(f))["truth"]).values()) for f in fixtures)
    print(f"\nALL {n} points | baseline: found {tot['base'][0]}, correct {tot['base'][1]} ({tot['base'][1] / n:.0%}) | "
          f"real-world layer: found {tot['rw'][0]}, correct {tot['rw'][1]} ({tot['rw'][1] / n:.0%})")
    return tot, n


if __name__ == "__main__":
    main()
