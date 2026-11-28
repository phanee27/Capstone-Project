"""Turn O2 detections into O5 visual elements (bars / points); line values by pixel tracing."""
import numpy as np

AXN = {"horizontal": "horizontal_axis", "vertical": "vertical_axis"}


def o4_to_ticks(o4):
    """O4 output -> O5 ticks: {'horizontal': {'pos': [...], 'text': [...]}, 'vertical': {...}} (pixel positions along the axis)."""
    out = {}
    for ax, nm in AXN.items():
        tl = o4.get("axes", {}).get(nm, {}).get("tick_labels", [])
        if tl:
            out[ax] = {"pos": np.array([t["estimated_pixel"] for t in tl], float), "text": [str(t["text"]) for t in tl]}
    return out


def trace_line(img, boxes, xs):
    """Exploratory: y pixel of the plotted line at each x, searched inside the detected line box(es)."""
    ys = np.full(len(xs), np.nan)
    H, W = img.shape[:2]
    for bx in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in bx[:4]]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W - 1), min(y2, H - 1)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = img[y1:y2 + 1, x1:x2 + 1, :3].astype(np.float32)
        q = (crop // 16).reshape(-1, 3).astype(int)
        vals, cnts = np.unique(q, axis=0, return_counts=True)
        bg = vals[cnts.argmax()] * 16 + 8
        ink = np.sqrt(((crop - bg) ** 2).sum(-1)) > 60
        mx, mn = crop.max(-1), crop.min(-1)
        sat = (mx - mn) / np.maximum(mx, 1)
        cand = ink & (sat > 0.25) if (ink & (sat > 0.25)).sum() > 20 else ink
        if cand.sum() == 0:
            continue
        sv = sat[cand]
        core = cand & (sat >= np.percentile(sv, 75)) if sv.max() > 0.25 else cand
        lc = np.median(crop[core], axis=0)
        match = ink & (np.sqrt(((crop - lc) ** 2).sum(-1)) < 70)
        cw = x2 - x1 + 1

        def runs_at(c):
            if c < 0 or c >= cw:
                return []
            r = np.flatnonzero(match[:, c])
            return np.split(r, np.flatnonzero(np.diff(r) > 2) + 1) if len(r) else []

        lens = [len(q_) for c_ in range(cw) for q_ in runs_at(c_)]
        stroke = float(np.percentile(lens, 20)) if lens else 2.0
        for i, x in enumerate(xs):
            c = int(round(x)) - x1
            if c < 0 or c >= cw or np.isfinite(ys[i]):
                continue
            R = runs_at(c) or runs_at(c - 1) or runs_at(c + 1)
            if not R:
                continue
            best = max(R, key=len)
            side = []
            for cc in (c - 3, c + 3):
                Rn = runs_at(cc)
                if Rn:
                    side.append(min(Rn, key=lambda r_: abs(r_.mean() - best.mean())).mean())
            hw, m0 = 0.5 * stroke, best.mean()
            below = [sy > m0 for sy in side]
            if len(best) <= 2 * hw + 2 or not side or (len(side) == 2 and below[0] != below[1]):
                ys[i] = y1 + m0
            elif all(below):
                ys[i] = y1 + best.min() + hw
            else:
                ys[i] = y1 + best.max() - hw
    return ys


def o2_to_elements(chart_type, o2, ticks, rgb_array):
    """O2 detections -> O5 elements for the given chart type. Returns (elements, note)."""
    dets = o2.get("detections", [])
    pick = lambda c: np.array([d["bbox"] for d in dets if d["class"] == c], float).reshape(-1, 4)
    if chart_type in ("vertical_bar", "horizontal_bar"):
        b = pick("bar")
        if not len(b):
            return {}, "O2 found no bars"
        return {"bars": {"x0": b[:, 0], "y0": b[:, 1], "width": b[:, 2] - b[:, 0], "height": b[:, 3] - b[:, 1]}}, ""
    if chart_type in ("scatter", "dot"):
        p = pick("data_point")
        if not len(p):
            return {}, "O2 found no data points"
        return {"points": {"x": (p[:, 0] + p[:, 2]) / 2, "y": (p[:, 1] + p[:, 3]) / 2, "group": np.zeros(len(p), int)}}, ""
    boxes = pick("line")
    xs = ticks.get("horizontal", {}).get("pos", np.array([]))
    if not len(boxes):
        return {}, "O2 found no line"
    if not len(xs):
        return {}, "no x-axis tick labels to read the line at"
    ys = trace_line(rgb_array, boxes, xs)
    m = np.isfinite(ys)
    if not m.any():
        return {}, "line pixels not found inside the O2 line box"
    return ({"points": {"x": np.asarray(xs)[m], "y": ys[m], "group": np.zeros(int(m.sum()), int)}},
            "line values read by pixel tracing at the x tick labels (exploratory)")
