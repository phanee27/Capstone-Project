"""Real-world robustness layer for O5 (v1.1 of the app).

WHY THIS EXISTS
The validated O5 calibration (variant C2: least-squares fit, worst residual <= tol px) was evaluated with clean
inputs: the tick labels of ONE axis and the true chart elements. On real, unseen charts the inputs reaching it are
often wrong, and the fit then (correctly) reports 'unfit':
  * numbers printed on bars / points (data labels) are mixed in with the axis tick labels,
  * charts with two value axes (left + right) get both columns merged into one axis,
  * O2 boxes outside the plot (coloured backgrounds behind tick labels, legend swatches) are treated as bars,
  * a line is only searched inside the O2 line box (which can cut off the first / last point) and only one line is read,
  * chart variants outside the Benetech definitions (dot plots whose dot HEIGHT is the value, scatter plots with a
    category axis, bar charts whose category axis is numeric).

WHAT IT DOES (in front of the unchanged C2 rule; nothing in o5_extractor.py is modified)
  R1  tick selection   : groups ALL numeric OCR text into aligned columns / rows, finds in each group the largest
                         subset that lies on one straight line (consensus fit, each value once), and passes only that
                         subset to the validated C2 fit.  Left and right value axes are kept apart.
  R2  plot area        : derived from the selected tick columns / rows and the title; O2 boxes outside it, boxes that
                         are mostly a text background, legend swatches and duplicate boxes are removed.
  R3  printed values   : numbers printed on / next to elements are matched to them; used as the value when they agree
                         with the calibration (or when no axis can be calibrated) and reported as a cross-check.
  R4  line tracing     : every coloured line inside the whole plot area (not only the O2 box), named from the legend.
  R5  chart variants   : value dot plots, scatter with a category axis (series by marker colour), numeric category axis.
  R6  type consistency : if O2 finds no element of the O1 type but finds another kind, the type is switched (warned).
  R7  no-axis fallback : lists the numbers printed on the image (infographics) instead of returning nothing.
Every decision is recorded in the output ('notes', 'tick_selection', 'elements') so it can be checked and reported.
The baseline O5 result is still computed by the pipeline and shown next to this one.
"""
import math
import re
from collections import Counter

import numpy as np

from . import o5_extractor as X

__version__ = "rw-1.2"
AX_LONG = {"horizontal": "horizontal_axis", "vertical": "vertical_axis"}
MARK_CHARS = "oO0●○•◦"


# =====================================================================================================
# helpers: tokens, numbers, alignment groups
# =====================================================================================================
def _pnum(text):
    """X.parse_chart_number that never raises (it fails on a lone dash)."""
    try:
        return X.parse_chart_number(text)[0]
    except Exception:
        return math.nan


def _repair_number(text):
    """Common OCR slips inside value labels: '1:289' / "1'289" -> 1289 (a misread thousands separator)."""
    s = re.sub(r"(?<=\d)[:;'`](?=\d{3}\b)", "", str(text).strip())
    return _pnum(s)


def _parse_token_number(text):
    """Number in an OCR token, allowing for common slips: a tick mark read as part of the number ('35-', '10+', '20|')."""
    v = _pnum(text)
    if math.isfinite(v):
        return v
    v = _repair_number(text)
    if math.isfinite(v):
        return v
    t = str(text).strip()
    t2 = re.sub(r"[\-+–—_|']+$", "", t)
    if t2 != t and re.search(r"\d", t2):
        v = _pnum(t2)
        if math.isfinite(v):
            return v
    return math.nan


def _split_merged(text, x0, x1):
    """OCR sometimes returns a whole row of labels as one box ('Category1 Category2 Category3', '0 1 2 3 4').
    Split it when the words clearly are separate labels: all numbers, or one shared word stem with different endings.
    Sub-boxes are placed by character position. Returns [(word, x0, x1)] or None."""
    words = str(text).split()
    if len(words) < 2:
        return None
    nums = [_pnum(w) for w in words]
    all_num = all(math.isfinite(v) for v in nums)
    if all_num and len(words) == 2 and re.fullmatch(r"\d{3}", words[1]):   # '1 000' is one number
        return None
    stems = [re.match(r"^([A-Za-z]+)", w) for w in words]
    same_stem = len(words) >= 3 and all(stems) and len({m.group(1).lower() for m in stems}) == 1 and len(set(words)) == len(words) \
        and len(stems[0].group(1)) >= 3
    if not (all_num or same_stem):
        return None
    total = len(str(text)); cw = (x1 - x0) / max(total, 1); out = []; pos = 0
    for w in words:
        k = str(text).index(w, pos); out.append((w, x0 + k * cw, x0 + (k + len(w)) * cw)); pos = k + len(w)
    return out


def _tokens(ocr_items):
    toks = []
    for i, it in enumerate(ocr_items or []):
        x0, y0, x1, y1 = [float(v) for v in it["bbox"]]
        parts = _split_merged(it["text"], x0, x1) if (x1 - x0) > 1.5 * (y1 - y0) else None
        for j, (txt, a, b) in enumerate(parts or [(str(it["text"]).strip(), x0, x1)]):
            v = _parse_token_number(txt)
            toks.append({"i": i if not parts else f"{i}.{j}", "text": txt, "conf": it.get("confidence"), "x0": a, "y0": y0, "x1": b,
                         "y1": y1, "cx": (a + b) / 2, "cy": (y0 + y1) / 2, "w": b - a, "h": y1 - y0, "v": v,
                         "num": math.isfinite(v), "split": bool(parts),
                         "zero_like": txt in ("o", "O") and not math.isfinite(v),
                         "tall": (y1 - y0) > 1.8 * max(b - a, 1) and len(txt) >= 3})
    # a column / row of hollow dots is often read as text ('0000000000', 'oooooo', '∞'): those are marks, not words
    toks = [t for t in toks if not (re.fullmatch(r"[pqbd]?[oO0°∞]{3,}[pqbd]?", t["text"]) or t["text"] in ("∞", "∞∞", "oo", "OO"))]
    hmed = float(np.median([t["h"] for t in toks])) if toks else 12.0
    for t in toks:                                   # rotated labels have boxes much taller than one text line
        t["rotated"] = t["h"] > 1.5 * hmed
        t["hline"] = hmed
    return toks


def _o4_pixel_lookup(o4):
    """bbox -> O4's estimated tick pixel (O4 knows where rotated labels point)."""
    out = []
    for nm in AX_LONG.values():
        for t in ((o4 or {}).get("axes") or {}).get(nm, {}).get("tick_labels", []):
            out.append((np.asarray(t["bbox"], float), nm, float(t["estimated_pixel"]), t["text"]))
    return out


def _pixel_of(tok, axis, lookup):
    """Pixel a tick label points at. Flat x-axis labels: the box centre. Rotated labels: O4's estimate (it learned
    where slanted labels point); vertical axis: O4's estimate if available, else the box centre."""
    if axis == "horizontal" and not tok.get("rotated", False):
        return tok["cx"]
    b = np.array([tok["x0"], tok["y0"], tok["x1"], tok["y1"]])
    for bb, nm, px, _ in lookup:
        if nm == AX_LONG[axis] and np.abs(bb - b).max() < 1.0:
            return px
    if axis == "horizontal" and tok.get("rotated"):
        return tok["x1"] - 0.5 * tok.get("hline", 12.0)     # slanted label: its top-right end points at the tick
    return tok["cy"] if axis == "vertical" else tok["cx"]


def _union_groups(toks, same):
    n = len(toks); parent = list(range(n))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if same(toks[i], toks[j]):
                parent[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(toks[i])
    return list(groups.values())


def _columns(toks, tol):
    def same(a, b):
        aligned = abs(a["x1"] - b["x1"]) <= tol or abs(a["x0"] - b["x0"]) <= tol or abs(a["cx"] - b["cx"]) <= tol
        return aligned and abs(a["cy"] - b["cy"]) >= 0.5 * min(a["h"], b["h"])
    return _union_groups(toks, same)


def _rows(toks, tol):
    def same(a, b):
        apart = abs(a["cx"] - b["cx"]) >= 0.5 * min(a["w"], b["w"])
        if a.get("rotated") and b.get("rotated"):      # slanted labels share their top edge, not their centre
            return apart and (abs(a["y0"] - b["y0"]) <= tol or abs(a["cy"] - b["cy"]) <= tol)
        return abs(a["cy"] - b["cy"]) <= tol and apart
    return _union_groups(toks, same)


# =====================================================================================================
# R1  consensus tick selection, then the validated C2 fit on the selected ticks
# =====================================================================================================
def _consensus(pos, vals, tol):
    """Largest subset of (pos, val) on one straight line within tol pixels, each value used once.
    Returns a boolean mask (or None). Exhaustive over pairs: groups are small (< 40 labels)."""
    n = len(pos)
    if n < 2:
        return None
    best, best_key = None, None
    for i in range(n):
        for j in range(i + 1, n):
            if vals[i] == vals[j] or abs(pos[i] - pos[j]) < 2:
                continue
            a = (vals[j] - vals[i]) / (pos[j] - pos[i]); b = vals[i] - a * pos[i]
            if not math.isfinite(a) or a == 0:
                continue
            r = np.abs(pos - (vals - b) / a)
            m = r <= tol
            for v in np.unique(vals[m]):            # one label per value
                k = np.flatnonzero(m & (vals == v))
                if len(k) > 1:
                    m[k] = False; m[k[np.argmin(r[k])]] = True
            key = (int(m.sum()), -float(r[m].mean()))
            if best_key is None or key > best_key:
                best, best_key = m.copy(), key
    if best is None:
        return None
    for _ in range(2):                              # refine with a least-squares line on the inliers
        if best.sum() < 2:
            break
        a, b = np.polyfit(pos[best], vals[best], 1)
        if a == 0:
            break
        r = np.abs(pos - (vals - b) / a)
        m = r <= tol
        for v in np.unique(vals[m]):
            k = np.flatnonzero(m & (vals == v))
            if len(k) > 1:
                m[k] = False; m[k[np.argmin(r[k])]] = True
        if m.sum() >= best.sum():
            best = m
    return best


def _regular_steps(v, scale):
    """Tick labels step evenly (a missing label is allowed: every step is a whole multiple of the smallest).
    Printed data labels that happen to line up almost never do."""
    v = np.sort(np.log10(v) if scale == "log" else np.asarray(v, float))
    if len(v) < 3:
        return True
    d = np.diff(v)
    if d.min() <= 0:
        return False
    k = d / d.min()
    return bool(np.all(np.abs(k - np.round(k)) < 0.12) and k.max() <= 4)


def _axis_candidates(toks, axis, tol_px, lookup, W, H):
    """Numeric groups that could be the given value axis, each with its consensus subset."""
    num = [dict(t, v=0.0, num=True) if t.get("zero_like") else t for t in toks if (t["num"] or t.get("zero_like")) and not t["tall"]]
    if not num:
        return []
    hmed = float(np.median([t["h"] for t in num]))
    groups = _columns(num, max(4.0, 0.6 * hmed)) if axis == "vertical" else _rows(num, max(4.0, 0.5 * hmed))
    out = []
    for g in groups:
        if len(g) < 2:
            continue
        pos = np.array([_pixel_of(t, axis, lookup) for t in g]); vals = np.array([t["v"] for t in g])
        best = None
        for scale in ("linear", "log"):
            if scale == "log":
                if vals.min() <= 0 or vals.max() / vals.min() < 10 or len(g) < 3:
                    continue
                m = _consensus(pos, np.log10(vals), tol_px)
            else:
                m = _consensus(pos, vals, tol_px)
            if m is not None and (best is None or m.sum() > best[1].sum()):
                best = (scale, m)
        if best is None:
            continue
        scale, m = best
        if not _regular_steps(vals[m], scale):
            continue
        span = np.ptp(pos[m]) if m.sum() > 1 else 0.0
        if span < (0.12 * H if axis == "vertical" else 0.15 * W):
            continue
        out.append({"axis": axis, "tokens": g, "mask": m, "pos": pos, "vals": vals, "n": int(m.sum()), "scale": scale,
                    "side": float(np.mean([t["cx"] for t in g])) if axis == "vertical" else float(np.mean([t["cy"] for t in g]))})
    out.sort(key=lambda c: (-c["n"], c["side"] if axis == "vertical" else -c["side"]))
    return out


def _longest_run(b):
    if not b.any():
        return 0
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def _snap_to_tick_marks(rgb, cand, axis, bg, tmask):
    """Many charts draw a short tick mark (or a gridline) where each label belongs, and the label's own centre can be
    a few pixels off. Find the mark next to every selected label; return the snapped positions or None."""
    H, W = rgb.shape[:2]
    m = cand["mask"]; toks = [t for t, k in zip(cand["tokens"], m) if k]; pos = cand["pos"][m]
    if len(toks) < 3:
        return None
    gap = float(np.median(np.diff(np.sort(pos))))
    hmed = float(np.median([t["h"] for t in toks]))
    ink = np.sqrt(((rgb[..., :3].astype(np.float32) - bg) ** 2).sum(-1)) > 60
    ink &= ~tmask
    snapped = []
    for t, p in zip(toks, pos):
        r = int(max(2, 0.3 * gap))
        if axis == "vertical":
            left = cand["side"] < W / 2
            a, b = (int(t["x1"]) + 1, int(t["x1"] + 4 * hmed)) if left else (int(t["x0"] - 4 * hmed), int(t["x0"]) - 1)
            a, b = max(a, 0), min(b, W)
            rows = range(max(int(p) - r, 0), min(int(p) + r + 1, H))
            runs = np.array([_longest_run(ink[y, a:b]) for y in rows]) if b > a else np.array([])
        else:
            a, b = max(int(t["y0"] - 4 * hmed), 0), max(int(t["y0"]) - 1, 0)
            rows = range(max(int(p) - r, 0), min(int(p) + r + 1, W))
            runs = np.array([_longest_run(ink[a:b, x]) for x in rows]) if b > a else np.array([])
        if not len(runs):
            snapped.append(np.nan); continue
        base = np.median(runs)
        hit = np.flatnonzero(runs >= base + 4)
        if not len(hit):
            snapped.append(np.nan); continue
        groups = np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1)
        g = min(groups, key=lambda g_: abs(rows[0] + g_.mean() - p))
        snapped.append(rows[0] + g.mean())
    snapped = np.array(snapped)
    ok_ = np.isfinite(snapped)
    if ok_.mean() < 0.7:
        return None
    off = snapped[ok_] - pos[ok_]
    if np.abs(off).max() > 0.3 * gap or np.std(off) > 2.5:
        return None
    out = pos.copy(); out[ok_] = snapped[ok_]
    out[~ok_] = pos[~ok_] + np.median(off)          # labels without a visible mark move by the common offset
    return out


def _fit(cand, axis, tol_px, rgb=None, bg=None, tmask=None, notes=None):
    """The validated C2 rule (pixel residual, no outlier dropping) on the consensus subset."""
    m = cand["mask"]
    cal = X.fit_axis(cand["pos"][m], cand["vals"][m], axis, n_labels=int(m.sum()), rule="pixel", tol_px=tol_px,
                     robust=False, allow_log=True, log_min_ratio=1.0)
    cal["tick_marks_used"] = False
    if rgb is not None and cal["status"] in ("linear", "log"):
        sp = _snap_to_tick_marks(rgb, cand, axis, bg, tmask)
        if sp is not None:
            cal2 = X.fit_axis(sp, cand["vals"][m], axis, n_labels=int(m.sum()), rule="pixel", tol_px=tol_px,
                              robust=False, allow_log=True, log_min_ratio=1.0)
            if cal2["status"] == cal["status"] and cal2["max_px_res"] <= cal["max_px_res"] + 0.25:
                shift = float(np.median(np.abs(sp - cand["pos"][m])))
                cal = cal2; cal["tick_marks_used"] = True
                if notes is not None and shift >= 1.0:
                    notes.append(f"{axis} axis calibrated on the drawn tick marks (labels sit {shift:.0f} px away from them)")
                cand["snapped"] = sp
    cal["n_candidates"] = len(cand["tokens"])
    cal["ticks_used"] = [t["text"] for t, k in zip(cand["tokens"], m) if k]
    cal["ticks_rejected"] = [t["text"] for t, k in zip(cand["tokens"], m) if not k]
    return cal


# =====================================================================================================
# category labels (text axis)
# =====================================================================================================
def _elem_side(boxes, axis):
    """Edge of the elements next to the category labels: bottom of bars / points (x-axis labels lie below it),
    left end of horizontal bars (y-axis labels lie left of it)."""
    if not boxes:
        return None
    B = np.asarray(boxes, float)
    return float(np.median(B[:, 3])) if axis == "horizontal" else float(np.median(B[:, 0]))


def _category_labels(o4, toks, axis, used_ids, plot, W, H, elem_boxes=(), side_boxes=None, no_join=frozenset()):
    """Category labels on an axis: O4's tick labels for that axis, kept to the main aligned row/column; numbers that
    belong to a value axis are removed; if most labels are numbers, stray words ('x-axis') are dropped.
    Text on or beyond the elements (numbers printed on / above bars) is never a category label, and labels written on
    two lines ("'08 / graduates", "Ice / Hockey") are joined."""
    lab = ((o4 or {}).get("axes") or {}).get(AX_LONG[axis], {}).get("tick_labels", [])
    lookup = _o4_pixel_lookup(o4)
    bb = {(round(t["x0"]), round(t["y0"]), round(t["x1"]), round(t["y1"])): t for t in toks if not t.get("split")}
    cand = []
    for t in lab:
        k = tuple(round(v) for v in t["bbox"])
        tk = bb.get(k)
        if tk is None or tk["i"] in used_ids or tk["tall"]:
            continue
        cand.append(tk)
    hall = float(np.median([t["h"] for t in toks])) if toks else 12.0
    edge = _elem_side(side_boxes if side_boxes is not None else elem_boxes, axis)

    def placeable(t):
        if any(b[0] <= t["cx"] <= b[2] and b[1] <= t["cy"] <= b[3] for b in elem_boxes):
            return False                            # printed on a bar / point
        if edge is not None:
            if axis == "horizontal" and t["cy"] < edge - 0.3 * hall:
                return False                        # above the bars' base: a printed value, not an x label
            if axis == "vertical" and t["cx"] > edge + 0.3 * hall:
                return False
        return True
    cand = [t for t in cand if placeable(t)]
    o4ids = {t["i"] for t in cand}
    free = [t for t in toks if t["i"] not in used_ids and not t["tall"] and t["i"] not in o4ids and placeable(t)]
    if len(cand) < 2 and plot is not None and edge is None:   # O4 missed them: only words next to the plot
        if axis == "vertical":
            free = [t for t in free if t["x1"] <= plot[0] + 4]
        else:
            free = [t for t in free if t["y0"] >= plot[3] - 4]
    pool = cand + free
    if len(pool) < 2:
        return None
    hmed = float(np.median([t["h"] for t in pool]))
    groups = _rows(pool, max(5.0, 0.6 * hmed)) if axis == "horizontal" else _columns(pool, max(5.0, 0.8 * hmed))
    groups.sort(key=lambda g: (-(sum(t["i"] in o4ids for t in g) if len(g) >= 2 else 0), -len(g),
                               -np.mean([t["cy"] for t in g]) if axis == "horizontal" else np.mean([t["cx"] for t in g])))
    g = groups[0]
    if len(g) < 2:
        return None
    nnum = sum(t["num"] for t in g)
    if nnum >= 0.6 * len(g):
        g = [t for t in g if t["num"]]
    else:
        g = [t for t in g if not (len(t["text"]) <= 1 and t["text"] in MARK_CHARS)]
    uniq = []                                       # the same label read twice at the same place counts once
    for t in g:
        if not any(u["text"] == t["text"] and abs(u["cx"] - t["cx"]) < 3 and abs(u["cy"] - t["cy"]) < 3 for u in uniq):
            uniq.append(t)
    g = uniq
    # labels written on two lines: join the line directly above / below each label
    gid = {t["i"] for t in g}
    texts = {t["i"]: t["text"] for t in g}
    if axis == "horizontal" and not any(t.get("rotated") for t in g):
        hg = float(np.median([t["h"] for t in g]))
        g_num = all(t["num"] for t in g)
        for o in [t for t in toks if t["i"] not in used_ids and not t["tall"] and placeable(t)]:
            if o["i"] in gid or o["i"] in no_join:
                continue
            host = [t for t in g if t["x0"] - 0.3 * hg <= o["cx"] <= t["x1"] + 0.3 * hg]
            if len(host) != 1:
                continue
            t = host[0]
            if o["w"] > 3.0 * max(t["w"], hg) or o["h"] > 1.2 * max(t["h"], 1):   # axis title / watermark, not a 2nd line
                continue
            if -0.4 * hg <= o["y0"] - t["y1"] <= 0.8 * hg and o["cy"] > t["cy"]:
                texts[t["i"]] = texts[t["i"]] + " " + o["text"]
            elif -0.4 * hg <= t["y0"] - o["y1"] <= 0.8 * hg and o["cy"] < t["cy"]:
                texts[t["i"]] = o["text"] + " " + texts[t["i"]]
    g = sorted(g, key=lambda t: _pixel_of(t, axis, lookup))
    return {"pos": np.array([_pixel_of(t, axis, lookup) for t in g]), "text": [texts[t["i"]] for t in g], "tokens": g}


# =====================================================================================================
# R2  plot area and element filtering
# =====================================================================================================
def _plot_area(W, H, vprim, vsec, hrow, ccol, crow, title_box):
    l, t, r, b = 0.0, 0.0, float(W), float(H)
    lefts = [g for g in (vprim, ccol) if g is not None and np.mean([k["cx"] for k in g]) < 0.5 * W]
    if lefts:
        l = max(max(k["x1"] for k in g) for g in lefts) + 2
    rights = [g for g in (vsec, vprim, ccol) if g is not None and np.mean([k["cx"] for k in g]) > 0.5 * W]
    if rights:
        r = min(min(k["x0"] for k in g) for g in rights) - 2
    bottoms = [g for g in (hrow, crow) if g is not None and np.mean([k["cy"] for k in g]) > 0.5 * H]
    if bottoms:
        b = min(min(k["y0"] for k in g) for g in bottoms) - 2
    if title_box is not None and title_box[3] < 0.35 * H:
        t = float(title_box[3]) + 2
    if r - l < 0.2 * W or b - t < 0.2 * H:
        return [0.0, 0.0, float(W), float(H)]
    return [l, t, r, b]


def _overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def _filter_bars(dets, plot, toks, horizontal):
    """O2 bar boxes -> kept boxes + reasons for the dropped ones."""
    drop = Counter(); kept = []
    l, t, r, b = plot
    tb = [(k["x0"], k["y0"], k["x1"], k["y1"]) for k in toks]
    hmed = float(np.median([k["h"] for k in toks])) if toks else 12.0
    for d in dets:
        x0, y0, x1, y1 = d["bbox"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        area = max((x1 - x0) * (y1 - y0), 1.0)
        if not (l - 4 <= cx <= r + 4 and t - 4 <= cy <= b + 4):
            drop["outside_plot_area"] += 1; continue
        cover = max((_overlap((x0, y0, x1, y1), q) for q in tb), default=0.0)
        if cover > 0.5 * area or (cover > 0 and area < 2.5 * max(cover, 1) and area < 6 * hmed * hmed):
            drop["text_background"] += 1; continue
        swatch = (y1 - y0) <= 1.8 * hmed and (x1 - x0) <= 4 * hmed and any(
            -0.5 * hmed <= q[0] - x1 <= 2.5 * hmed and q[0] > x0 and min(y1, q[3]) - max(y0, q[1]) > 0.3 * (y1 - y0) for q in tb)
        if swatch:
            drop["legend_swatch"] += 1; continue
        kept.append(d)
    return kept, dict(drop)


# ---- pixel refinement of bars ---------------------------------------------------------------------------------
def _bg_colour(rgb, plot):
    l, t, r, b = [int(round(v)) for v in plot]
    crop = rgb[max(t, 0):max(b, t + 1), max(l, 0):max(r, l + 1), :3]
    q = (crop // 16).reshape(-1, 3).astype(int)
    if not len(q):
        return np.array([255.0, 255.0, 255.0])
    v, c = np.unique(q, axis=0, return_counts=True)
    return v[c.argmax()] * 16.0 + 8


def _text_mask(shape, toks):
    m = np.zeros(shape[:2], bool)
    for k in toks:
        m[max(int(k["y0"]) - 1, 0):max(int(k["y1"]) + 2, 0), max(int(k["x0"]) - 1, 0):max(int(k["x1"]) + 2, 0)] = True
    return m


def _walk(rgb, cross, start, step, horizontal, tmask, bg, limit_px):
    """Follow a bar from a pixel inside it (start) along the value axis while its colour continues; short crossings
    (a line or gridline drawn over the bar, a text label) are stepped over when the bar colour resumes after them.
    Returns (end pixel, bar colour) or None if start is not on a bar."""
    H, W = rgb.shape[:2]
    c = int(round(cross)); n = W if horizontal else H
    if not (1 <= c < (H if horizontal else W) - 1):
        return None

    def col(p):
        return np.median((rgb[c - 1:c + 2, p, :3] if horizontal else rgb[p, c - 1:c + 2, :3]).astype(float), 0)

    def masked(p):
        return tmask[c, p] if horizontal else tmask[p, c]

    def bgd(cc):
        return np.sqrt(((cc - bg) ** 2).sum()) < 25
    p = int(round(start))
    if not (0 <= p < n):
        return None
    first = col(p)
    if np.sqrt(((first - bg) ** 2).sum()) < 40:
        return None
    recent, last = [first], p
    look = int(max(4, 0.04 * limit_px))
    while True:
        p += step
        if not (0 <= p < n) or abs(p - start) > limit_px:
            break
        if masked(p):
            continue
        cc = col(p)
        ref = np.median(np.array(recent[-5:]), 0)
        if np.sqrt(((cc - ref) ** 2).sum()) <= 50:
            recent.append(cc); last = p
            continue
        if bgd(cc):
            break
        resumed = None                               # something drawn over the bar: does the bar colour come back?
        for q in range(p + step, p + step * (look + 1), step):
            if not (0 <= q < n) or (0 <= q + step < n and False):
                break
            c1 = col(q)
            if bgd(c1):
                break
            if np.sqrt(((c1 - ref) ** 2).sum()) <= 50 and 0 <= q + step < n and np.sqrt(((col(q + step) - ref) ** 2).sum()) <= 50:
                resumed = q; break
        if resumed is None:
            break
        p = resumed; recent.append(col(p)); last = p
    return last + 0.5 * step, np.median(np.array(recent), 0)


def _walk3(rgb, cross, thick, start, step, horizontal, tmask, bg, limit_px):
    """_walk along three parallel tracks (centre and +-25% of the bar thickness); median end (robust to a marker or
    label on one track)."""
    res = [_walk(rgb, cross + o * thick, start, step, horizontal, tmask, bg, limit_px) for o in (-0.25, 0.0, 0.25)]
    res = [r for r in res if r is not None]
    if len(res) < 2:
        return None
    ends = sorted(r[0] for r in res)
    return float(np.median(ends)), np.median(np.array([r[1] for r in res]), 0), float(ends[-1] - ends[0])


def _refine_bars(rgb, bars, horizontal, cal, toks, plot, notes):
    """Pixel-refine every O2 bar from the baseline, then merge duplicates and drop ghost fragments.
    Returns a list of dicts {'bbox', 'base', 'end', 'colour', 'src'} and drop counts."""
    bg = _bg_colour(rgb, plot); tm = _text_mask(rgb.shape, toks)
    z = X.zero_pixel(cal) if cal is not None and cal.get("status") == "linear" else math.nan
    lo_, hi_ = (plot[0], plot[2]) if horizontal else (plot[1], plot[3])
    if math.isfinite(z) and not (lo_ - 6 <= z <= hi_ + 6):     # the zero line must lie in the plot (a '0' need not be printed)
        z = math.nan
    out = []
    for d in bars:
        x0, y0, x1, y1 = d["bbox"]
        if horizontal:
            base_box, far_box, cross, thick = x0, x1, (y0 + y1) / 2, y1 - y0
            if math.isfinite(z) and abs(x1 - z) < abs(x0 - z):
                base_box, far_box = x1, x0
        else:
            base_box, far_box, cross, thick = y1, y0, (x0 + x1) / 2, x1 - x0
            if math.isfinite(z) and abs(y0 - z) < abs(y1 - z):
                base_box, far_box = y0, y1
        base = z if math.isfinite(z) else base_box
        step = 1 if far_box > base else -1
        starts_at_base = abs(base_box - base) <= max(6, 0.04 * abs(far_box - base_box) + 3)
        rec = {"det": d, "cross": cross, "thick": thick, "base": base, "end": far_box, "src": "O2 box",
               "at_base": starts_at_base, "conf": d.get("confidence", 0)}
        mid = 0.5 * (base_box + far_box)
        lim = (plot[2] - plot[0]) if horizontal else (plot[3] - plot[1])
        w = _walk3(rgb, cross, thick, mid, step, horizontal, tm, bg, lim) if abs(far_box - base_box) >= 4 else None
        rec["colour"] = w[1] if w is not None else None
        if w is not None and starts_at_base and w[2] <= max(4, 0.05 * abs(far_box - base_box)):
            rec["end"], rec["src"] = w[0], "pixel-refined"
        out.append(rec)
    drop = Counter(); final = []
    for r in sorted(out, key=lambda r: (not r["at_base"], -r["conf"])):
        dup = False
        for f in final:
            cross_ov = (min(r["cross"] + r["thick"] / 2, f["cross"] + f["thick"] / 2) - max(r["cross"] - r["thick"] / 2, f["cross"] - f["thick"] / 2)) / max(min(r["thick"], f["thick"]), 1)
            if cross_ov <= 0.6:
                continue
            length = max(abs(f["end"] - f["base"]), 1)
            if r["at_base"] and abs(r["end"] - f["end"]) <= max(3, 0.03 * length):
                dup = True; drop["duplicate"] += 1; break
            if r["at_base"] and f["src"] == "pixel-refined" and r["src"] == "pixel-refined":
                dup = True; drop["duplicate"] += 1; break
            if not r["at_base"] and f["at_base"] and (r["colour"] is None or f["colour"] is None or
                                                     np.sqrt(((r["colour"] - f["colour"]) ** 2).sum()) < 50):
                dup = True; drop["fragment_of_another_bar"] += 1; break
        if not dup:
            final.append(r)
    nref = sum(r["src"] == "pixel-refined" for r in final)
    if nref:
        notes.append(f"{nref} bar end(s) refined from the pixels (O2 box ends can be a few pixels off)")
    return final, dict(drop), bg, tm, z


def _recover_bars(rgb, final, horizontal, z, bg, tm, plot):
    """Look for bars O2 missed: in gaps of the regular bar spacing and one step beyond the first / last bar."""
    if len(final) < 2 or not math.isfinite(z):
        return []
    c = np.sort([r["cross"] for r in final]); sp = float(np.median(np.diff(c)))
    thick = float(np.median([r["thick"] for r in final]))
    if sp <= thick * 0.9:
        return []
    cand = [c[0] - sp, c[-1] + sp]
    for a, b in zip(c[:-1], c[1:]):
        n = int(round((b - a) / sp))
        cand += [a + sp * j for j in range(1, n)] if n >= 2 else []
    lo, hi = (plot[1], plot[3]) if horizontal else (plot[0], plot[2])
    found = []
    for p in cand:
        if not (lo + 0.3 * thick <= p <= hi - 0.3 * thick):
            continue
        lim = (plot[2] - plot[0]) if horizontal else (plot[3] - plot[1])
        best = None
        for step in (-1, 1):
            w = _walk3(rgb, p, thick, z + 6 * step, step, horizontal, tm, bg, lim)
            if w is not None and abs(w[0] - z) >= 8 and w[2] <= 4 and (best is None or abs(w[0] - z) > abs(best[0] - z)):
                best = w
        if best is not None:
            found.append({"det": {"bbox": None, "confidence": 0.0}, "cross": p, "thick": thick, "base": z, "end": best[0],
                          "src": "recovered from pixels", "at_base": True, "conf": 0.0, "colour": best[1]})
    return found


def _marker_size(rgb, dets, plot):
    """Typical marker diameter from the pixels: O2 boxes can be much smaller than the drawn dot."""
    if rgb is None or not dets:
        return None
    bg = _bg_colour(rgb, plot); H, W = rgb.shape[:2]; d = []
    for det in dets[:60]:
        x = int((det["bbox"][0] + det["bbox"][2]) / 2); y = int((det["bbox"][1] + det["bbox"][3]) / 2)
        if not (0 <= y < H and 0 <= x < W):
            continue
        row = np.sqrt(((rgb[y, :, :3].astype(np.float32) - bg) ** 2).sum(-1)) > 40
        if not row[x]:
            continue                                # hollow marker: centre is background
        a = x
        while a > 0 and row[a - 1] and x - a < 80:
            a -= 1
        b = x
        while b < W - 1 and row[b + 1] and b - x < 80:
            b += 1
        d.append(b - a + 1)
    return float(np.median(d)) if len(d) >= 3 else None


def _filter_points(dets, plot, rgb=None):
    drop = Counter(); kept = []
    l, t, r, b = plot
    msize = _marker_size(rgb, dets, plot)
    for d in sorted(dets, key=lambda d: -d.get("confidence", 0)):
        x0, y0, x1, y1 = d["bbox"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not (l - 6 <= cx <= r + 6 and t - 6 <= cy <= b + 6):
            drop["outside_plot_area"] += 1; continue
        size = max(min(x1 - x0, y1 - y0), msize or 0.0)
        lim = max(1.5, 0.2 * size)                       # O2 sometimes reports one dot twice, a few px apart
        if any(math.hypot(cx - (e["bbox"][0] + e["bbox"][2]) / 2, cy - (e["bbox"][1] + e["bbox"][3]) / 2) <= lim for e in kept):
            drop["duplicate"] += 1; continue
        kept.append(d)
    return kept, dict(drop)


def _bar_orientation(bars):
    """'vertical' / 'horizontal' / None from geometry: vertical bars share their bottom edge, horizontal their left."""
    if len(bars) < 3:
        return None
    B = np.array([d["bbox"] for d in bars], float)
    w, h = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
    v_score = np.std(B[:, 3]) / max(np.median(h), 1) + np.std(w) / max(np.median(w), 1)
    h_score = np.std(B[:, 0]) / max(np.median(w), 1) + np.std(h) / max(np.median(h), 1)
    if v_score < 0.15 and h_score > 0.5:
        return "vertical"
    if h_score < 0.15 and v_score > 0.5:
        return "horizontal"
    return None


# =====================================================================================================
# R3  printed value labels
# =====================================================================================================
def _assign_labels_bars(bars, labels, horizontal, end_px):
    """labels: numeric tokens not used as ticks. Returns {bar index: token}."""
    pairs = []
    for bi, d in enumerate(bars):
        x0, y0, x1, y1 = d["bbox"]
        for li, t in enumerate(labels):
            hh = max(t["h"], 8)
            if horizontal:
                if not (y0 - 0.2 * (y1 - y0) <= t["cy"] <= y1 + 0.2 * (y1 - y0)):
                    continue
                inside = x0 - 2 <= t["cx"] <= x1 + 2
                beyond = 0 <= t["x0"] - end_px[bi] <= 3 * hh or 0 <= x0 - t["x1"] <= 3 * hh
                if inside or beyond:
                    pairs.append((abs(t["cy"] - (y0 + y1) / 2) + 0.05 * abs(t["cx"] - end_px[bi]), bi, li))
            else:
                if not (x0 - 0.2 * (x1 - x0) <= t["cx"] <= x1 + 0.2 * (x1 - x0)):
                    continue
                inside = y0 - 2 <= t["cy"] <= y1 + 2
                beyond = 0 <= end_px[bi] - t["y1"] <= 3 * hh or 0 <= t["y0"] - end_px[bi] <= 3 * hh
                if inside or beyond:
                    pairs.append((abs(t["cx"] - (x0 + x1) / 2) + 0.05 * abs(t["cy"] - end_px[bi]), bi, li))
    out, used = {}, set()
    for _, bi, li in sorted(pairs):
        if bi in out or li in used:
            continue
        out[bi] = labels[li]; used.add(li)
    return out


def _assign_labels_points(px, py, labels):
    pairs = []
    for pi in range(len(px)):
        for li, t in enumerate(labels):
            r = 3.0 * max(t["h"], 10)
            dx = max(t["x0"] - px[pi], 0, px[pi] - t["x1"]); dy = max(t["y0"] - py[pi], 0, py[pi] - t["y1"])
            d = math.hypot(dx, dy)
            if d <= r:
                pairs.append((d, pi, li))
    out, used = {}, set()
    for _, pi, li in sorted(pairs):
        if pi in out or li in used:
            continue
        out[pi] = labels[li]; used.add(li)
    return out


def _merge_printed(est, printed, cal, stats):
    """Final value from the calibrated estimate and the printed label (if any)."""
    span = (cal["vmax"] - cal["vmin"]) if cal and cal.get("status") in ("linear", "log") else math.nan
    if printed is None:
        return (est, "calibrated") if est is not None and math.isfinite(est) else (None, "none")
    stats["n_assigned"] += 1
    if est is None or not math.isfinite(est) or not math.isfinite(span) or span <= 0:
        return printed, "printed"
    if abs(printed - est) <= 0.05 * span:
        stats["n_agree"] += 1
        return printed, "printed (agrees with axis)"
    stats["n_disagree"] += 1
    return est, "calibrated (printed label disagrees)"


# =====================================================================================================
# R4  multi-series line tracing inside the plot area
# =====================================================================================================
def _sat(c):
    c = np.asarray(c, np.float32)
    mx, mn = c.max(-1), c.min(-1)
    return (mx - mn) / np.maximum(mx, 1)


def _legend_entries(img, toks, colours, exclude_ids, element_boxes=(), allow_numbers=True):
    """Text items with a colour swatch / marker of one of `colours` right next to them -> {colour index: (token, side)}.
    Numbers are allowed (legends often say '2023', '2024') unless the text sits on a bar or point."""
    H, W = img.shape[:2]
    out, used = {}, set()
    scored = []
    for t in toks:
        if t["i"] in exclude_ids or len(t["text"]) < 2 or t["tall"] or (t["num"] and not allow_numbers):
            continue
        if any(b[0] <= t["cx"] <= b[2] and b[1] <= t["cy"] <= b[3] for b in element_boxes):
            continue
        y0, y1 = int(max(t["y0"], 0)), int(min(t["y1"] + 1, H))
        if y1 <= y0:
            continue
        hh = max(t["h"], 8)
        for side, (a, b) in (("left", (t["x0"] - 3.5 * hh, t["x0"] - 1)), ("right", (t["x1"] + 1, t["x1"] + 3.5 * hh))):
            a, b = int(max(a, 0)), int(min(b, W))
            if b - a < 3:
                continue
            strip = img[y0:y1, a:b, :3].astype(np.float32)
            for ci, c in enumerate(colours):
                n = int((np.sqrt(((strip - c) ** 2).sum(-1)) < 60).sum())
                if n >= 6:
                    scored.append((n, ci, t["i"], side, t))
    for n, ci, ti, side, t in sorted(scored, key=lambda s: -s[0]):
        if ci in out or ti in used:
            continue
        out[ci] = (t, side); used.add(ti)
    return out


def _legend_by_swatch(img, toks, colours, exclude_ids, element_boxes, plot):
    """Series names for colour groups: every text with a coloured swatch beside it is a legend entry; each group takes
    the entry whose swatch colour is nearest (tolerates semi-transparent bars). Returns {group: name}."""
    H, W = img.shape[:2]
    bg = _bg_colour(img, plot)
    entries = []
    for t in toks:
        if t["i"] in exclude_ids or len(t["text"]) < 2 or t["tall"]:
            continue
        if any(b[0] <= t["cx"] <= b[2] and b[1] <= t["cy"] <= b[3] for b in element_boxes):
            continue
        y0, y1 = int(max(t["y0"], 0)), int(min(t["y1"] + 1, H)); hh = max(t["h"], 8)
        for a, b in ((t["x0"] - 3.5 * hh, t["x0"] - 1), (t["x1"] + 1, t["x1"] + 3.5 * hh)):
            a, b = int(max(a, 0)), int(min(b, W))
            if b - a < 3 or y1 <= y0:
                continue
            px = img[y0:y1, a:b, :3].reshape(-1, 3).astype(np.float32)
            col = px[(np.sqrt(((px - bg) ** 2).sum(-1)) > 60) & (_sat(px) > 0.2)]
            if len(col) >= 12:
                entries.append((t, np.median(col, 0)))
                break
    names = {k: f"series {k + 1}" for k in range(len(colours))}
    pairs = sorted((float(np.sqrt(((np.asarray(c) - e[1]) ** 2).sum())), k, j) for k, c in enumerate(colours) for j, e in enumerate(entries))
    used_k, used_j = set(), set()
    for dist, k, j in pairs:
        if dist > 130 or k in used_k or j in used_j:
            continue
        names[k] = _clean_legend_text(entries[j][0]["text"]); used_k.add(k); used_j.add(j)
    return names


def _clean_legend_text(text):
    s = text.strip()
    if len(s) >= 6 and s[-1] in MARK_CHARS and s[-2].isalpha() and s[-2].islower():
        s = s[:-1]
    return s.strip(" -:•●○")


def trace_lines(img, plot, xs, toks, line_boxes=None, max_series=6, exclude_boxes=()):
    """Read every line in the plot area at the given x pixels.
    Returns (series list [{'colour', 'ys', 'coverage'}], diagnostics)."""
    H, W = img.shape[:2]
    xs = np.asarray(xs, float)
    if plot is None or (plot[2] - plot[0]) >= 0.98 * W and (plot[3] - plot[1]) >= 0.98 * H:
        if line_boxes is not None and len(line_boxes):
            B = np.asarray(line_boxes, float)
            pw, ph = np.ptp(B[:, [0, 2]]), np.ptp(B[:, [1, 3]])
            plot = [B[:, 0].min() - 0.15 * pw, B[:, 1].min() - 0.15 * ph, B[:, 2].max() + 0.15 * pw, B[:, 3].max() + 0.15 * ph]
    l, t, r, b = [int(round(v)) for v in plot]
    l, t, r, b = max(l, 0), max(t, 0), min(r, W - 1), min(b, H - 1)
    if r - l < 10 or b - t < 10 or not len(xs):
        return [], {"reason": "plot area too small"}
    crop = img[t:b + 1, l:r + 1, :3].astype(np.float32)
    ch, cw = crop.shape[:2]
    q = (crop // 16).reshape(-1, 3).astype(int)
    vals, cnts = np.unique(q, axis=0, return_counts=True)
    bg = vals[cnts.argmax()] * 16 + 8
    ink = np.sqrt(((crop - bg) ** 2).sum(-1)) > 60
    # text and swatches are not line pixels
    free = np.ones((ch, cw), bool)
    for k in toks:
        free[max(int(k["y0"]) - t - 1, 0):max(int(k["y1"]) - t + 2, 0), max(int(k["x0"]) - l - 1, 0):max(int(k["x1"]) - l + 2, 0)] = False
    for bx in exclude_boxes:
        free[max(int(bx[1]) - t, 0):max(int(bx[3]) - t + 1, 0), max(int(bx[0]) - l, 0):max(int(bx[2]) - l + 1, 0)] = False
    # gridlines and axis lines: rows / columns that are ink for most of their length
    grid_r = (ink & free).sum(1) > 0.5 * cw
    grid_c = (ink & free).sum(0) > 0.6 * ch
    use = ink & free & ~grid_r[:, None] & ~grid_c[None, :]
    if use.sum() < 20:
        return [], {"reason": "no line pixels in the plot area"}
    gap = float(np.median(np.diff(np.sort(xs)))) if len(xs) > 1 else 0.5 * cw
    xa, xb = int(max(xs.min() - 0.5 * gap - l, 0)), int(min(xs.max() + 0.5 * gap - l, cw - 1))
    # colour candidates
    pix = crop[use]
    qb = (pix // 24).astype(int)
    v2, c2 = np.unique(qb, axis=0, return_counts=True)
    order = np.argsort(-c2)
    cents = []
    for k in order[:40]:
        if c2[k] < max(25, 0.15 * (xb - xa)):
            break
        c = pix[(qb == v2[k]).all(1)].mean(0)
        if all(np.sqrt(((c - e) ** 2).sum()) > 60 for e in cents):
            cents.append(c)
    if cents:                                        # legend swatches (short coloured lines next to legend text)
        leg = _legend_entries(img, [k for k in toks if not k["num"]], cents, set())
        for ci_, (tk, side) in leg.items():
            hh = max(tk["h"], 8)
            a_ = tk["x0"] - 3.5 * hh if side == "left" else tk["x1"]
            b_ = tk["x0"] if side == "left" else tk["x1"] + 3.5 * hh
            y_a, y_b = int(tk["y0"] - 0.3 * hh) - t, int(tk["y1"] + 0.3 * hh) - t + 1
            use[max(y_a, 0):max(y_b, 0), max(int(a_) - l, 0):max(int(b_) - l + 1, 0)] = False
    series = []
    for c in cents:
        m = use & (np.sqrt(((crop - c) ** 2).sum(-1)) < 60)
        cols = m[:, xa:xb + 1].any(0)
        cov = float(cols.mean()) if cols.size else 0.0
        if cov < 0.35:
            continue
        runs_len = m[:, xa:xb + 1].sum(0)[cols]
        if np.median(runs_len) > max(10, 0.15 * ch):        # thick colour = filled bars/areas, not a line
            continue
        series.append({"colour": c, "mask": m, "coverage": cov, "sat": float(_sat(c))})
    if any(s["sat"] > 0.25 for s in series):
        series = [s for s in series if s["sat"] > 0.25]
    series = sorted(series, key=lambda s: -s["coverage"])[:max_series]
    out = []
    for s in series:
        m = s["mask"]

        def runs_at(c):
            if c < 0 or c >= cw:
                return []
            rr = np.flatnonzero(m[:, c])
            return np.split(rr, np.flatnonzero(np.diff(rr) > 3) + 1) if len(rr) else []
        lens = [len(q_) for c_ in range(xa, xb + 1, 2) for q_ in runs_at(c_)]
        stroke = float(np.percentile(lens, 20)) if lens else 2.0
        hw = 0.5 * stroke

        def y_at(c, ref=None):
            R = runs_at(c)
            if not R:
                return math.nan
            R = [q_ for q_ in R if len(q_) <= max(6 * stroke, 0.2 * ch)] or R
            if ref is not None and math.isfinite(ref):
                best = min(R, key=lambda q_: abs(q_.mean() - ref))
            else:
                best = max(R, key=len)
            m0 = best.mean()
            if len(best) <= 2 * hw + 2:
                return m0
            side = []
            for cc in (c - 3, c + 3):
                Rn = runs_at(cc)
                if Rn:
                    side.append(min(Rn, key=lambda r_: abs(r_.mean() - m0)))
            if len(side) == 2 and all(len(sr) > 1.5 * stroke for sr in side) and len(best) > 2.5 * stroke:
                return m0                                     # a marker blob: its centre is the data point
            below = [sr.mean() > m0 for sr in side]
            if not side or (len(side) == 2 and below[0] != below[1]):
                return m0
            return best.min() + hw if all(below) else best.max() - hw
        ys = np.full(len(xs), np.nan)
        prev = None
        for i, x in enumerate(xs):
            c = int(round(x)) - l
            y = y_at(c, prev) if 0 <= c < cw and not grid_c[c] else math.nan
            if not math.isfinite(y):                          # look a little to each side (gridline, gap, line end)
                win = int(max(3, 0.25 * gap))
                lc = next((cc for cc in range(c - 1, c - win - 1, -1) if 0 <= cc < cw and not grid_c[cc] and runs_at(cc)), None)
                rc = next((cc for cc in range(c + 1, c + win + 1) if 0 <= cc < cw and not grid_c[cc] and runs_at(cc)), None)
                yl = y_at(lc, prev) if lc is not None else math.nan
                yr = y_at(rc, prev) if rc is not None else math.nan
                if math.isfinite(yl) and math.isfinite(yr):
                    y = yl + (yr - yl) * (c - lc) / max(rc - lc, 1)
                elif math.isfinite(yl) or math.isfinite(yr):
                    y = yl if math.isfinite(yl) else yr
            if math.isfinite(y):
                ys[i] = t + y; prev = y
        if np.isfinite(ys).sum() >= max(2, 0.4 * len(xs)):
            same = False
            for o in out:                                   # same path as a line already read: its edge or markers
                k = np.isfinite(ys) & np.isfinite(o["ys"])
                if k.sum() >= max(2, 0.6 * min(np.isfinite(ys).sum(), np.isfinite(o["ys"]).sum())) and \
                        np.median(np.abs(ys[k] - o["ys"][k])) <= max(4.0, 2.0 * stroke, 0.025 * ch):
                    same = True
                    fill = ~np.isfinite(o["ys"]) & np.isfinite(ys)
                    o["ys"][fill] = ys[fill]
                    break
            if not same:
                out.append({"colour": [float(v) for v in s["colour"]], "ys": ys, "coverage": s["coverage"]})
    return out, {"plot_used": [l, t, r, b], "n_colour_candidates": len(cents), "gridline_rows": int(grid_r.sum()),
                 "gridline_cols": int(grid_c.sum())}


# =====================================================================================================
# category sequences, stacked dots
# =====================================================================================================
_SEQS = [list("JFMAMJJASOND"),
         ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
         ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"],
         ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
         ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"],
         list("MTWTFSS"), ["q1", "q2", "q3", "q4"]]


def _complete_sequence(labels):
    """Fill missing category labels (None) when the ones that were read fit one known sequence (months, month
    initials J F M ..., weekdays, quarters) or an arithmetic series of numbers, in exactly one way.
    Returns (labels, number filled)."""
    known = [(i, str(l).strip().rstrip(".")) for i, l in enumerate(labels) if l not in (None, "")]
    n_miss = len(labels) - len(known)
    if n_miss == 0 or len(known) < 2:
        return labels, 0
    vals = [_pnum(l) for _, l in known]
    if all(math.isfinite(v) for v in vals):
        idx = np.array([i for i, _ in known], float); v = np.array(vals)
        b, a = np.polyfit(idx, v, 1)
        if b != 0 and np.abs(a + b * idx - v).max() <= 1e-6 * max(1.0, np.abs(v).max()) + 1e-9:
            out = [l if l not in (None, "") else X.fmt_value(a + b * i) for i, l in enumerate(labels)]
            return out, n_miss
        return labels, 0
    fills = set(); res = None
    for seq in _SEQS:
        n = len(seq)
        for off in range(n):
            if all(l.lower() == seq[(off + i) % n].lower() for i, l in known):
                upper = all(l.isupper() for _, l in known); title = all(l[:1].isupper() for _, l in known)
                cand = tuple(l if l not in (None, "") else (seq[(off + i) % n].upper() if upper else
                                                            seq[(off + i) % n].title() if title else seq[(off + i) % n])
                             for i, l in enumerate(labels))
                fills.add(cand); res = cand
    if len(fills) == 1:
        return list(res), n_miss
    return labels, 0


def _dot_columns(P, size):
    order = np.argsort(P[:, 0]); thr = max(3.0, 0.5 * size)
    cols = [[order[0]]]
    for a, b in zip(order[:-1], order[1:]):
        if P[b, 0] - P[a, 0] > thr:
            cols.append([b])
        else:
            cols[-1].append(b)
    return [np.array(c) for c in cols]


def _is_stacked(P, size):
    """Points stacked in evenly spaced columns (a dot plot drawn as a scatter)."""
    if len(P) < 8:
        return False
    cols = _dot_columns(P, size)
    multi = [c for c in cols if len(c) >= 2]
    if len(cols) < 3 or sum(len(c) for c in multi) < 0.7 * len(P) or np.median([len(c) for c in cols]) < 3:
        return False
    d = np.concatenate([np.diff(np.sort(P[c, 1])) for c in multi])
    return bool(len(d) and np.median(np.abs(d - np.median(d))) <= 0.15 * np.median(d))


def _count_stacks(rgb, P, boxes, plot, toks, cat, cat_of, notes):
    """Dots per column. O2 misses hollow / pale dots, so each column is also measured from the pixels: starting at
    the common base, one dot pitch at a time, while a dot is still drawn there. Columns come from the dots found and
    from the category labels (a label with no dot found is checked too). Returns rows."""
    size = float(np.median([min(b[2] - b[0], b[3] - b[1]) for b in boxes])) if boxes else 8.0
    cols = _dot_columns(P, size) if len(P) else []
    cx = [float(P[c, 0].mean()) for c in cols]
    counts = [len(c) for c in cols]
    diffs = [np.diff(np.sort(P[c, 1])) for c in cols if len(c) >= 2]
    diffs = np.concatenate(diffs) if diffs else np.array([])
    pitch = float(np.median(diffs[diffs < 3 * np.median(diffs)])) if len(diffs) else math.nan
    if cat is not None and len(cat["pos"]):
        gap = float(np.median(np.diff(np.sort(cat["pos"])))) if len(cat["pos"]) > 1 else 50.0
        for p in cat["pos"]:
            if not cx or min(abs(p - x) for x in cx) > 0.4 * gap:
                cx.append(float(p)); counts.append(0)
    order = np.argsort(cx); cx = [cx[i] for i in order]; counts = [counts[i] for i in order]
    pix = [None] * len(cx)
    if len(diffs):                                   # pitch: the smallest regular step (O2 may skip dots in a stack)
        lo = max(0.6 * size, 3.0)
        cand_ = np.sort(diffs[diffs >= lo])
        if len(cand_):
            p0 = float(np.median(cand_[cand_ <= 1.25 * cand_[0]]))
            k = diffs[diffs >= lo] / p0
            if np.mean(np.abs(k - np.round(k)) < 0.2) >= 0.6:
                pitch = p0
    if math.isfinite(pitch) and pitch >= 4 and len(P):
        base = float(P[:, 1].max())
        bg = _bg_colour(rgb, plot); tm = _text_mask(rgb.shape, toks)
        H, W = rgb.shape[:2]
        ink = (np.sqrt(((rgb[..., :3].astype(np.float32) - bg) ** 2).sum(-1)) > 60) & ~tm
        l, t, r, b = [int(v) for v in plot]
        rows_ink = ink[:, max(l, 0):min(r, W)].mean(1)
        grid_rows = rows_ink > 0.5
        ink[grid_rows, :] = False                          # gridlines / axis lines
        msz = _marker_size(rgb, [{"bbox": bx} for bx in boxes], plot) or 0.0
        w = int(max(1, 0.25 * pitch))
        # refine the dot spacing from the repeating pattern of the tallest column (a 0.5 px error adds up over a
        # tall stack): autocorrelation of its ink profile around the first estimate
        best_col = max(range(len(cx)), key=lambda k_: counts[k_]) if cx else None
        if best_col is not None and counts[best_col] >= 2:
            x = cx[best_col]
            seg = ink[max(t, 0):int(base + pitch), max(int(x) - w, 0):int(x) + w + 1].sum(1).astype(float)
            nz = np.flatnonzero(seg)
            if len(nz) and nz[-1] - nz[0] >= 3 * pitch:
                seg = seg[nz[0]:nz[-1] + 1] - seg[nz[0]:nz[-1] + 1].mean()
                lags = np.arange(max(2, int(0.75 * pitch)), int(1.3 * pitch) + 2)
                ac = np.array([np.dot(seg[:-L], seg[L:]) / (len(seg) - L) for L in lags if L < len(seg) - 1])
                if len(ac) >= 3:
                    j = int(np.argmax(ac))
                    if 0 < j < len(ac) - 1:
                        den = ac[j - 1] - 2 * ac[j] + ac[j + 1]
                        off = 0.5 * (ac[j - 1] - ac[j + 1]) / den if den != 0 else 0.0
                        pitch = float(lags[j] + np.clip(off, -0.5, 0.5))
        D = min(pitch, max(size, msz))                     # dot diameter (touching dots: = pitch)
        for k_, x in enumerate(cx):
            xa, xb = max(int(x) - w, 0), min(int(x) + w + 1, W)
            prof = ink[:, xa:xb].any(1)
            yb = int(base)
            if not prof[max(yb - int(0.6 * pitch), 0):yb + int(0.6 * pitch) + 1].any():
                pix[k_] = 0; continue                      # nothing drawn at the base of this column
            lim_b = min(yb + int(0.75 * pitch) + 1, H)
            gr = np.flatnonzero(grid_rows[yb:lim_b])
            if len(gr):
                lim_b = yb + int(gr[0])                   # stop at the axis line (tick marks hang below it)
            below = np.flatnonzero(prof[yb:lim_b])
            y_bot = yb + int(below.max()) if len(below) else yb   # bottom edge of the lowest dot (hollow dots too)
            y_top, y, last = yb, yb, yb
            while y > max(t, 0):
                y -= 1
                if prof[y]:
                    last = y
                elif last - y > 1.2 * pitch:
                    break
            y_top = last
            pix[k_] = max(0, int(round((y_bot - y_top + 1 - D) / pitch)) + 1)
        changed = sum(1 for a, p_ in zip(counts, pix) if p_ is not None and p_ > a)
        if changed:
            notes.append(f"dots counted from the stack height in {changed} column(s) where the detector found fewer dots")
    labels = [None] * len(cx)
    if cat is not None and cx:
        cxa = np.array(cx)
        colgap = float(np.median(np.diff(cxa))) if len(cxa) > 1 else 50.0
        numcat = _numeric_category(cat, len(cx), cxa, 5.0, "horizontal")
        if numcat is not None:
            labels = numcat
            notes.append("category axis is numeric: each column's value is read from its position")
        else:
            for p, txt in zip(cat["pos"], cat["text"]):   # each label names the one column under it
                k = int(np.argmin(np.abs(cxa - p)))
                if abs(cxa[k] - p) <= 0.5 * colgap and labels[k] is None:
                    labels[k] = txt
    labels, nfill = _complete_sequence(list(labels))
    if nfill:
        notes.append(f"{nfill} category label(s) OCR missed were filled in from the sequence ({', '.join(str(l) for l in labels[:4])} ...)")
    rows = []
    for k, x in enumerate(cx):
        c = max(counts[k], pix[k] or 0)
        rows.append({"category": labels[k] if k < len(labels) else None, "count": int(c), "detected_dots": int(counts[k]),
                     "px_x": x, "px_y": float(P[:, 1].max()) if len(P) else None})
    return rows


# =====================================================================================================
# main entry
# =====================================================================================================
def _numeric_category(cat, n_elem, elem_pos, tol_px, axis):
    """If the category labels are evenly spaced numbers and elements sit between them, read each element's
    category as a number from the label positions (e.g. bars at 10, 20, 30 ... with labels every 20)."""
    if cat is None or len(cat["text"]) < 3:
        return None
    vals = np.array([_pnum(s) for s in cat["text"]])
    if not np.isfinite(vals).all():
        return None
    gap = float(np.median(np.diff(np.sort(cat["pos"]))))
    d = np.abs(np.asarray(elem_pos)[:, None] - cat["pos"][None, :]).min(1)
    if n_elem <= 1.3 * len(vals) and np.median(d) < 0.25 * gap:
        return None
    cal = X.fit_axis(cat["pos"], vals, axis, rule="pixel", tol_px=tol_px, robust=False, allow_log=False)
    if cal["status"] != "linear":
        return None
    step = float(np.median(np.abs(np.diff(np.sort(vals)))))
    es = float(np.median(np.diff(np.sort(elem_pos)))) if n_elem > 1 else gap
    k = max(1, int(round(gap / max(es, 1))))
    res = step / k
    v = X.to_value(cal, elem_pos)
    return [X.fmt_value(round(x / res) * res) for x in v]


def extract(chart_type, o1, o2, o3, o4, rgb, cfg=None):
    """Run the real-world layer. Returns a JSON-ready dict (see module docstring)."""
    cfg = cfg or {}
    H, W = rgb.shape[:2]
    tol = float(cfg.get("tol_px", 5.0)) * max(1.0, max(W, H) / 1000.0)
    notes, warns = [], []
    toks = _tokens((o3 or {}).get("items", []))
    lookup = _o4_pixel_lookup(o4)
    dets = (o2 or {}).get("detections", [])
    by = lambda c: [d for d in dets if d["class"] == c]
    bars_all, lines_all, pts_all = by("bar"), by("line"), by("data_point")
    title_box = (o4 or {}).get("chart_title_bbox")
    axis_title_ids = set()
    for bxt in ((o4 or {}).get("axis_title_bboxes") or {}).values():
        axis_title_ids |= {t["i"] for t in toks if np.abs(np.array([t["x0"], t["y0"], t["x1"], t["y1"]]) - np.asarray(bxt)).max() < 1}
    title_ids = set()
    if title_box is not None:
        title_ids = {t["i"] for t in toks if np.abs(np.array([t["x0"], t["y0"], t["x1"], t["y1"]]) - np.asarray(title_box)).max() < 1}
    toks_nt = [t for t in toks if t["i"] not in title_ids]

    # ---- R1 value-axis candidates
    vc = _axis_candidates(toks_nt, "vertical", tol, lookup, W, H)
    hc = _axis_candidates(toks_nt, "horizontal", tol, lookup, W, H)
    pick = lambda cands: cands[0] if cands and (cands[0]["n"] >= 3 or (cands[0]["n"] == 2 and len(cands) == 1)) else None
    vprim = pick(vc)
    vsec = None
    if vprim is not None:
        for c in vc[1:]:
            if c["n"] >= 3 and abs(c["side"] - vprim["side"]) > 0.4 * W:
                vsec = c; break
        if vsec is not None and vsec["side"] < vprim["side"]:      # with two value axes the left one is primary
            vprim, vsec = vsec, vprim
    hprim = pick(hc)

    # ---- R6 chart type vs detected elements
    ct, ct_note = chart_type, None
    nb, nl, npnt = len(bars_all), len(lines_all), len(pts_all)
    if ct in ("vertical_bar", "horizontal_bar") and nb == 0:
        if nl:
            ct = "line"
        elif npnt >= 3:
            ct = "scatter" if (hprim is not None and vprim is not None) else "dot"
    elif ct == "line" and nl == 0:
        if nb >= 2:
            ct = _bar_orientation(bars_all) or "vertical_bar"
            ct = ct if ct.endswith("bar") else f"{ct}_bar"
        elif npnt >= 2:
            ct = "line_points"
    elif ct in ("scatter", "dot") and npnt == 0:
        if nb >= 2:
            ct = (_bar_orientation(bars_all) or "vertical") + "_bar"
        elif nl:
            ct = "line"
    if ct in ("vertical_bar", "horizontal_bar") and (o1 or {}).get("source") == "O1 model":
        ori = _bar_orientation(bars_all)
        if ori and ct != f"{ori}_bar":
            ct = f"{ori}_bar"
    if ct != chart_type:
        ct_note = f"chart type changed from {chart_type} to {ct.replace('line_points', 'line (from data points)')}: O2 found " \
                  f"{nb} bars, {nl} lines, {npnt} data points"
        warns.append(ct_note[0].upper() + ct_note[1:] + ".")
    if ct == "horizontal_bar":
        vprim = vsec = None                 # numbers in a column here are printed bar values, not an axis
    if ct in ("vertical_bar", "line", "line_points", "dot") and hprim is not None and hprim["n"] < 3:
        hprim = None

    # ---- category labels and plot area
    used_ids = set()
    for c in (vprim, vsec, hprim):
        if c is not None:
            used_ids |= {t["i"] for t, k in zip(c["tokens"], c["mask"]) if k}
    vcol = [t for t, k in zip(vprim["tokens"], vprim["mask"]) if k] if vprim else None
    vscol = [t for t, k in zip(vsec["tokens"], vsec["mask"]) if k] if vsec else None
    hrow = [t for t, k in zip(hprim["tokens"], hprim["mask"]) if k] if hprim else None
    plot0 = _plot_area(W, H, vcol, vscol, hrow, None, None, title_box)
    cat_axis = {"vertical_bar": "horizontal", "line": "horizontal", "line_points": "horizontal", "dot": "horizontal",
                "horizontal_bar": "vertical"}.get(ct)
    cat = None
    elem_boxes, side_boxes = [], None
    if ct in ("vertical_bar", "horizontal_bar"):
        elem_boxes = [d["bbox"] for d in bars_all]
    elif ct in ("dot", "scatter", "line_points"):
        elem_boxes = [d["bbox"] for d in pts_all]
    elif ct == "line" and lines_all:
        side_boxes = [d["bbox"] for d in lines_all]
    if cat_axis:
        cat = _category_labels(o4, toks, cat_axis, used_ids if cat_axis == "vertical" else (used_ids - ({t["i"] for t in hrow} if hrow else set())),
                               plot0, W, H, elem_boxes, side_boxes,
                               axis_title_ids | title_ids | {t["i"] for c in vc for t in c["tokens"]})
    if ct == "scatter" and (vprim is None or hprim is None):
        # R5: scatter with a category axis
        cax = "vertical" if vprim is None else "horizontal"
        cat = _category_labels(o4, toks, cax, used_ids, plot0, W, H, elem_boxes)
        if cat is not None:
            ct, cat_axis = "categorical_scatter", cax
    title_is_category = False
    if cat is not None and title_ids & {t["i"] for t in cat["tokens"]}:
        title_is_category, title_box = True, None          # e.g. the top bar's label 'THURSDAY' taken as the title
        notes.append(f"'{(o4 or {}).get('chart_title')}' is a category label, not the chart title")
    ccol = cat["tokens"] if cat is not None and cat_axis == "vertical" else None
    crow = cat["tokens"] if cat is not None and cat_axis == "horizontal" else None
    plot = _plot_area(W, H, vcol, vscol, hrow, ccol, crow, title_box)
    cat_ids = {t["i"] for t in cat["tokens"]} if cat else set()

    # ---- calibrations (validated C2 rule on the selected ticks)
    axes = {}
    bg0, tm0 = _bg_colour(rgb, plot), _text_mask(rgb.shape, toks)
    if vprim is not None:
        axes["vertical"] = _fit(vprim, "vertical", tol, rgb, bg0, tm0, notes)
    if vsec is not None:
        axes["vertical_secondary"] = _fit(vsec, "vertical", tol, rgb, bg0, tm0, notes)
    if hprim is not None:
        axes["horizontal"] = _fit(hprim, "horizontal", tol, rgb, bg0, tm0, notes)
    if cat is not None and cat_axis == "horizontal" and hprim is not None and hprim.get("snapped") is not None:
        # numeric category labels that were snapped to tick marks: read the line / bars at the marks
        mp = {t["i"]: p for t, k, p in zip([t for t, k in zip(hprim["tokens"], hprim["mask"]) if k], [1] * 99, hprim["snapped"])}
        cat["pos"] = np.array([mp.get(t["i"], p) for t, p in zip(cat["tokens"], cat["pos"])])
    ok = lambda a: a in axes and axes[a]["status"] in ("linear", "log")
    if vsec is not None and ok("vertical_secondary"):
        notes.append(f"second value axis on the right ({axes['vertical_secondary']['vmin']:g} to {axes['vertical_secondary']['vmax']:g}) kept separate from the left axis")

    # ---- printed numbers that are not tick labels
    free_num = [t for t in toks_nt if t["num"] and t["i"] not in used_ids and t["i"] not in cat_ids and not t["tall"]
                and plot[0] - 8 <= t["cx"] <= plot[2] + 8 and plot[1] - 8 <= t["cy"] <= plot[3] + 8]
    pstats = {"n_found": len(free_num), "n_assigned": 0, "n_agree": 0, "n_disagree": 0}
    rows, series_info, elem_info, mode = [], [], {}, None
    conf_parts = []
    status = "ok"

    def cat_of(pos):
        if cat is None:
            return [None] * len(pos)
        lab, dist, gap = X._nearest(cat, pos)
        return X._gate(lab, dist, gap, 0.5)

    # ---------------------------------------------------------------- bars
    if ct in ("vertical_bar", "horizontal_bar"):
        horizontal = ct == "horizontal_bar"
        vax = "horizontal" if horizontal else "vertical"
        bars, drops = _filter_bars(bars_all, plot, toks, horizontal)
        mode = "bars"
        cal = axes.get(vax)
        calok = ok(vax)
        recs, drops2, bg, tm, z = _refine_bars(rgb, bars, horizontal, cal if calok else None, toks, plot, notes)
        drops.update(drops2)
        rec_new = _recover_bars(rgb, recs, horizontal, z, bg, tm, plot) if calok else []
        if cat is not None and len(cat["pos"]) >= 2:    # a recovered bar must sit among the category labels
            cg = float(np.median(np.diff(np.sort(cat["pos"]))))
            rec_new = [r for r in rec_new if cat["pos"].min() - 0.5 * cg <= r["cross"] <= cat["pos"].max() + 0.5 * cg]
        if rec_new:
            notes.append(f"{len(rec_new)} bar(s) that O2 missed recovered from the pixels")
        recs = sorted(recs + rec_new, key=lambda r: r["cross"])
        elem_info = {"o2_bars": nb, "kept": len(recs) - len(rec_new), "recovered": len(rec_new), "dropped": drops}
        if not recs:
            status = "no_elements"
        else:
            end = np.array([r["end"] for r in recs]); cpos = np.array([r["cross"] for r in recs])
            th = np.array([r["thick"] for r in recs]); base = np.array([r["base"] for r in recs])
            bars = []
            for r in recs:                          # boxes for label matching (refined geometry)
                lo_, hi_ = sorted([r["base"], r["end"]])
                bars.append({"bbox": [lo_, r["cross"] - r["thick"] / 2, hi_, r["cross"] + r["thick"] / 2] if horizontal
                             else [r["cross"] - r["thick"] / 2, lo_, r["cross"] + r["thick"] / 2, hi_]})
            B = np.array([b_["bbox"] for b_ in bars], float)
            est = X.to_value(cal, end) if calok else np.full(len(B), np.nan)
            lab = _assign_labels_bars(bars, free_num, horizontal, end)
            cats = cat_of(cpos)
            numcat = _numeric_category(cat, len(B), cpos, tol, cat_axis) if cat is not None else None
            if numcat is not None:
                cats = numcat; notes.append("category axis is numeric: each bar's category is read from its position")
            else:
                cats, nfill = _complete_sequence(list(cats))
                if nfill:
                    notes.append(f"{nfill} category label(s) OCR missed were filled in from the sequence")
            # multi-series (grouped) bars: colour of each bar
            cols = [r["colour"] if r["colour"] is not None else rgb[int(np.clip((b[1] + b[3]) / 2, 0, H - 1)), int(np.clip((b[0] + b[2]) / 2, 0, W - 1)), :3].astype(float)
                    for r, b in zip(recs, B)]
            for i in range(len(B)):
                pv = lab[i]["v"] if i in lab else None
                v, src = _merge_printed(float(est[i]) if np.isfinite(est[i]) else None, pv, cal if calok else None, pstats)
                if recs[i]["src"] == "recovered from pixels" and src == "calibrated":
                    src = "calibrated (bar recovered from pixels)"
                rows.append({"category": cats[i], "value": v, "source": src, "printed_value": pv,
                             "calibrated_value": float(est[i]) if np.isfinite(est[i]) else None,
                             "px_x": float(cpos[i] if not horizontal else end[i]), "px_y": float(end[i] if not horizontal else cpos[i])})
            if not calok and pstats["n_assigned"] < 0.5 * len(B):
                # no value axis and no printed values: report each bar's length relative to the longest one
                base_px = np.array([r["base"] for r in recs])
                ln = np.abs(end - base_px)
                if len(recs) >= 2 and ln.max() > 0:
                    mode, status = "bars_relative", "relative_only"
                    rows = [{"category": cats[i], "value": round(float(100 * ln[i] / ln.max()), 1),
                             "source": "relative length (% of the longest bar; no value axis)", "px_x": r_["px_x"], "px_y": r_["px_y"]}
                            for i, r_ in enumerate(rows)]
                    notes.append("no value axis or printed values could be read: bar lengths are given relative to the longest bar")
                else:
                    status = f"no_calibration:{vax}:{axes.get(vax, {}).get('status', 'no_ticks')}"
                    rows = []
            elif not calok:
                notes.append("no value axis could be calibrated: values are the numbers printed on the bars")
                rows = [r for r in rows if r["value"] is not None]
            conf_parts.append(cal["confidence"] if calok else 0.5)
            # series names for grouped bars: cluster bar colours when categories repeat
            if rows and cat is not None:
                ccount = Counter(r["category"] for r in rows if r["category"] is not None)
                if ccount and max(ccount.values()) > 1:
                    groups = []
                    for c in cols:
                        if not any(np.sqrt(((g - c) ** 2).sum()) < 50 for g in groups):
                            groups.append(c)
                    sid = [next(k for k, g in enumerate(groups) if np.sqrt(((g - c) ** 2).sum()) < 50) for c in cols]
                    ncat = len(ccount)
                    cover = [len({r["category"] for r, s_ in zip(rows, sid) if s_ == k and r["category"] is not None}) for k in range(len(groups))]
                    real_series = len(groups) >= 2 and sum(c_ >= 0.5 * ncat for c_ in cover) >= 2 and max(ccount.values()) <= len(groups)
                    if real_series and len(groups) <= 6:
                        names = _legend_by_swatch(rgb, toks, groups, used_ids | cat_ids | {t["i"] for t in lab.values()},
                                                  [b_["bbox"] for b_ in bars], plot)
                        for r, s in zip(rows, sid):
                            r["series"] = names[s]
                        series_info = [{"name": names[k], "colour": [float(v) for v in groups[k]]} for k in range(len(groups))]
                        notes.append(f"{len(groups)} bar series told apart by colour")

    # ---------------------------------------------------------------- lines
    elif ct in ("line", "line_points"):
        cal = axes.get("vertical"); calok = ok("vertical")
        mode = "line"
        if cat is None or not len(cat["pos"]):
            status = "no_category_labels"
        elif not calok:
            status = f"no_calibration:vertical:{axes.get('vertical', {}).get('status', 'no_ticks')}"
        else:
            xs = cat["pos"]
            traced = []
            if ct == "line":
                lb = [d["bbox"] for d in lines_all]
                traced, tdiag = trace_lines(rgb, plot, xs, toks, lb)
                elem_info = {"o2_lines": nl, "series_traced": len(traced), "trace": tdiag}
            if not traced and pts_all:
                pts, drops = _filter_points(pts_all, plot, rgb)
                P = np.array([[(d["bbox"][0] + d["bbox"][2]) / 2, (d["bbox"][1] + d["bbox"][3]) / 2] for d in pts])
                ys = np.full(len(xs), np.nan)
                for i, x in enumerate(xs):
                    k = np.argmin(np.abs(P[:, 0] - x))
                    if abs(P[k, 0] - x) < 0.3 * (np.median(np.diff(np.sort(xs))) if len(xs) > 1 else 50):
                        ys[i] = P[k, 1]
                traced = [{"colour": None, "ys": ys, "coverage": float(np.isfinite(ys).mean())}]
                notes.append("line read from the detected data points")
                elem_info.update({"o2_points": npnt, "points_kept": len(pts)})
            if not traced:
                status = "no_line_found"
            else:
                cols = [np.asarray(s["colour"]) for s in traced if s["colour"] is not None]
                # O4 sometimes calls a legend entry an axis title; with one line, an axis title next to it is just a title
                excl = used_ids | cat_ids | (axis_title_ids if len(cols) < 2 else set())
                if len(cols) < 2:                   # one line: ignore words in the axis-label zones (left of / below the plot)
                    excl |= {t["i"] for t in toks if t["x1"] <= plot[0] + 2 or t["y0"] >= plot[3] - 2}
                excl |= {t["i"] for t in free_num}
                leg = _legend_entries(rgb, toks, cols, excl, allow_numbers=len(cols) >= 2) if cols else {}
                for si, s in enumerate(traced):
                    name = _clean_legend_text(leg[si][0]["text"]) if si in leg else (f"series {si + 1}" if len(traced) > 1 else "series 1")
                    series_info.append({"name": name, "colour": s["colour"], "coverage": round(s["coverage"], 3)})
                allp = [(si, i) for si, s in enumerate(traced) for i in range(len(xs)) if np.isfinite(s["ys"][i])]
                px = np.array([xs[i] for si, i in allp]); py = np.array([traced[si]["ys"][i] for si, i in allp])
                lab = _assign_labels_points(px, py, free_num) if len(px) else {}
                est = X.to_value(cal, py)
                for k, (si, i) in enumerate(allp):
                    pv = lab[k]["v"] if k in lab else None
                    v, src = _merge_printed(float(est[k]), pv, cal, pstats)
                    rows.append({"series": series_info[si]["name"], "x": cat["text"][i], "y": v, "source": src,
                                 "printed_value": pv, "calibrated_value": float(est[k]), "px_x": float(xs[i]), "px_y": float(py[k])})
                found = len(allp) / max(len(xs) * len(traced), 1)
                conf_parts += [cal["confidence"], 0.5 + 0.5 * found]
                if len(traced) > 1:
                    notes.append(f"{len(traced)} lines found and read separately")
                kept_b, _ = _filter_bars(bars_all, plot, toks, False) if bars_all else ([], {})
                if len(kept_b) >= 2:
                    notes.append(f"{len(kept_b)} bars were also detected (combination chart); only the line is read here")

    # ---------------------------------------------------------------- points
    elif ct in ("scatter", "dot", "categorical_scatter"):
        pts, drops = _filter_points(pts_all, plot, rgb)
        elem_info = {"o2_points": npnt, "kept": len(pts), "dropped": drops}
        if not pts:
            status = "no_elements"
        else:
            P = np.array([[(d["bbox"][0] + d["bbox"][2]) / 2, (d["bbox"][1] + d["bbox"][3]) / 2] for d in pts])
            psize = float(np.median([min(d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]) for d in pts]))
            if ct == "scatter" and _is_stacked(P, psize):
                ct = "dot"
                notes.append("the points stand in evenly spaced columns: read as a dot plot (dots counted per column)")
                if hprim is not None:
                    tk = [t for t, k in zip(hprim["tokens"], hprim["mask"]) if k]
                    tk = sorted(tk, key=lambda t: _pixel_of(t, "horizontal", lookup))
                    cat = {"pos": np.array([_pixel_of(t, "horizontal", lookup) for t in tk]), "text": [t["text"] for t in tk], "tokens": tk}
            if ct == "scatter":
                mode = "scatter"
                if not (ok("horizontal") and ok("vertical")):
                    bad = "horizontal" if not ok("horizontal") else "vertical"
                    status = f"no_calibration:{bad}:{axes.get(bad, {}).get('status', 'no_ticks')}"
                else:
                    vx, vy = X.to_value(axes["horizontal"], P[:, 0]), X.to_value(axes["vertical"], P[:, 1])
                    for i in np.argsort(P[:, 0]):
                        rows.append({"x": float(vx[i]), "y": float(vy[i]), "px_x": float(P[i, 0]), "px_y": float(P[i, 1])})
                    conf_parts += [axes["horizontal"]["confidence"], axes["vertical"]["confidence"]]
            elif ct == "categorical_scatter":
                mode = "categorical_scatter"
                vax = "horizontal" if cat_axis == "vertical" else "vertical"
                if not ok(vax):
                    status = f"no_calibration:{vax}:{axes.get(vax, {}).get('status', 'no_ticks')}"
                else:
                    val = X.to_value(axes[vax], P[:, 0] if vax == "horizontal" else P[:, 1])
                    cats = cat_of(P[:, 1] if cat_axis == "vertical" else P[:, 0])
                    # series by marker centre colour (filled vs hollow markers, colours)
                    cc = [np.median(rgb[max(int(y) - 1, 0):int(y) + 2, max(int(x) - 1, 0):int(x) + 2, :3].reshape(-1, 3), 0) for x, y in P]
                    groups = []
                    for c in cc:
                        if not any(np.sqrt(((g - c) ** 2).sum()) < 80 for g in groups):
                            groups.append(c)
                    sid = [int(np.argmin([np.sqrt(((g - c) ** 2).sum()) for g in groups])) for c in cc]
                    names = {k: f"series {k + 1}" for k in range(len(groups))}
                    if 1 < len(groups) <= 6:
                        leg = _legend_entries(rgb, toks, groups, used_ids | cat_ids | {t["i"] for t in free_num})
                        for k in leg:
                            names[k] = _clean_legend_text(leg[k][0]["text"])
                        # hollow markers (centre = background) take the remaining legend entry, if exactly one is left
                        rest = [k for k in range(len(groups)) if k not in leg]
                        if len(rest) == 1 and leg:
                            # a hollow marker's centre is the background colour, so it cannot be matched by colour:
                            # give it the one other text that has a marker of any kind beside it, near the found entries
                            ink_c = [np.array([0.0, 0.0, 0.0])]
                            taken = {leg[k][0]["i"] for k in leg}
                            near = [tk for tk in toks if tk["i"] not in (used_ids | cat_ids | taken) and not tk["num"]
                                    and len(tk["text"]) >= 3 and any(abs(tk["x0"] - leg[k][0]["x0"]) < 3 * max(tk["h"], 8) for k in leg)
                                    and any(abs(tk["cy"] - leg[k][0]["cy"]) < 3 * max(tk["h"], 8) for k in leg)]
                            if len(near) == 1:
                                names[rest[0]] = _clean_legend_text(near[0]["text"])
                    series_info = [{"name": names[k], "colour": [float(v) for v in groups[k]]} for k in range(len(groups))]
                    order = np.argsort(P[:, 1] if cat_axis == "vertical" else P[:, 0])
                    for i in order:
                        rows.append({"series": names[sid[i]], "category": cats[i], "value": float(val[i]),
                                     "px_x": float(P[i, 0]), "px_y": float(P[i, 1])})
                    notes.append("scatter plot with a category axis: each point is read as (category, value)")
                    conf_parts.append(axes[vax]["confidence"])
            else:  # dot
                cats = cat_of(P[:, 0])
                cnt = Counter(c for c in cats if c is not None)
                many = sum(1 for v in cnt.values() if v > 2)
                share = sum(c is not None for c in cats) / max(len(cats), 1)
                if ok("vertical") and cat is not None and share >= 0.5 and many <= 0.2 * len(cnt):
                    mode = "dot_value"
                    val = X.to_value(axes["vertical"], P[:, 1])
                    for i in np.argsort(P[:, 0]):
                        rows.append({"category": cats[i], "value": float(val[i]), "px_x": float(P[i, 0]), "px_y": float(P[i, 1])})
                    notes.append("dot plot with a numeric value axis: each dot's height is read as its value "
                                 "(Benetech dot charts count dots instead)")
                    conf_parts.append(axes["vertical"]["confidence"])
                else:
                    mode = "dot_count"
                    rows = _count_stacks(rgb, P, [d["bbox"] for d in pts], plot, toks, cat, cat_of, notes) if cat is not None else []
                    known = np.mean([r["category"] is not None for r in rows]) if rows else 0.0
                    if known < 0.5:                       # mostly unlabelled columns: not a readable dot plot
                        status = "no_calibration:horizontal:few_category_labels"; rows = []
                    else:
                        conf_parts.append(0.5 + 0.5 * known)
    else:
        status = "unsupported_chart_type"

    # ---- R7 nothing readable: list the printed numbers
    if status not in ("ok", "relative_only") or not rows:
        strong = set()
        for c in (vprim, vsec, hprim):
            if c is not None and c["n"] >= 3:
                strong |= {t["i"] for t, k in zip(c["tokens"], c["mask"]) if k}
        printed = [t for t in toks_nt if t["num"] and not t["tall"] and t["i"] not in strong]
        if printed:
            words = [t for t in toks_nt if not t["num"] and len(t["text"]) >= 3]
            rows = []
            for t in sorted(printed, key=lambda t: (t["cy"], t["cx"])):
                near = min(words, key=lambda w: math.hypot(w["cx"] - t["cx"], w["cy"] - t["cy"]), default=None)
                rows.append({"text": t["text"], "value": t["v"], "near_text": near["text"] if near else None,
                             "px_x": t["cx"], "px_y": t["cy"]})
            notes.append(f"values could not be read ({status}); the numbers printed on the image are listed instead"
                         + (" (no value axis was found: this may be an infographic)" if not any(ok(a) for a in axes) else ""))
            mode, status = "printed_values", "no_axes:printed_values"

    if status == "ok" and not rows:
        status = "no_data"
    # ---- confidence (heuristic; not yet validated on real charts)
    conf = min(conf_parts) if conf_parts and status == "ok" else 0.0
    if status == "ok" and rows:
        cat_rows = [r for r in rows if "category" in r or "x" in r]
        if cat_rows and mode not in ("scatter",):
            known = np.mean([(r.get("category", r.get("x")) is not None) for r in cat_rows])
            conf *= 0.5 + 0.5 * known
        if pstats["n_assigned"] >= 2:
            agree = pstats["n_agree"] / pstats["n_assigned"]
            conf = max(conf, 0.9 * agree) if agree >= 0.8 else conf * (0.5 + 0.5 * agree)
    if pstats["n_disagree"]:
        warns.append(f"{pstats['n_disagree']} printed value label(s) disagree with the axis reading; the axis reading was kept.")
    res = {"version": __version__, "status": status, "chart_type": ct, "chart_type_input": chart_type, "mode": mode,
           "tolerance_px": round(tol, 2), "plot_area": [round(v, 1) for v in plot],
           "axes": {k: _clean_cal(v) for k, v in axes.items()},
           "category_labels": cat["text"] if cat else None, "elements": elem_info, "series": series_info,
           "printed_labels": pstats, "rows": [_clean_row(r) for r in rows], "confidence": round(float(conf), 4),
           "notes": notes, "warnings": warns}
    title = None if title_is_category else (o4 or {}).get("chart_title")
    if title and math.isfinite(_pnum(title)):
        notes.append(f"'{title}' is a number, not a chart title"); title = None
    names = {s_["name"] for s_ in series_info}
    if title and _clean_legend_text(title) in names:
        notes.append(f"'{title}' is a legend entry, not the chart title")
        title = None
    res["chart_title"] = title
    res["description"] = describe(res, title)
    return res


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _clean_cal(c):
    return {k: (_clean(v) if not isinstance(v, list) else v) for k, v in c.items()}


def _clean_row(r):
    return {k: _clean(v) for k, v in r.items()}


def describe(res, title=None):
    """Plain-language description for screen readers."""
    ct = res["chart_type"]
    nice = {"vertical_bar": "Vertical bar", "horizontal_bar": "Horizontal bar", "line": "Line", "line_points": "Line",
            "scatter": "Scatter", "categorical_scatter": "Dot (category) ", "dot": "Dot"}.get(ct, ct)
    head = f"{nice.strip()} chart" + (f" titled '{title}'" if title else "")
    rows, mode = res["rows"], res["mode"]
    fv = X.fmt_value
    if res["status"] == "no_axes:printed_values":
        vals = ", ".join(r["text"] + (f" ({r['near_text']})" if r.get("near_text") else "") for r in rows[:12])
        return f"{head}. No value axis was found; numbers printed on the image: {vals}."
    if res["status"] == "relative_only" and rows:
        parts = ", ".join(f"{r['category'] or f'bar {k + 1}'} {r['value']:g}%" for k, r in enumerate(rows[:15]))
        return (f"{head} with {len(rows)} bars. No value axis or printed values could be read, so only relative lengths "
                f"are given (longest bar = 100%): {parts}.")
    if res["status"] != "ok" or not rows:
        return f"{head}. The data values could not be extracted reliably ({res['status']})."
    if mode == "bars":
        v = np.array([r["value"] if r["value"] is not None else np.nan for r in rows], float)
        if not np.isfinite(v).any():
            return f"{head}. Bars were found but no values could be read."
        lab = lambda k: rows[k]["category"] or f"bar {k + 1}"
        i, j = int(np.nanargmax(v)), int(np.nanargmin(v))
        ns = len({r.get("series") for r in rows if r.get("series")})
        ser = f" in {ns} series" if ns > 1 else ""
        return f"{head} with {len(rows)} bars{ser}. Highest: {lab(i)} ({fv(v[i])}); lowest: {lab(j)} ({fv(v[j])})."
    if mode == "line":
        parts = []
        for s in res["series"]:
            pts = [r for r in rows if r["series"] == s["name"]]
            if not pts:
                continue
            v = np.array([p["y"] for p in pts]); i, j = int(np.argmax(v)), int(np.argmin(v))
            trend = "rises" if v[-1] > v[0] else "falls" if v[-1] < v[0] else "is flat"
            nm = f"'{s['name']}'" if len(res["series"]) > 1 else "The line"
            parts.append(f"{nm} has {len(pts)} points from {fv(v[j])} (at {pts[j]['x']}) to {fv(v[i])} (at {pts[i]['x']}) and {trend} overall")
        return f"{head} with {len(res['series'])} line{'s' if len(res['series']) > 1 else ''}. " + "; ".join(parts) + "."
    if mode == "scatter":
        x = np.array([r["x"] for r in rows]); y = np.array([r["y"] for r in rows])
        rr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else math.nan
        rel = ("no clear linear relationship" if not math.isfinite(rr) or abs(rr) < 0.3 else
               f"a {'strong' if abs(rr) >= 0.7 else 'moderate'} {'positive' if rr > 0 else 'negative'} relationship (r = {rr:.2f})")
        return f"{head} with {len(rows)} points. x from {fv(x.min())} to {fv(x.max())}; y from {fv(y.min())} to {fv(y.max())}; {rel}."
    if mode in ("categorical_scatter", "dot_value"):
        v = np.array([r["value"] for r in rows]); i, j = int(np.argmax(v)), int(np.argmin(v))
        ns = len({r.get("series") for r in rows if r.get("series")})
        ser = f" in {ns} series" if ns > 1 else ""
        return (f"{head} with {len(rows)} points{ser} over {len({r['category'] for r in rows})} categories. "
                f"Highest: {rows[i]['category']} ({fv(v[i])}); lowest: {rows[j]['category']} ({fv(v[j])}).")
    if mode == "dot_count":
        c = [r["count"] for r in rows]; i, j = int(np.argmax(c)), int(np.argmin(c))
        lab = lambda k: rows[k]["category"] if rows[k]["category"] is not None else f"column {k + 1}"
        return f"{head} with {len(rows)} categories and {sum(c)} dots. Most: {lab(i)} ({c[i]}); fewest: {lab(j)} ({c[j]})."
    return head + "."
