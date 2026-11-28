"""
o5_extractor.py  -  Objective 5: pixel-to-value calibration and chart data extraction.

One library used three ways:
  1. the O5 notebook's oracle evaluation (ground-truth ticks + ground-truth visual elements),
  2. the O5 notebook's sensitivity / semi-oracle evaluations (perturbed or detected inputs),
  3. the integrated O1 -> O2 -> O3 -> O4 -> O5 pipeline (call extract_chart with O4 ticks and O2 elements).

Input conventions (all pixel coordinates in ORIGINAL image space):
  ticks    = {"horizontal": {"pos": [x pixels], "text": [label strings], "val": optional parsed values},
              "vertical":   {"pos": [y pixels], "text": [...], "val": ...}}
             'horizontal' = the axis whose labels run along a row (usually the x axis),
             'vertical'   = the axis whose labels run along a column (usually the y axis).
  elements = {"bars":   {"x0": [...], "y0": [...], "width": [...], "height": [...]}}      for bar charts
             {"points": {"x": [...], "y": [...], "group": [...] (optional)}}                for line / scatter / dot
"""
import re
import math
from collections import Counter, defaultdict, deque

import numpy as np

__version__ = "1.0.0"

CHART_TYPES = ("vertical_bar", "horizontal_bar", "line", "scatter", "dot")
VALUE_AXES = {"vertical_bar": ("vertical",), "line": ("vertical",), "horizontal_bar": ("horizontal",),
              "scatter": ("horizontal", "vertical"), "dot": ()}
CATEGORY_AXIS = {"vertical_bar": "horizontal", "line": "horizontal", "dot": "horizontal",
                 "horizontal_bar": "vertical", "scatter": None}
ELEMENT_KEY = {"vertical_bar": "bars", "horizontal_bar": "bars", "line": "lines",
               "scatter": "scatter points", "dot": "dot points"}   # key in the annotation 'visual-elements'

# =====================================================================================================
# A. NUMERIC PARSING OF TICK LABELS
# =====================================================================================================
_MINUS = {ord(c): "-" for c in "−‒–—﹣－"}
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUPPOW = re.compile("^(.*?)10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)$")
_SPACES = re.compile(r"[\s   ]+")
_CURRENCY = "$€£¥₹₩"
_SUFFIX = {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12, "tn": 1e12,
           "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_NUM = r"(?:\d+\.?\d*|\.\d+)"
RE_PLAIN = re.compile(rf"^{_NUM}(?:e[-+]?\d+)?$")
RE_THOUS = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
RE_THOUS_SP = re.compile(r"^\d{1,3}(?: \d{3})+(?:\.\d+)?$")
RE_EU_THOUS = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
RE_SUFFIX = re.compile(rf"^({_NUM})\s*([a-z]+)$")
RE_POW = re.compile(rf"^(?:({_NUM})\s*[x×*·]\s*)?10\s*\^\s*\(?([-+]?\d+)\)?$")
RE_DATE = re.compile(r"^\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}$|^\d{1,2}/\d{1,2}$")
RE_RANGE = re.compile(r"^-?\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?$")
RE_COMMA_DEC = re.compile(r"^\d+,\d+$")


def parse_chart_number(text):
    """Parse one tick label. Returns (value, kind).
    kind is how the label was read ('plain', 'thousands', 'suffix', 'sci', 'power10', 'eu_thousands', with
    '+percent', '+currency', '+paren_neg' flags) or, when value is nan, why it was rejected
    ('empty', 'text', 'alphanumeric', 'date_like', 'range_like', 'ambiguous_comma', 'other').
    Dates, ranges and ambiguous decimal commas are deliberately NOT read as numbers."""
    if text is None:
        return math.nan, "empty"
    s = _SPACES.sub(" ", str(text)).strip()
    if not s:
        return math.nan, "empty"
    s = s.translate(_MINUS)
    m = _SUPPOW.match(s)
    if m:
        s = m.group(1) + "10^" + m.group(2).translate(_SUP)
    flags, sign = [], 1.0
    if len(s) > 2 and s[0] == "(" and s[-1] == ")":
        s, sign = s[1:-1].strip(), -1.0
        flags.append("paren_neg")
    if s[:1] in "+-":
        sign *= -1.0 if s[0] == "-" else 1.0
        s = s[1:].strip()
    if s[:1] and s[0] in _CURRENCY:
        s = s[1:].strip(); flags.append("currency")
        if s[:1] in "+-":
            sign *= -1.0 if s[0] == "-" else 1.0
            s = s[1:].strip()
    if s.endswith("%"):
        s = s[:-1].strip(); flags.append("percent")
    if s[-1:] and s[-1] in _CURRENCY:
        s = s[:-1].strip(); flags.append("currency")
    sl = s.lower()
    v, kind = None, None
    if RE_PLAIN.match(sl):
        v, kind = float(sl), ("sci" if "e" in sl else "plain")
    elif RE_THOUS.match(sl):
        v, kind = float(sl.replace(",", "")), "thousands"
    elif RE_THOUS_SP.match(sl):
        v, kind = float(sl.replace(" ", "")), "thousands"
    elif RE_EU_THOUS.match(sl):
        v, kind = float(sl.replace(".", "")), "eu_thousands"
    else:
        mp = RE_POW.match(sl)
        if mp:
            v, kind = (float(mp.group(1)) if mp.group(1) else 1.0) * 10.0 ** int(mp.group(2)), "power10"
        else:
            ms = RE_SUFFIX.match(sl)
            if ms and ms.group(2) in _SUFFIX:
                v, kind = float(ms.group(1)) * _SUFFIX[ms.group(2)], "suffix"
    if v is None or not math.isfinite(v):
        raw = str(text).strip()
        if RE_DATE.match(sl):
            return math.nan, "date_like"
        if RE_RANGE.match(sl):
            return math.nan, "range_like"
        if RE_COMMA_DEC.match(sl):
            return math.nan, "ambiguous_comma"
        has_d, has_a = any(c.isdigit() for c in raw), any(c.isalpha() for c in raw)
        return math.nan, ("alphanumeric" if has_d and has_a else "text" if has_a else "other")
    return sign * v, "+".join([kind] + flags)


_S2_CLEAN = re.compile(r"[%$€£\s]")
_S2_NUM = re.compile(r"^([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(k|m|b|bn|t)?$", re.I)
_S2_MULT = {"k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12}


def parse_stage2(text):
    """Exact scalar re-implementation of the O5 Stage 2 'suffix-aware' parser (kept for reproduction)."""
    if text is None:
        return math.nan
    c = _S2_CLEAN.sub("", str(text).replace("−", "-").replace(",", ""))
    m = _S2_NUM.match(c)
    if not m:
        return math.nan
    return float(m.group(1)) * (_S2_MULT[m.group(2).lower()] if m.group(2) else 1.0)


# =====================================================================================================
# B. AXIS CALIBRATION
# =====================================================================================================
def _lsq(x, y):
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    if sxx <= 1e-12:
        return math.nan, math.nan
    a = ((x - xm) * (y - ym)).sum() / sxx
    return a, ym - a * xm


def _px_res(p, t, a, b):
    return np.abs(p - (t - b) / a)


def _fit_px(p, t, tol_px, robust):
    """Least-squares line t = a*p + b judged by its residual in PIXELS. Optionally drop one outlier tick."""
    a, b = _lsq(p, t)
    if not (math.isfinite(a) and abs(a) > 1e-15):
        return None
    r = _px_res(p, t, a, b)
    best = (a, b, float(r.max()), np.ones(len(p), bool))
    if best[2] <= tol_px or not robust or len(p) < 4:
        return best
    for i in range(len(p)):                       # leave-one-out: which single tick explains the misfit?
        k = np.ones(len(p), bool); k[i] = False
        a2, b2 = _lsq(p[k], t[k])
        if not (math.isfinite(a2) and abs(a2) > 1e-15):
            continue
        mr = float(_px_res(p[k], t[k], a2, b2).max())
        if mr < best[2]:
            best = (a2, b2, mr, k)
    return best


def _empty_cal(axis, status, n_labels, n_numeric):
    return {"axis": axis, "status": status, "scale": None, "a": math.nan, "b": math.nan,
            "n_labels": int(n_labels), "n_numeric": int(n_numeric), "n_used": 0, "max_px_res": math.nan,
            "outlier_removed": False, "reversed": False, "pos_min": math.nan, "pos_max": math.nan,
            "vmin": math.nan, "vmax": math.nan, "confidence": 0.0, "dropped_tick": -1}


def fit_axis(pos, vals, axis, n_labels=None, rule="pixel", tol_px=1.5, tol_rel=0.005, robust=True,
             allow_log=True, log_min_ratio=10.0):
    """Calibrate one axis from its tick labels.
    rule='stage2': exact Stage 2 rule (worst residual <= tol_rel of the value span; log only if linear fails).
    rule='pixel' : worst residual, converted to PIXELS, <= tol_px (independent of axis length and value scale);
                   robust=True allows ONE outlier tick to be dropped when >= 4 numeric ticks remain >= 3;
                   log is tried only if linear fails, needs >= 3 positive ticks spanning >= log_min_ratio.
    Returns a dict; status is 'linear' / 'log' on success, else 'no_ticks' / 'not_numeric' / 'unfit'."""
    pos = np.asarray(pos, float); vals = np.asarray(vals, float)
    n_labels = len(pos) if n_labels is None else int(n_labels)
    ok = np.isfinite(pos) & np.isfinite(vals)
    p, v = pos[ok], vals[ok]
    if n_labels == 0:
        return _empty_cal(axis, "no_ticks", 0, 0)
    if len(v) < 2 or len(v) < 0.5 * n_labels:
        return _empty_cal(axis, "not_numeric", n_labels, len(v))
    out = _empty_cal(axis, "unfit", n_labels, len(v))
    chosen = None
    if rule == "stage2":
        a, b = _lsq(p, v); span = v.max() - v.min()
        if math.isfinite(a) and span > 0 and np.abs(v - (a * p + b)).max() / span <= tol_rel:
            chosen = ("linear", a, b, np.ones(len(p), bool))
        elif allow_log and v.min() > 0:
            lv = np.log10(v); a2, b2 = _lsq(p, lv); lspan = lv.max() - lv.min()
            if math.isfinite(a2) and lspan > 0 and np.abs(lv - (a2 * p + b2)).max() / lspan <= tol_rel:
                chosen = ("log", a2, b2, np.ones(len(p), bool))
    else:
        f = _fit_px(p, v, tol_px, robust)
        if f is not None and f[2] <= tol_px:
            chosen = ("linear",) + (f[0], f[1], f[3])
        elif allow_log and len(v) >= 3 and v.min() > 0 and v.max() / v.min() >= log_min_ratio:
            f2 = _fit_px(p, np.log10(v), tol_px, robust)
            if f2 is not None and f2[2] <= tol_px:
                chosen = ("log",) + (f2[0], f2[1], f2[3])
        if chosen is None and f is not None:
            out["max_px_res"] = f[2]
    if chosen is None:
        return out
    scale, a, b, keep = chosen
    t = v if scale == "linear" else np.log10(v)
    if not (math.isfinite(a) and abs(a) > 1e-15):
        return out
    mpr = float(_px_res(p[keep], t[keep], a, b).max())
    n_used = int(keep.sum())
    rev = bool(a > 0) if axis == "vertical" else bool(a < 0)
    fit_q = 1.0 - 0.5 * min(mpr / max(tol_px, 1e-9), 1.0)
    n_q = min(1.0, (n_used - 1) / 3.0)
    conf = fit_q * n_q * (len(v) / n_labels) * (0.8 if n_used < len(v) else 1.0) * (0.9 if scale == "log" else 1.0)
    out.update(status=scale, scale=scale, a=float(a), b=float(b), n_used=n_used, max_px_res=mpr,
               outlier_removed=bool(n_used < len(v)), reversed=rev, pos_min=float(p.min()), pos_max=float(p.max()),
               vmin=float(v.min()), vmax=float(v.max()), confidence=float(conf),
               dropped_tick=int(np.flatnonzero(~keep)[0]) if n_used < len(v) else -1)
    return out


def to_value(cal, px):
    px = np.asarray(px, float)
    if cal["status"] == "linear":
        return cal["a"] * px + cal["b"]
    if cal["status"] == "log":
        return 10.0 ** (cal["a"] * px + cal["b"])
    return np.full(px.shape, np.nan)


def zero_pixel(cal):
    if cal["status"] == "linear" and math.isfinite(cal["a"]) and cal["a"] != 0:
        return -cal["b"] / cal["a"]
    return math.nan


def loto_errors(pos, vals, cal):
    """Leave-one-tick-out check of a LINEAR calibration: |value error| / value span for each used tick,
    computed in closed form (residual / (1 - leverage)). Needs >= 3 ticks."""
    if cal["status"] != "linear":
        return np.array([])
    p = np.asarray(pos, float); v = np.asarray(vals, float)
    ok = np.isfinite(p) & np.isfinite(v); p, v = p[ok], v[ok]
    if cal.get("dropped_tick", -1) >= 0:            # leave out the tick the robust fit rejected
        k = np.ones(len(p), bool); k[cal["dropped_tick"]] = False; p, v = p[k], v[k]
    if len(p) < 3:
        return np.array([])
    a, b = _lsq(p, v)
    pm = p.mean(); sxx = ((p - pm) ** 2).sum(); span = v.max() - v.min()
    if not math.isfinite(a) or sxx <= 0 or span <= 0:
        return np.array([])
    h = 1.0 / len(p) + (p - pm) ** 2 / sxx
    r = v - (a * p + b)
    return np.abs(r / np.clip(1.0 - h, 1e-9, None)) / span


# =====================================================================================================
# C. CHART-SPECIFIC EXTRACTION
# =====================================================================================================
def norm_text(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def _nearest(tk, px):
    """Nearest tick label for each pixel. Returns (labels list or None, distance array, median label gap)."""
    if tk is None or len(tk["pos"]) == 0:
        return None, None, math.nan
    pos = np.asarray(tk["pos"], float); px = np.asarray(px, float)
    d = np.abs(pos[None, :] - px[:, None])
    j = d.argmin(1)
    sp = np.sort(pos); gap = float(np.median(np.diff(sp))) if len(sp) > 1 else math.nan
    return [tk["text"][i] for i in j], d[np.arange(len(px)), j], gap


def _ambiguity(dist, gap):
    if dist is None or len(dist) == 0 or not math.isfinite(gap) or gap <= 0:
        return 0.0
    return float(np.mean(dist > 0.5 * gap))


def _extrapolation(cal, px):
    if cal["status"] not in ("linear", "log") or len(px) == 0:
        return 0.0
    span = max(cal["pos_max"] - cal["pos_min"], 1.0)
    out = (np.asarray(px) < cal["pos_min"] - 0.1 * span) | (np.asarray(px) > cal["pos_max"] + 0.1 * span)
    return float(out.mean())


DEFAULT_CFG = {"rule": "pixel", "tol_px": 1.5, "tol_rel": 0.005, "robust": True, "allow_log": True,
               "log_min_ratio": 10.0, "bar_rule": "far", "parser": "new", "cat_gate": 0.5}


def _gate(cats, dist, gap, gate):
    """Keep a category only if the element is within gate x (median gap between labels) of that label;
    otherwise the category is unknown (None) rather than silently wrong (e.g. when a label was not detected)."""
    if cats is None or not gate or not math.isfinite(gap) or gap <= 0:
        return cats
    return [c if d <= gate * gap else None for c, d in zip(cats, dist)]


def _tick_values(tk, parser):
    if tk is None:
        return None
    if tk.get("val") is not None:
        return np.asarray(tk["val"], float)
    f = parse_stage2 if parser == "stage2" else (lambda s: parse_chart_number(s)[0])
    return np.array([f(t) for t in tk["text"]], float)


def calibrate(ticks, axis, cfg):
    tk = (ticks or {}).get(axis)
    if tk is None or len(tk["pos"]) == 0:
        return _empty_cal(axis, "no_ticks", 0, 0)
    vals = _tick_values(tk, cfg.get("parser", "new"))
    return fit_axis(tk["pos"], vals, axis, n_labels=len(tk["pos"]), rule=cfg["rule"], tol_px=cfg["tol_px"],
                    tol_rel=cfg["tol_rel"], robust=cfg["robust"], allow_log=cfg["allow_log"],
                    log_min_ratio=cfg["log_min_ratio"])


def _bar_end(lo, hi, cal, rule):
    """lo/hi: the two bar edges along the value axis (top/bottom or left/right in pixels).
    'far'        : the edge farther from the zero line; top/right edge when there is no zero (log axes)  [fixed]
    'far_stage2' : the Stage 2 behaviour (falls back to the 'hi' edge = bottom of a vertical bar on log axes)
    'top'        : always top (vertical bars) / right (horizontal bars)."""
    z = zero_pixel(cal)
    if rule == "top":
        return None
    if not math.isfinite(z):
        return None if rule == "far" else hi
    return np.where(np.abs(lo - z) >= np.abs(hi - z), lo, hi)


def extract_chart(chart_type, ticks, elements, cfg=None, titles=None):
    """Run O5 on one chart. Returns a dict with status ('ok' or a failure reason), per-axis calibration,
    extracted records (in element order), image-level confidence and diagnostics."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    res = {"chart_type": chart_type, "status": "ok", "axes": {}, "records": [], "confidence": 0.0,
           "diagnostics": {}, "titles": titles or {}}
    if chart_type not in CHART_TYPES:
        res["status"] = "unsupported_chart_type"; return res
    for ax in VALUE_AXES[chart_type]:
        res["axes"][ax] = calibrate(ticks, ax, cfg)
    elements = elements or {}
    conf_parts, amb, extra = [], 0.0, 0.0
    if chart_type in ("vertical_bar", "horizontal_bar"):
        b = elements.get("bars")
        if b is None or len(b["x0"]) == 0:
            res["status"] = "no_elements"; return res
        x0, y0 = np.asarray(b["x0"], float), np.asarray(b["y0"], float)
        w, h = np.asarray(b["width"], float), np.asarray(b["height"], float)
        vax = "vertical" if chart_type == "vertical_bar" else "horizontal"
        cal = res["axes"][vax]
        if cal["status"] not in ("linear", "log"):
            res["status"] = f"no_calibration:{vax}:{cal['status']}"; return res
        if chart_type == "vertical_bar":
            end = _bar_end(y0, y0 + h, cal, cfg["bar_rule"])
            end = y0 if end is None else end
            cat_px, cax = x0 + w / 2, "horizontal"
        else:
            end = _bar_end(x0 + w, x0, cal, cfg["bar_rule"]) if cfg["bar_rule"] != "far_stage2" else _bar_end(x0, x0 + w, cal, "far_stage2")
            end = x0 + w if end is None else end
            cat_px, cax = y0 + h / 2, "vertical"
        vals = to_value(cal, end)
        cats, dist, gap = _nearest((ticks or {}).get(cax), cat_px)
        amb, extra = _ambiguity(dist, gap), _extrapolation(cal, end)
        cats = _gate(cats, dist, gap, cfg.get("cat_gate"))
        for i in range(len(vals)):
            res["records"].append({"elem": i, "category": None if cats is None else cats[i],
                                   "value": float(vals[i]), "px": float(end[i])})
        conf_parts.append(cal["confidence"])
        if cats is None:
            conf_parts.append(0.5)
    else:
        P = elements.get("points")
        if P is None or len(P["x"]) == 0:
            res["status"] = "no_elements"; return res
        px, py = np.asarray(P["x"], float), np.asarray(P["y"], float)
        grp = np.asarray(P.get("group", np.zeros(len(px))), int) if P.get("group") is not None else np.zeros(len(px), int)
        if chart_type == "line":
            cal = res["axes"]["vertical"]
            if cal["status"] not in ("linear", "log"):
                res["status"] = f"no_calibration:vertical:{cal['status']}"; return res
            vals = to_value(cal, py)
            cats, dist, gap = _nearest((ticks or {}).get("horizontal"), px)
            amb, extra = _ambiguity(dist, gap), _extrapolation(cal, py)
            cats = _gate(cats, dist, gap, cfg.get("cat_gate"))
            for i in range(len(px)):
                res["records"].append({"elem": i, "series": int(grp[i]), "category": None if cats is None else cats[i],
                                       "value": float(vals[i]), "px_x": float(px[i]), "px_y": float(py[i])})
            conf_parts.append(cal["confidence"])
            if cats is None:
                conf_parts.append(0.5)
        elif chart_type == "scatter":
            cx, cy = res["axes"]["horizontal"], res["axes"]["vertical"]
            for c in (cx, cy):
                if c["status"] not in ("linear", "log"):
                    res["status"] = f"no_calibration:{c['axis']}:{c['status']}"; return res
            vx, vy = to_value(cx, px), to_value(cy, py)
            extra = max(_extrapolation(cx, px), _extrapolation(cy, py))
            for i in range(len(px)):
                res["records"].append({"elem": i, "series": int(grp[i]), "x": float(vx[i]), "y": float(vy[i]),
                                       "px_x": float(px[i]), "px_y": float(py[i])})
            conf_parts += [cx["confidence"], cy["confidence"]]
        else:  # dot: count marks per category (no numeric calibration of the count axis)
            tk = (ticks or {}).get("horizontal")
            cats, dist, gap = _nearest(tk, px)
            if cats is None:
                res["status"] = "no_calibration:horizontal:no_ticks"; return res
            amb = _ambiguity(dist, gap)
            cats = _gate(cats, dist, gap, cfg.get("cat_gate"))
            cnt = Counter(norm_text(c) for c in cats if c is not None)
            seen = set()
            for t in tk["text"]:
                k = norm_text(t)
                if k in seen:
                    continue
                seen.add(k)
                res["records"].append({"category": t, "count": int(cnt.get(k, 0))})
            n_lab = len(tk["pos"])
            conf_parts.append(min(1.0, n_lab / 3.0))
    conf = min(conf_parts) if conf_parts else 0.0
    conf *= (1.0 - amb) * (1.0 - 0.5 * extra)      # amb = share of elements left without a category (gated)
    res["confidence"] = float(conf)
    res["diagnostics"] = {"category_ambiguity": amb, "extrapolated_share": extra, "n_elements": len(res["records"])}
    return res


# =====================================================================================================
# D. EVALUATION AGAINST GROUND TRUTH
# =====================================================================================================
def _sigmoid2(x):
    return 2.0 - 2.0 / (1.0 + math.exp(-x)) if math.isfinite(x) else 0.0


def levenshtein(a, b):
    a, b = str(a), str(b)
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def benetech_numeric(t, p):
    """Benetech-competition-style numeric score: sigmoid2(RMSE / RMS deviation of truth from its mean).
    0 when any prediction is missing."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    if len(t) == 0 or len(t) != len(p) or not np.isfinite(p).all():
        return 0.0
    rmse = float(np.sqrt(np.mean((t - p) ** 2))); den = float(np.sqrt(np.mean((t - t.mean()) ** 2)))
    if den == 0:
        return 1.0 if rmse == 0 else 0.0
    return _sigmoid2(rmse / den)


def benetech_text(t, p):
    if len(t) == 0 or len(t) != len(p) or any(x is None for x in p):
        return 0.0
    tot = sum(len(str(x)) for x in t)
    return _sigmoid2(sum(levenshtein(a, b) for a, b in zip(t, p)) / max(tot, 1))


def numeric_errors(t, p):
    """Per-image errors. t = true values, p = predicted values (nan = missing). Scale definition as in
    Stage 2: scale = max(range(t), max|t|) so that 'within 1%' means within 1% of the series scale."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    out = {"mae": math.nan, "rmse": math.nan, "nrmse": math.nan, "nmae": math.nan, "max_frac": math.nan,
           "val_within1": math.nan, "val_within5": math.nan, "medape": math.nan, "max_frac_found": math.nan}
    okt = np.isfinite(t)
    t, p = t[okt], p[okt]
    if len(t) == 0:
        return out
    rng = float(t.max() - t.min()); scale = max(rng, float(np.abs(t).max()), 1e-12)
    found = np.isfinite(p)
    frac = np.where(found, np.abs(p - t) / scale, np.inf)
    out["val_within1"] = float(np.mean(frac <= 0.01)); out["val_within5"] = float(np.mean(frac <= 0.05))
    out["max_frac"] = float(frac.max())
    if found.any():
        out["max_frac_found"] = float(frac[found].max())
        e = p[found] - t[found]
        out["mae"] = float(np.abs(e).mean()); out["rmse"] = float(np.sqrt(np.mean(e ** 2)))
        out["nrmse"] = out["rmse"] / (rng if rng > 0 else scale); out["nmae"] = out["mae"] / scale
        nz = np.abs(t[found]) > 0.01 * scale
        if nz.any():
            out["medape"] = float(np.median(np.abs(e[nz]) / np.abs(t[found][nz])))
    return out


def match_categories(true_cats, pred_cats):
    """Order-free multiset matching on normalised text. Returns index of the matched prediction per truth (-1 if none)."""
    pools = defaultdict(deque)
    for j, c in enumerate(pred_cats):
        if c is not None:
            pools[norm_text(c)].append(j)
    return np.array([pools[norm_text(c)].popleft() if pools[norm_text(c)] else -1 for c in true_cats], int)


def match_points(tx, ty, px, py):
    """Order-free optimal assignment (Hungarian) on scale-normalised value distance.
    Returns (index of matched prediction per truth or -1, identity_is_optimal flag)."""
    from scipy.optimize import linear_sum_assignment
    tx, ty, px, py = (np.asarray(a, float) for a in (tx, ty, px, py))
    sx = max(np.ptp(tx), np.abs(tx).max(), 1e-12); sy = max(np.ptp(ty), np.abs(ty).max(), 1e-12)
    cost = ((tx[:, None] - px[None, :]) / sx) ** 2 + ((ty[:, None] - py[None, :]) / sy) ** 2
    cost = np.nan_to_num(cost, nan=1e6, posinf=1e6)
    r, c = linear_sum_assignment(cost)
    idx = np.full(len(tx), -1, int); idx[r] = c
    ident = False
    if len(tx) == len(px):
        ident = bool(cost[np.arange(len(tx)), np.arange(len(tx))].sum() <= cost[r, c].sum() * (1 + 1e-6) + 1e-12)
    return idx, ident


def _stage2_status(chart_type, res, n_true):
    if res["status"] == "no_elements":
        return "no_elements"
    if chart_type != "dot" and res.get("_n_elem_in") is not None and res["_n_elem_in"] != n_true:
        return "count_mismatch"
    return "ok" if res["status"] == "ok" else "no_calibration"


def evaluate_image(chart_type, truth, res, n_elem_in=None, with_benetech=True):
    """Compare one extraction result with ground truth.
    truth: {"x_text": [...], "x_num": [...], "y_num": [...], "hb_cat": [...] or None}
    Two evaluations: INDEX-ALIGNED (Stage 2 style: element i <-> data point i) and ORDER-FREE
    (bars/lines/dots matched by category text, scatter by Hungarian assignment). Order-free is primary."""
    xt = list(truth["x_text"]); xn = np.asarray(truth["x_num"], float); yn = np.asarray(truth["y_num"], float)
    n_true = len(yn)
    res = dict(res); res["_n_elem_in"] = n_elem_in
    o = {"status": res["status"], "status_stage2": _stage2_status(chart_type, res, n_true), "n_true": n_true,
         "n_pred": len(res["records"]), "confidence": res["confidence"]}
    for ax, c in res["axes"].items():
        o[f"cal_{ax}"] = c["status"]; o[f"cal_{ax}_px_res"] = c["max_px_res"]
        o[f"cal_{ax}_outlier_removed"] = c["outlier_removed"]; o[f"cal_{ax}_reversed"] = c["reversed"]
    ok = res["status"] == "ok"
    o["all_within1"] = False; o["all_within5"] = False
    if chart_type == "dot":
        if not ok:
            o.update(all_counts_exact=False, bscore=0.0); return o
        pred = {norm_text(r["category"]): r["count"] for r in res["records"]}
        cnt_pred = [pred.get(norm_text(c)) for c in xt]
        found = np.array([c is not None for c in cnt_pred])
        cp = np.array([c if c is not None else np.nan for c in cnt_pred], float)
        exact = found & (np.round(cp) == np.round(yn))
        o.update(cat_recall=float(found.mean()), count_exact=float(exact.mean()), all_counts_exact=bool(exact.all()),
                 count_mae=float(np.nanmean(np.abs(cp - yn))) if found.any() else math.nan,
                 total_ok=bool(sum(r["count"] for r in res["records"]) == int(round(np.nansum(yn)))))
        o["all_within1"] = o["all_within5"] = o["all_counts_exact"]
        o["complete"] = bool(found.all()); o["wrong_value"] = bool((found & ~exact).any())
        if with_benetech:
            o["bscore"] = 0.5 * (benetech_text(xt, [c if f else None for c, f in zip(xt, found)]) +
                                 benetech_numeric(yn, cp))
        return o
    if not ok:
        o["bscore"] = 0.0
        return o
    recs = res["records"]
    if chart_type == "scatter":
        px = np.array([r["x"] for r in recs]); py = np.array([r["y"] for r in recs])
        if len(px) == n_true:                                   # index-aligned (Stage 2 style)
            ex, ey = numeric_errors(xn, px), numeric_errors(yn, py)
            o["idx_max_frac"] = max(ex["max_frac"], ey["max_frac"]); o["idx_nrmse"] = max(ex["nrmse"], ey["nrmse"])
        idx, ident = match_points(xn, yn, px, py)
        mx = np.where(idx >= 0, px[np.clip(idx, 0, None)], np.nan); my = np.where(idx >= 0, py[np.clip(idx, 0, None)], np.nan)
        ex, ey = numeric_errors(xn, mx), numeric_errors(yn, my)
        o.update(order_agree=ident, n_missing=int((idx < 0).sum()), n_extra=max(0, len(px) - int((idx >= 0).sum())),
                 max_frac=max(ex["max_frac"], ey["max_frac"]), nrmse=max(ex["nrmse"], ey["nrmse"]),
                 max_frac_matched=np.nanmax([ex["max_frac_found"], ey["max_frac_found"]]) if np.isfinite([ex["max_frac_found"], ey["max_frac_found"]]).any() else math.nan,
                 nmae=max(ex["nmae"], ey["nmae"]), medape=np.nanmax([ex["medape"], ey["medape"]]) if np.isfinite([ex["medape"], ey["medape"]]).any() else math.nan,
                 mae_x=ex["mae"], mae_y=ey["mae"], rmse_x=ex["rmse"], rmse_y=ey["rmse"],
                 val_within1=min(ex["val_within1"], ey["val_within1"]), val_within5=min(ex["val_within5"], ey["val_within5"]))
        if with_benetech:
            o["bscore"] = 0.5 * (benetech_numeric(xn, mx) + benetech_numeric(yn, my))
    else:
        tv = xn if chart_type == "horizontal_bar" else yn
        tc = truth.get("hb_cat") if chart_type == "horizontal_bar" else xt
        pv = np.array([r["value"] for r in recs]); pc = [r.get("category") for r in recs]
        if len(pv) == n_true:
            e = numeric_errors(tv, pv); o["idx_max_frac"] = e["max_frac"]; o["idx_nrmse"] = e["nrmse"]
            if tc is not None and all(c is not None for c in pc):
                o["cat_acc_idx"] = float(np.mean([norm_text(a) == norm_text(b) for a, b in zip(tc, pc)]))
        if tc is not None and len(tc) == n_true and any(c is not None for c in pc):
            idx = match_categories(tc, pc)
            o["cat_recall"] = float((idx >= 0).mean())
            o["order_agree"] = bool((idx == np.arange(n_true)).all()) if len(pv) == n_true else False
        else:                                                    # no category text available: fall back to element order
            idx = np.arange(n_true) if len(pv) == n_true else np.full(n_true, -1)
        mv = np.where(idx >= 0, pv[np.clip(idx, 0, max(len(pv) - 1, 0))] if len(pv) else np.nan, np.nan)
        e = numeric_errors(tv, mv)
        o.update(n_missing=int((idx < 0).sum()), n_extra=max(0, len(pv) - int((idx >= 0).sum())),
                 max_frac=e["max_frac"], max_frac_matched=e["max_frac_found"], nrmse=e["nrmse"], nmae=e["nmae"], medape=e["medape"], mae=e["mae"],
                 rmse=e["rmse"], val_within1=e["val_within1"], val_within5=e["val_within5"])
        if with_benetech:
            num = benetech_numeric(tv, mv)
            txt = benetech_text(tc, [pc[j] if j >= 0 else None for j in idx]) if tc is not None else math.nan
            o["bscore"] = num if not math.isfinite(txt) else 0.5 * (num + txt)
    mf = o.get("max_frac", math.nan)
    o["complete"] = bool(o.get("n_missing", 0) == 0)
    o["wrong_value"] = bool(math.isfinite(o.get("max_frac_matched", math.nan)) and o["max_frac_matched"] > 0.05)
    o["all_within1"] = bool(math.isfinite(mf) and mf <= 0.01 and o.get("n_missing", 0) == 0)
    o["all_within5"] = bool(math.isfinite(mf) and mf <= 0.05 and o.get("n_missing", 0) == 0)
    return o


# =====================================================================================================
# E. STRUCTURED, ACCESSIBLE OUTPUT
# =====================================================================================================
def fmt_value(v):
    if v is None or not math.isfinite(v):
        return "unknown"
    a = abs(v)
    for lim, suf in ((1e12, " trillion"), (1e9, " billion"), (1e6, " million")):
        if a >= lim:
            return f"{v / lim:.3g}{suf}"
    return f"{v:,.0f}" if a >= 1000 else f"{v:.3g}"


def describe(res):
    """Short plain-language description of the extracted data, for screen readers."""
    ct = res["chart_type"].replace("_", " "); r = res["records"]
    t = res.get("titles") or {}
    head = f"{ct.capitalize()} chart" + (f" titled '{t['chart']}'" if t.get("chart") else "")
    if res["status"] != "ok" or not r:
        return f"{head}. The data values could not be extracted reliably ({res['status']})."
    scale = {ax: c.get("scale") for ax, c in res["axes"].items()}
    if res["chart_type"] in ("vertical_bar", "horizontal_bar"):
        v = np.array([x["value"] for x in r]); i, j = int(np.nanargmax(v)), int(np.nanargmin(v))
        lab = lambda k: r[k]["category"] if r[k]["category"] is not None else f"bar {k + 1}"
        sc = list(scale.values())[0]
        return (f"{head} with {len(r)} bars on a {sc} value scale. Highest: {lab(i)} ({fmt_value(v[i])}); "
                f"lowest: {lab(j)} ({fmt_value(v[j])}).")
    if res["chart_type"] == "line":
        v = np.array([x["value"] for x in r]); i, j = int(np.nanargmax(v)), int(np.nanargmin(v))
        ns = len({x["series"] for x in r}); first, last = r[0], r[-1]
        trend = "rises" if last["value"] > first["value"] else "falls" if last["value"] < first["value"] else "is flat"
        return (f"{head} with {len(r)} points in {ns} series. Values range from {fmt_value(v[j])} "
                f"(at {r[j]['category']}) to {fmt_value(v[i])} (at {r[i]['category']}); from first to last point the line {trend}.")
    if res["chart_type"] == "scatter":
        x = np.array([p["x"] for p in r]); y = np.array([p["y"] for p in r])
        rr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else math.nan
        rel = ("no clear linear relationship" if not math.isfinite(rr) or abs(rr) < 0.3 else
               f"a {'strong' if abs(rr) >= 0.7 else 'moderate'} {'positive' if rr > 0 else 'negative'} relationship (r = {rr:.2f})")
        return (f"{head} with {len(r)} points. x ranges from {fmt_value(x.min())} to {fmt_value(x.max())}; "
                f"y ranges from {fmt_value(y.min())} to {fmt_value(y.max())}; {rel}.")
    c = [x["count"] for x in r]; i, j = int(np.argmax(c)), int(np.argmin(c))
    return (f"{head} with {len(r)} categories and {sum(c)} dots in total. Most: {r[i]['category']} ({c[i]}); "
            f"fewest: {r[j]['category']} ({c[j]}).")


def to_json(res, image_id=None, extra=None):
    """Machine-readable output for downstream accessibility tools."""
    def clean(v):
        if isinstance(v, (np.floating, float)):
            return None if not math.isfinite(float(v)) else round(float(v), 6)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v
    axes = {ax: {k: clean(v) for k, v in c.items()} for ax, c in res["axes"].items()}
    return {"image_id": image_id, "o5_version": __version__, "chart_type": res["chart_type"], "status": res["status"],
            "confidence": clean(res["confidence"]), "axes": axes,
            "data": [{k: clean(v) for k, v in r.items()} for r in res["records"]],
            "description": describe(res), "diagnostics": {k: clean(v) for k, v in res["diagnostics"].items()},
            **(extra or {})}
