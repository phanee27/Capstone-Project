"""Accessible description of a chart: plain sentences for screen readers and text-to-speech.

The JSON (chart_information.json) is for programs. A person using a screen reader needs the same content as
sentences, in the order a sighted reader takes a chart in:

  1. What it is      chart type, title, how many items or series
  2. The axes        what each axis shows and its range (or its categories)
  3. Key findings    highest / lowest, trend, biggest change, relationship, series compared
  4. The values      every value in reading order (capped; the rest stay in the data table)
  5. Reliability     how the values were read, and what to double-check

Only numbers that O5 extracted are used; nothing is estimated here. Numbers are rounded to 3 significant
figures in sentences (the data table keeps full precision).
"""
import math

import numpy as np

MAX_LISTED = 25          # values read out one by one; the rest are left to the data table

TYPE_NAME = {"vertical_bar": "vertical bar chart", "horizontal_bar": "horizontal bar chart", "line": "line chart",
             "scatter": "scatter plot", "dot": "dot plot"}


# ------------------------------------------------------------------------------------------------- formatting
def num(v):
    """Spoken-friendly number: 3 significant figures, thousands separators, no trailing zeros."""
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "unknown"
    a = abs(v)
    if a >= 1000:
        s = f"{round(v):,}"
    elif a >= 100:
        s = f"{v:.0f}"
    elif a >= 10:
        s = f"{v:.1f}"
    elif a >= 1:
        s = f"{v:.2f}"
    elif a == 0:
        s = "0"
    else:
        s = f"{v:.3g}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def listing(items, last="and"):
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {last} " + items[-1]


def plural(n, word, many=None):
    return f"{n} {word if n == 1 else (many or word + 's')}"


def _value_axis(ci):
    return "x_axis" if ci.get("chart_type") == "horizontal_bar" else "y_axis"


# ------------------------------------------------------------------------------------------------- sections
def _what(ci, n_items, item_word):
    ct = TYPE_NAME.get(ci.get("chart_type"), "chart")
    variant = ci.get("chart_variant")
    if variant == "categorical_scatter":
        ct = "dot plot of values by category"
    elif variant == "dot_value":
        ct = "dot plot"
    title = ci.get("title")
    s = f"This is a {ct}" + (f" titled \"{title}\"" if title else "") + "."
    series = [x for x in (ci.get("series") or []) if x]
    if len(series) > 1:
        s += f" It has {len(series)} series: {listing(series)}."
    if n_items:
        each = " on each line" if ci.get("chart_type") == "line" and len(series) > 1 else ""
        s += f" It shows {plural(n_items, item_word, 'categories' if item_word == 'category' else None)}{each}."
    return s


def _clean_title(ci, title, key):
    """O4 sometimes calls a tick label, a legend entry or the chart title an axis title: those are not read out."""
    if not isinstance(title, str) or len(title.strip()) < 2:
        return None
    t = title.strip().lower()
    others = [ci.get("title")] + list(ci.get("series") or [])
    for k in ("x_axis", "y_axis"):
        others += list((ci.get(k) or {}).get("tick_labels") or [])
    if any(isinstance(o, str) and o.strip().lower() == t for o in others):
        return None
    words = set(t.split())
    if sum(1 for o in others if isinstance(o, str) and o.strip().lower() in words) >= 2:
        return None                                   # several tick labels read as one line of text
    try:
        float(t.replace(",", ""))
        return None
    except ValueError:
        return title.strip()


def axis_title(ci, key):
    return _clean_title(ci, (ci.get(key) or {}).get("title"), key)


def _axis_sentence(ci, key, name):
    a = ci.get(key) or {}
    title = axis_title(ci, key)
    if a.get("values_type") == "numerical" and a.get("range_from_ticks"):
        lo, hi = a["range_from_ticks"]
        s = (f"The {name} axis shows {title}, from {num(lo)} to {num(hi)}" if title else
             f"The {name} axis runs from {num(lo)} to {num(hi)}")
        if a.get("scale") == "log":
            s += " on a logarithmic scale"
        s += "."
        sec = a.get("secondary_axis")
        if sec and sec.get("range_from_ticks"):
            s += f" A second scale on the right runs from {num(sec['range_from_ticks'][0])} to {num(sec['range_from_ticks'][1])}."
        return s
    labels = [t for t in (a.get("tick_labels") or []) if t not in (None, "")]
    if a.get("values_type") == "categorical":       # the categories as finally read (gaps filled, stray text out)
        rows = ci.get("data") or []
        key = "x" if ci.get("chart_type") == "line" else "category"
        cats = []
        for r in rows:
            c = r.get(key)
            if c not in (None, "") and (c not in cats or ci.get("chart_variant") == "dot_count"):
                cats.append(c)
        if len(cats) >= 2:
            labels = [str(c) for c in cats]
    lead = f"The {name} axis shows {title}: " if title else f"The {name} axis lists "
    if a.get("values_type") == "categorical" and len(labels) >= 2:
        if len(labels) <= 8:
            return f"{lead}{listing(labels)}."
        return f"{lead}{len(labels)} categories, from {labels[0]} to {labels[-1]}."
    return f"The {name} axis shows {title}." if title else ""


def _bars(ci, rows):
    rel = ci.get("chart_variant") == "bars_relative"
    series = []
    for r in rows:
        if r.get("series") not in series:
            series.append(r.get("series"))
    lab = lambda r, k: r.get("category") or f"bar {k + 1}"
    find, vals = [], []
    if len(series) <= 1:
        pts = [(lab(r, k), r["value"]) for k, r in enumerate(rows) if r.get("value") is not None]
        if not pts:
            return [], []
        v = np.array([p[1] for p in pts], float)
        i, j = int(np.argmax(v)), int(np.argmin(v))
        if rel:
            find.append(f"The longest bar is {pts[i][0]}; the shortest is {pts[j][0]}, at {num(v[j])} percent of the longest.")
        else:
            find.append(f"The highest is {pts[i][0]} at {num(v[i])}, and the lowest is {pts[j][0]} at {num(v[j])}.")
            if v[j] > 0 and v[i] / v[j] >= 1.5:
                find.append(f"{pts[i][0]} is about {num(v[i] / v[j])} times {pts[j][0]}.")
            if (v < 0).any():
                find.append(f"{plural(int((v < 0).sum()), 'value')} {'is' if (v < 0).sum() == 1 else 'are'} below zero.")
            if 3 <= len(v) <= 12:
                order = [pts[k][0] for k in np.argsort(-v)]
                find.append(f"From highest to lowest: {listing(order)}.")
        unit_note = " percent of the longest bar" if rel else ""
        vals = [f"{n}: {num(x)}{unit_note}" for n, x in pts]
        return find, vals
    # several series
    by_s = {s: {r.get("category"): r["value"] for r in rows if r.get("series") == s and r.get("value") is not None} for s in series}
    means = {s: np.mean(list(d.values())) for s, d in by_s.items() if d}
    top = max(means, key=means.get)
    find.append(f"On average {top} is the highest series ({num(means[top])}).")
    cats = []
    for r in rows:
        if r.get("category") not in cats and r.get("category") is not None:
            cats.append(r.get("category"))
    leads = {}
    for c in cats:
        here = {s: d[c] for s, d in by_s.items() if c in d}
        if len(here) >= 2:
            leads.setdefault(max(here, key=here.get), []).append(c)
    for s, cs in leads.items():
        if len(cs) == len(cats):
            find.append(f"{s} is higher in every category.")
        elif cs:
            find.append(f"{s} is higher in {listing(cs)}.")
    for c in cats:
        parts = [f"{s} {num(by_s[s][c])}" for s in series if c in by_s[s]]
        vals.append(f"{c}: {listing(parts)}")
    return find, vals


def _line(ci, rows):
    series = []
    for r in rows:
        if r.get("series") not in series:
            series.append(r.get("series"))
    find, vals = [], []
    ends = {}
    for s in series:
        pts = [(r["x"], r["y"]) for r in rows if r.get("series") == s and r.get("y") is not None]
        if not pts:
            continue
        name = f"\"{s}\"" if len(series) > 1 and s is not None else "The line"
        x = [p[0] for p in pts]; y = np.array([p[1] for p in pts], float)
        ends[s] = y[-1]
        if len(y) >= 2:
            ch = y[-1] - y[0]
            pct = f" ({'+' if ch > 0 else ''}{num(100 * ch / abs(y[0]))} percent)" if y[0] != 0 else ""
            trend = "rises" if ch > 0 else "falls" if ch < 0 else "ends where it started"
            idx = np.arange(len(y))
            r_ = np.corrcoef(idx, y)[0, 1] if np.std(y) > 0 else 0.0
            shape = " steadily" if abs(r_) >= 0.9 else " overall, with ups and downs," if ch != 0 else ""
            find.append(f"{name} {trend}{shape} from {num(y[0])} at {x[0]} to {num(y[-1])} at {x[-1]}{pct}.")
            i, j = int(np.argmax(y)), int(np.argmin(y))
            if i not in (0, len(y) - 1) or j not in (0, len(y) - 1):
                find.append(f"It peaks at {num(y[i])} at {x[i]} and is lowest at {num(y[j])} at {x[j]}.")
            d = np.diff(y)
            if len(d) >= 2:
                k = int(np.argmax(np.abs(d)))
                find.append(f"The biggest change is a {'rise' if d[k] > 0 else 'fall'} of {num(abs(d[k]))} between {x[k]} and {x[k + 1]}.")
        vals.append((f"For {s}: " if len(series) > 1 and s is not None else "") +
                    "; ".join(f"{a}: {num(b)}" for a, b in pts))
    if len(ends) > 1:
        top = max(ends, key=ends.get)
        find.append(f"At the end, \"{top}\" is the highest of the {len(ends)} lines.")
    return find, vals


def _scatter(ci, rows):
    pts = [(r["x"], r["y"]) for r in rows if r.get("x") is not None and r.get("y") is not None]
    if not pts:
        return [], []
    x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float)
    xt = axis_title(ci, "x_axis") or "the horizontal value"; yt = axis_title(ci, "y_axis") or "the vertical value"
    find = [f"The points spread from {num(x.min())} to {num(x.max())} along {xt}, and from {num(y.min())} to {num(y.max())} along {yt}."]
    if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0:
        r = float(np.corrcoef(x, y)[0, 1])
        if abs(r) < 0.3:
            find.append(f"There is no clear pattern between them (correlation {num(r)}).")
        else:
            strength = "strong" if abs(r) >= 0.7 else "moderate"
            find.append(f"As {xt} increases, {yt} tends to {'increase' if r > 0 else 'decrease'}: a {strength} "
                        f"{'positive' if r > 0 else 'negative'} relationship (correlation {num(r)}).")
            b, a = np.polyfit(x, y, 1); res = y - (a + b * x)
            out = int((np.abs(res) > 2.5 * res.std()).sum()) if res.std() > 0 else 0
            if out:
                find.append(f"{plural(out, 'point')} {'lies' if out == 1 else 'lie'} far from this pattern.")
    order = np.argsort(x)
    vals = [f"({num(x[k])}, {num(y[k])})" for k in order]
    return find, vals


def _category_values(ci, rows):
    """categorical scatter / value dot plot: (series, category, value)."""
    series = []
    for r in rows:
        if r.get("series") not in series:
            series.append(r.get("series"))
    v = np.array([r["value"] for r in rows], float)
    i, j = int(np.argmax(v)), int(np.argmin(v))
    nm = lambda r: (f"{r['category']}" + (f" ({r['series']})" if r.get("series") and len(series) > 1 else ""))
    find = [f"The highest value is {nm(rows[i])} at {num(v[i])}, and the lowest is {nm(rows[j])} at {num(v[j])}."]
    cats = []
    for r in rows:
        if r.get("category") not in cats:
            cats.append(r.get("category"))
    if len(series) > 1:
        wins = {}
        for c in cats:
            here = {r.get("series"): r["value"] for r in rows if r.get("category") == c}
            if len(here) >= 2:
                w = max(here, key=here.get); wins[w] = wins.get(w, 0) + 1
        if wins:
            w = max(wins, key=wins.get)
            find.append(f"{w} is higher in {wins[w]} of {len(cats)} categories.")
        vals = []
        for c in cats:
            parts = [f"{r.get('series')} {num(r['value'])}" for r in rows if r.get("category") == c]
            vals.append(f"{c}: {listing(parts)}")
    else:
        vals = [f"{r.get('category') or 'unlabelled'}: {num(r['value'])}" for r in rows]
    return find, vals


def _dots(ci, rows):
    c = [int(r.get("count") or 0) for r in rows]
    raw = [r.get("category") for r in rows]
    lab = [(f"{c} (column {k + 1})" if raw.count(c) > 1 else str(c)) if c is not None else f"column {k + 1}"
           for k, c in enumerate(raw)]
    if not c:
        return [], []
    i, j = int(np.argmax(c)), int(np.argmin(c))
    tops = [lab[k] for k in range(len(c)) if c[k] == c[i]]
    lows = [lab[k] for k in range(len(c)) if c[k] == c[j]]
    find = [f"There are {plural(sum(c), 'dot')} in total.",
            f"The most dots are at {listing(tops)}, with {c[i]}; the fewest at {listing(lows)}, with {c[j]}."]
    vals = [f"{lab[k]}: {c[k]}" for k in range(len(c))]
    return find, vals


def _printed(ci, rows):
    vals = [r["text"] + (f" (next to \"{r['near_text']}\")" if r.get("near_text") else "") for r in rows]
    return ["No value axis could be read, so only the numbers printed on the image are listed."], vals


def _reliability(ci):
    out = []
    conf = ci.get("confidence")
    status = ci.get("extraction_status")
    if status == "relative_only":
        out.append("The chart has no readable value axis, so only relative bar lengths can be given, not real values.")
    elif status not in ("ok", None):
        return ["The values could not be read reliably from this image."]
    if isinstance(conf, (int, float)):
        word = "high" if conf >= 0.8 else "medium" if conf >= 0.5 else "low"
        out.append(f"The values were measured from the image; confidence is {word}.")
    pv = ci.get("printed_value_check") or {}
    if pv.get("n_assigned"):
        out.append(f"{plural(pv['n_assigned'], 'value')} printed on the chart {'was' if pv['n_assigned'] == 1 else 'were'} used directly"
                   + (f", and {pv['n_agree']} agreed with the axis reading" if pv.get("n_agree") else "") + ".")
    notes = " ".join(ci.get("warnings") or [])
    if "exploratory" in notes:
        out.append("Line values come from tracing the line's pixels, so small differences are possible.")
    if "filled in from the sequence" in " ".join(ci.get("extraction_notes") or []):
        out.append("Some category names were not readable and were filled in from their sequence.")
    return out


# ------------------------------------------------------------------------------------------------- main
def describe(ci):
    """-> {'short': one or two sentences, 'full': the whole description (paragraphs separated by blank lines),
           'sections': each part separately}"""
    rows = ci.get("data") or []
    variant = ci.get("chart_variant"); ct = ci.get("chart_type")
    if variant == "printed_values":
        find, vals, n, word = *_printed(ci, rows), len(rows), "printed number"
    elif variant == "dot_count" or (ct == "dot" and rows and "count" in rows[0]):
        find, vals = _dots(ci, rows); n, word = len(rows), "category"
    elif variant in ("categorical_scatter", "dot_value"):
        find, vals = _category_values(ci, rows); n, word = len(rows), "point"
    elif ct in ("vertical_bar", "horizontal_bar"):
        multi = len({r.get("series") for r in rows}) > 1
        find, vals = _bars(ci, rows); n, word = (len({r.get("category") for r in rows}), "category") if multi else (len(rows), "bar")
    elif ct == "line":
        find, vals = _line(ci, rows); n = len({r.get("x") for r in rows}); word = "point"
    elif ct == "scatter":
        find, vals = _scatter(ci, rows); n, word = len(rows), "point"
    else:
        find, vals, n, word = [], [], 0, "item"
    what = _what(ci, n if rows else 0, word)
    axes = " ".join(s for s in (_axis_sentence(ci, "x_axis", "horizontal"), _axis_sentence(ci, "y_axis", "vertical")) if s)
    if vals and ct == "line" and len({r.get("series") for r in rows}) > 1:
        values = "The values are as follows. " + " ".join(v + "." for v in vals)
    elif vals:
        shown = vals[:MAX_LISTED]
        values = "The values are: " + "; ".join(shown) + "."
        if len(vals) > MAX_LISTED:
            values += f" {len(vals) - MAX_LISTED} more are in the data table."
    else:
        values = ""
    rel = " ".join(_reliability(ci))
    if variant == "printed_values":                   # no chart axes were found: describe only what is printed
        what = (f"This image was recognised as a {TYPE_NAME.get(ct, 'chart')}" + (f" titled \"{ci.get('title')}\"" if ci.get("title") else "")
                + ", but no chart axes could be found; it may be an infographic.")
        axes, rel = "", "These numbers are read from the text on the image."
    findings = " ".join(find)
    if not rows:
        findings, rel = "The data values could not be read reliably from this image.", ""
    short = what + (" " + find[0] if find else "")
    full = "\n\n".join(p for p in (what, axes, findings, values, rel) if p)
    return {"short": short, "full": full,
            "sections": {"what": what, "axes": axes, "findings": findings, "values": values, "reliability": rel}}
