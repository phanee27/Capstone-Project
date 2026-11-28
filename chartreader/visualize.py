"""Pictures: the input annotated with every objective's output, and the chart redrawn from the extracted data."""
import math

import numpy as np
from PIL import Image, ImageDraw

COL = {"bar": (120, 120, 120), "line": (0, 160, 255), "data_point": (255, 140, 0), "text": (60, 170, 60)}


def annotate(img, R):
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    o = R["objectives"]
    for det in o.get("O2_components", {}).get("detections", []):
        x0, y0, x1, y1 = det["bbox"]
        d.rectangle([x0, y0, x1, y1], outline=COL.get(det["class"], (0, 0, 0)), width=1)
    o4 = o.get("O4_text_roles", {})
    for nm, col in (("horizontal_axis", (30, 80, 255)), ("vertical_axis", (220, 0, 0))):
        for t in (o4.get("axes") or {}).get(nm, {}).get("tick_labels", []):
            x0, y0, x1, y1 = t["bbox"]
            d.rectangle([x0, y0, x1, y1], outline=col, width=2)
    for key in ("chart_title_bbox",):
        if o4.get(key):
            d.rectangle(o4[key], outline=(0, 150, 0), width=2)
    for b in (o4.get("axis_title_bboxes") or {}).values():
        d.rectangle(b, outline=(255, 120, 0), width=2)
    rw = o.get("O5_realworld", {})
    if R.get("final_source") == "real-world layer" and rw.get("rows"):
        pa = rw.get("plot_area")
        if pa:
            d.rectangle(pa, outline=(150, 150, 150), width=1)
        for r in rw["rows"]:
            x, y = r.get("px_x"), r.get("px_y")
            if x is None or y is None:
                continue
            c = (200, 0, 200) if not str(r.get("source", "")).startswith("printed") else (0, 170, 0)
            d.line([x - 4, y - 4, x + 4, y + 4], fill=c, width=2)
            d.line([x - 4, y + 4, x + 4, y - 4], fill=c, width=2)
        return im
    o5 = o.get("O5_data_extraction", {})
    el = o5.get("_elements", {})
    ct = R["objectives"].get("O1_chart_type", {}).get("chart_type")
    for r in o5.get("data", []) or []:
        if "px_x" in r and "px_y" in r:
            x, y = r["px_x"], r["px_y"]
        elif "px" in r and "bars" in el:
            i = r.get("elem", 0); b = el["bars"]
            if ct == "vertical_bar":
                x, y = b["x0"][i] + b["width"][i] / 2, r["px"]
            else:
                x, y = r["px"], b["y0"][i] + b["height"][i] / 2
        else:
            continue
        if x is None or y is None:
            continue
        d.line([x - 4, y - 4, x + 4, y + 4], fill=(200, 0, 200), width=2)
        d.line([x - 4, y + 4, x + 4, y - 4], fill=(200, 0, 200), width=2)
    return im


def reconstruct(R, path):
    """Redraw the chart from the extracted values only (a visual check of O5). Returns False if there is nothing to draw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ci = R.get("chart_information", {})
    data, ct, mode = ci.get("data") or [], ci.get("chart_type"), ci.get("chart_variant")
    if not data or mode == "printed_values":
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lab = lambda v, i: str(v) if v not in (None, "") else f"#{i + 1}"
    series = []
    for r in data:
        if r.get("series") not in series:
            series.append(r.get("series"))
    if ct in ("vertical_bar", "horizontal_bar"):
        data = [r for r in data if r.get("value") is not None]
        cats = []
        for i, r in enumerate(data):
            c = lab(r.get("category"), i) if len(series) == 1 else str(r.get("category"))
            if c not in cats:
                cats.append(c)
        k = len(series); w = 0.8 / k
        for si, sname in enumerate(series):
            pts = [(cats.index(lab(r.get("category"), i) if k == 1 else str(r.get("category"))), r["value"]) for i, r in enumerate(data) if r.get("series") == sname]
            pos = np.array([p for p, _ in pts], float) + (si - (k - 1) / 2) * w
            vals = [v for _, v in pts]
            if ct == "vertical_bar":
                ax.bar(pos, vals, width=w, label=sname)
            else:
                ax.barh(-pos, vals, height=w, label=sname)
        if ct == "vertical_bar":
            ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats)
        else:
            ax.set_yticks([-i for i in range(len(cats))]); ax.set_yticklabels(cats)
    elif ct == "line":
        xs = []
        for r in data:
            if r.get("x") not in xs:
                xs.append(r.get("x"))
        for sname in series:
            pts = [r for r in data if r.get("series") == sname]
            ax.plot([xs.index(r["x"]) for r in pts], [r["y"] for r in pts], marker="o", label=sname)
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([str(x) for x in xs])
    elif ct == "scatter" and mode == "categorical_scatter":
        cats = []
        for r in data:
            if r.get("category") not in cats:
                cats.append(r.get("category"))
        for sname in series:
            pts = [r for r in data if r.get("series") == sname]
            ax.scatter([r["value"] for r in pts], [-cats.index(r["category"]) for r in pts], s=30, label=sname)
        ax.set_yticks([-i for i in range(len(cats))]); ax.set_yticklabels([str(c) for c in cats])
    elif ct == "scatter":
        ax.scatter([r["x"] for r in data], [r["y"] for r in data], s=18, color="#4c72b0")
    elif ct == "dot" and mode == "dot_value":
        ax.scatter([lab(r.get("category"), i) for i, r in enumerate(data)], [r["value"] for r in data], s=40, color="#4c72b0")
    elif ct == "dot":
        for i, r in enumerate(data):
            n = int(r.get("count") or 0)
            ax.scatter([i] * n, list(range(1, n + 1)), color="#4c72b0", s=30)
        ax.set_xticks(range(len(data))); ax.set_xticklabels([lab(r["category"], i) for i, r in enumerate(data)])
    if len([s_ for s_ in series if s_]) > 1:
        ax.legend(fontsize=8)
    ax.set_title("Reconstructed from extracted data: " + (ci.get("title") or ""), fontsize=10)
    ax.set_xlabel(ci.get("x_axis", {}).get("title") or ""); ax.set_ylabel(ci.get("y_axis", {}).get("title") or "")
    for s_ in ("x", "y"):
        if ci.get(f"{s_}_axis", {}).get("scale") == "log" and mode not in ("categorical_scatter",):
            (ax.set_xscale if s_ == "x" else ax.set_yscale)("log")
    plt.xticks(rotation=30, ha="right", fontsize=8); plt.tight_layout()
    fig.savefig(path, dpi=120); plt.close(fig)
    return True
