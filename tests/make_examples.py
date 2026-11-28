"""Draw five example charts the models have never seen (examples/*.png) and, for the offline test, record their true
values and the pixel boxes of every text, bar and point (tests/fixtures/*.json).   python tests/make_examples.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EX, FX = ROOT / "examples", ROOT / "tests" / "fixtures"
EX.mkdir(exist_ok=True); FX.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)


def box(artist, r, H):
    b = artist.get_window_extent(r)
    return [float(b.x0), float(H - b.y1), float(b.x1), float(H - b.y0)]


def save(fig, ax, name, ct, truth, elements):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); H = fig.canvas.get_width_height()[1]
    texts = []
    for t, role in [(ax.title, "chart_title"), (ax.xaxis.label, "axis_title"), (ax.yaxis.label, "axis_title")]:
        if t.get_text():
            texts.append({"text": t.get_text(), "role": role, "bbox": box(t, r, H)})
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        if t.get_text() and t.get_visible():
            b = box(t, r, H)
            if b[2] > b[0]:
                texts.append({"text": t.get_text().replace("−", "-"), "role": "tick_label", "bbox": b})
    els = []
    for kind, a in elements:
        if kind == "bar":
            els.append({"class": "bar", "bbox": box(a, r, H)})
        else:
            x, y = a
            p = ax.transData.transform(np.c_[x, y])
            for px, py in p:
                els.append({"class": kind, "bbox": [float(px - 4), float(H - py - 4), float(px + 4), float(H - py + 4)], "center": [float(px), float(H - py)]})
    fig.savefig(EX / f"{name}.png", dpi=100)
    plt.close(fig)
    json.dump({"chart_type": ct, "truth": truth, "texts": texts, "elements": els}, open(FX / f"{name}.json", "w"), indent=1)


# vertical bar
cats = ["Kenya", "India", "Brazil", "Japan", "Chile", "Spain"]
vals = [23.5, 41.2, 35.8, 12.4, 28.9, 19.6]
fig, ax = plt.subplots(figsize=(8, 5), dpi=100); bars = ax.bar(cats, vals, color="#4c72b0")
ax.set_title("Renewable energy share by country"); ax.set_xlabel("Country"); ax.set_ylabel("Share (%)")
save(fig, ax, "vertical_bar", "vertical_bar", {"categories": cats, "values": vals}, [("bar", b) for b in bars])

# horizontal bar
cats = ["Drought", "Floods", "Heat waves", "Storms", "Wildfires"]
vals = [49.0, 54.0, 38.0, 69.0, 21.0]
fig, ax = plt.subplots(figsize=(8, 5), dpi=100); bars = ax.barh(cats, vals, color="#dd8452")
ax.set_title("Reported climate risks"); ax.set_xlabel("Respondents (%)"); ax.set_ylabel("Risk")
save(fig, ax, "horizontal_bar", "horizontal_bar", {"categories": cats, "values": vals}, [("bar", b) for b in bars])

# line
years = [str(y) for y in range(2014, 2024)]
vals = list(np.round(50 + np.cumsum(rng.normal(2, 4, len(years))), 2))
fig, ax = plt.subplots(figsize=(8, 5), dpi=100); ax.plot(years, vals, color="#1f77b4", linewidth=2)
ax.set_title("Internet users per 100 people"); ax.set_xlabel("Year"); ax.set_ylabel("Users")
save(fig, ax, "line", "line", {"categories": years, "values": [float(v) for v in vals]}, [("line_vertex", (np.arange(len(years)), vals))])

# scatter
x = np.round(rng.uniform(1, 9, 25), 2); y = np.round(2.5 * x + rng.normal(0, 2, 25) + 5, 2)
fig, ax = plt.subplots(figsize=(8, 5), dpi=100); ax.scatter(x, y, s=25, color="#55a868")
ax.set_title("Study hours vs exam score"); ax.set_xlabel("Hours"); ax.set_ylabel("Score")
save(fig, ax, "scatter", "scatter", {"x": [float(v) for v in x], "y": [float(v) for v in y]}, [("data_point", (x, y))])

# dot plot
cats = ["0-2", "2-4", "4-6", "6-8", "8-10"]
counts = [3, 7, 5, 2, 4]
fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
xs, ys = [], []
for i, c in enumerate(counts):
    xs += [i] * c; ys += list(range(1, c + 1))
ax.scatter(xs, ys, s=120, color="#c44e52"); ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats)
ax.set_ylim(0, 9); ax.set_title("Commute time (km)"); ax.set_xlabel("Distance band")
save(fig, ax, "dot", "dot", {"categories": cats, "counts": counts}, [("data_point", (np.array(xs, float), np.array(ys, float)))])
print("examples ->", EX, "| fixtures ->", FX)
