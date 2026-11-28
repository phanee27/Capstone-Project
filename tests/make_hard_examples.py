"""Draw nine 'harder' charts that copy the failure patterns seen on real web charts, with their true values and the
pixel boxes of every text, bar, line and point (tests/hard_fixtures/*.json + tests/hard_examples/*.png).

O2 errors seen on real charts are INJECTED on purpose (listed in each fixture under 'perturbations'):
false bar boxes on coloured tick-label backgrounds, ghost / partial duplicate bar boxes, a bar O2 missed,
and legend swatches detected as bars.        python tests/make_hard_examples.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EX, FX = ROOT / "tests" / "hard_examples", ROOT / "tests" / "hard_fixtures"
EX.mkdir(parents=True, exist_ok=True); FX.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)


def bb(artist, r, H):
    b = artist.get_window_extent(r)
    return [float(b.x0), float(H - b.y1), float(b.x1), float(H - b.y0)]


class Fig:
    def __init__(self, w=8, h=5):
        self.fig, self.ax = plt.subplots(figsize=(w, h), dpi=100)
        self.extra_axes, self.dets, self.texts, self.pert = [], [], [], []

    def done(self, name, chart_type, truth):
        fig = self.fig
        fig.canvas.draw(); r = fig.canvas.get_renderer(); H = fig.canvas.get_width_height()[1]
        texts = []
        for ax in [self.ax] + self.extra_axes:
            arts = [ax.title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels() + list(ax.texts)
            if ax.get_legend() is not None:
                arts += list(ax.get_legend().get_texts())
            for t in arts:
                if t.get_text() and t.get_visible():
                    b = bb(t, r, H)
                    if b[2] > b[0] and 0 <= b[1] and b[3] <= H:
                        texts.append({"text": t.get_text().replace("−", "-"), "bbox": b})
        dets = []
        for kind, a in self.dets:
            if kind == "bar":
                dets.append({"class": "bar", "confidence": 0.9, "bbox": bb(a, r, H)})
            elif kind == "bar_box":                       # an explicit (perturbed) box in data coords of an axis
                ax, (x0, y0, x1, y1) = a
                p = ax.transData.transform([[x0, y0], [x1, y1]])
                dets.append({"class": "bar", "confidence": 0.6, "bbox": [float(min(p[:, 0])), float(H - max(p[:, 1])), float(max(p[:, 0])), float(H - min(p[:, 1]))]})
            elif kind == "text_bg_bar":                   # false 'bar' on a coloured tick-label background
                dets.append({"class": "bar", "confidence": 0.7, "bbox": a})
            elif kind in ("data_point", "line"):
                ax, (x, y) = a
                p = ax.transData.transform(np.c_[x, y])
                if kind == "data_point":
                    for px, py in p:
                        dets.append({"class": "data_point", "confidence": 0.8, "bbox": [float(px - 5), float(H - py - 5), float(px + 5), float(H - py + 5)]})
                else:
                    dets.append({"class": "line", "confidence": 0.8, "bbox": [float(p[:, 0].min() + 6), float(H - p[:, 1].max() - 3),
                                                                             float(p[:, 0].max() - 6), float(H - p[:, 1].min() + 3)]})
        dets += [{"class": "text", "confidence": 0.9, "bbox": t["bbox"]} for t in texts]
        for k, a in self.texts:                           # hook for boxes that need the renderer (label backgrounds)
            dets.append(a(r, H))
        fig.savefig(EX / f"{name}.png", dpi=100); plt.close(fig)
        json.dump({"chart_type": chart_type, "truth": truth, "texts": texts, "detections": dets, "perturbations": self.pert},
                  open(FX / f"{name}.json", "w"), indent=1)


# H1 two lines + legend + markers on one + gridlines -------------------------------------------------------------
f = Fig(); ax = f.ax
yrs = [str(y) for y in range(2011, 2017)]
a = [50, 95, 160, 210, 250, 300]; b = [30, 70, 100, 150, 110, 140]
ax.plot(yrs, a, color="#2ca02c", lw=2.5, marker="o", label="Product A"); ax.plot(yrs, b, color="#d62728", lw=2.5, label="Product B")
ax.grid(axis="y", color="#cccccc"); ax.legend(loc="upper left"); ax.set_title("Sales of products A and B"); ax.set_ylabel("Quantity")
f.dets.append(("line", (ax, (np.arange(6), a))))     # O2 finds one line box, slightly short at both ends (seen on real charts)
f.pert.append("one O2 line box for two lines, cut 6 px short at both ends")
f.done("h1_two_lines_legend", "line", {"series": {"Product A": dict(zip(yrs, a)), "Product B": dict(zip(yrs, b))}})

# H2 line with printed values + coloured horizontal gridlines ------------------------------------------------------
f = Fig(); ax = f.ax
m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]; v = [50, 30, 40, 30, 20, 50]
ax.plot(m, v, color="#1f77b4", marker="o"); ax.set_ylim(0, 65); ax.grid(axis="y", color="#5fb4ff")
for i, val in enumerate(v):
    ax.text(i, val + 2.5, str(val), ha="center", color="#d0451b")
ax.set_title("Houses sold"); ax.set_ylabel("Number of houses sold")
f.dets.append(("line", (ax, (np.arange(6), v))))
f.done("h2_line_printed_values", "line", {"series": {"*": dict(zip(m, v))}})

# H3 horizontal bars with values printed inside + ghost duplicate boxes -------------------------------------------
f = Fig(); ax = f.ax
c = ["China", "United States", "Germany", "Japan", "India", "France"]; v = [1289, 1268, 1001, 863, 751, 709]
hb = ax.barh(c[::-1], v[::-1], color=plt.cm.tab10(np.arange(6)))
for i, val in enumerate(v[::-1]):
    ax.text(val / 2, i, str(val), ha="center", va="center", color="white", fontweight="bold")
ax.set_xlim(0, 1500); ax.set_title("Bar Chart Race")
f.dets += [("bar", r_) for r_ in hb]
f.dets += [("bar_box", (ax, (0, i - 0.4, val * 0.55, i + 0.4))) for i, val in enumerate(v[::-1][:4])]
f.dets += [("bar_box", (ax, (val * 0.45, i - 0.4, val, i + 0.4))) for i, val in enumerate(v[::-1][2:5], start=2)]
f.pert.append("7 ghost / partial duplicate bar boxes added")
f.done("h3_hbar_printed_values", "horizontal_bar", {"categories": c, "values": v})

# H4 Pareto: bars on the left axis, cumulative line on a right axis 0..1; one bar missed by O2 --------------------
f = Fig(10, 6); ax = f.ax
c = ["Targeting", "Click rate", "Creative", "Fatigue", "Landing", "Budget"]; v = [45, 38, 28, 20, 12, 7]
pb = ax.bar(c, v, color=["#5b8fd9", "#e8796b", "#86cf73", "#f0a86b", "#a6dbf5", "#b45cc9"]); ax.set_ylim(0, 50)
ax2 = ax.twinx(); cum = np.cumsum(v) / sum(v); ax2.plot(c, cum, color="#2020e0", lw=3, marker="o"); ax2.set_ylim(0, 1.0)
ax.set_title("Reasons for Ad Campaign Underperformance"); ax.set_ylabel("Frequencies"); ax2.set_ylabel("Cumulative Relative Frequencies")
f.extra_axes.append(ax2)
f.dets += [("bar", r_) for r_ in pb[1:]]
f.pert.append("O2 missed the first bar; O2 found no line (as on the real chart)")
f.done("h4_pareto_dual_axis", "line", {"categories": c, "values": v})

# H5 value dot plot (one dot per category; height = value) ---------------------------------------------------------
f = Fig(); ax = f.ax
c = ["China", "India", "United States", "Indonesia", "Brazil", "Nigeria", "Russia"]; v = [8.47, 8.20, 8.95, 7.85, 8.40, 8.27, 8.56]
ax.scatter(c, v, s=90, color="#1f6fd6", edgecolor="#e07020", zorder=3); ax.set_ylim(7.5, 9.0); ax.grid(axis="x", color="#dddddd")
ax.set_yticks([7.5, 8.0, 8.5, 9.0]); ax.set_title("Men's long jump records (meters)")
f.dets.append(("data_point", (ax, (np.arange(7), v))))
f.done("h5_value_dot_plot", "dot", {"categories": c, "values": v})

# H6 scatter with a category axis, two series (filled / hollow markers) + legend ---------------------------------
f = Fig(); ax = f.ax
c = ["Spades", "Euchre", "Pinochle", "Canasta", "Hearts", "Cribbage", "Gin", "Bridge"]
s1 = [6700, 5400, 3550, 3000, 1420, 1750, 1160, 985]; s2 = [7200, 6500, 3600, 3200, 2700, 2100, 1800, 1640]
y = np.arange(len(c))[::-1]
ax.scatter(s1, y, color="#0c0240", s=50, label="Sunday", zorder=3); ax.scatter(s2, y, facecolor="white", edgecolor="black", s=50, label="Wednesday", zorder=3)
ax.set_yticks(y); ax.set_yticklabels(c); ax.grid(axis="y", ls=":"); ax.legend(loc="lower right"); ax.set_xlim(500, 7600)
f.dets.append(("data_point", (ax, (np.array(s1), y)))); f.dets.append(("data_point", (ax, (np.array(s2), y))))
f.done("h6_categorical_scatter_2series", "scatter", {"series": {"Sunday": dict(zip(c, s1)), "Wednesday": dict(zip(c, s2))}})

# H7 bars + coloured backgrounds behind the y tick labels (O2 calls them bars) ------------------------------------
f = Fig(); ax = f.ax
c = ["1/16", "2/16", "3/16", "4/16", "5/16", "6/16", "7/16"]; v = [12.3, 9.1, 17.4, 13.9, 19.5, 11.1, 13.9]
vb = ax.bar(c, v, color="#1f77b4"); ax.set_ylim(0, 21); ax.set_yticks(range(0, 22, 2))
for t in ax.get_yticklabels()[4:]:
    t.set_bbox(dict(facecolor="#1f77b4", edgecolor="none", pad=1.5)); t.set_color("white")
f.dets += [("bar", r_) for r_ in vb]
f.texts += [(None, (lambda tl: (lambda r, H: {"class": "bar", "confidence": 0.7, "bbox": bb(tl.get_bbox_patch(), r, H)}))(tl))
            for tl in ax.get_yticklabels()[4:]]
f.pert.append("7 false bar boxes on the coloured tick-label backgrounds")
f.done("h7_bars_label_backgrounds", "vertical_bar", {"categories": c, "values": v})

# H8 bars on a numeric x axis with a label every second bar ------------------------------------------------------
f = Fig(); ax = f.ax
xs = np.arange(10, 140, 10); v = [71, 55, 50, 65, 92, 68, 38, 71, 54, 60, 36, 49, 21]
nb = ax.bar(xs, v, width=8, color=plt.cm.tab20(np.arange(13))); ax.set_xticks(range(20, 140, 20)); ax.set_ylim(0, 100)
ax.set_title("Simple Column Chart")
f.dets += [("bar", r_) for r_ in nb]
f.done("h8_numeric_category_axis", "vertical_bar", {"categories": [str(x) for x in xs], "values": v})

# H9 grouped bars, two series + legend (legend swatches are also detected as bars) -------------------------------
f = Fig(); ax = f.ax
c = ["Q1", "Q2", "Q3", "Q4"]; a = [20, 35, 30, 35]; b = [25, 32, 34, 20]; x = np.arange(4)
ga = ax.bar(x - 0.2, a, 0.4, color="#4c72b0", label="2023"); gb = ax.bar(x + 0.2, b, 0.4, color="#dd8452", label="2024")
ax.set_xticks(x); ax.set_xticklabels(c); ax.legend(loc="upper left"); ax.set_ylim(0, 45); ax.set_title("Revenue by quarter")
f.dets += [("bar", r_) for r_ in list(ga) + list(gb)]
f.texts += [(None, (lambda h: (lambda r, H: {"class": "bar", "confidence": 0.5, "bbox": bb(h, r, H)}))(h)) for h in ax.get_legend().legend_handles]
f.pert.append("legend swatches detected as bars")
f.done("h9_grouped_bars_legend", "vertical_bar", {"series": {"2023": dict(zip(c, a)), "2024": dict(zip(c, b))}})
# H10 stacked hollow dots; O2 finds only a quarter of them, OCR reads only some month initials ---------------------
f = Fig(9, 5); ax = f.ax
months = list("JFMAMJJASOND"); cnt = [4, 6, 9, 3, 7, 11, 5, 8, 2, 6, 10, 3]
for i, c in enumerate(cnt):
    ax.scatter([i] * c, np.arange(1, c + 1), s=160, facecolor="white", edgecolor="#555555", lw=1.2, zorder=3)
ax.set_xticks(range(12)); ax.set_xticklabels(months); ax.set_yticks([]); ax.set_ylim(0.3, 12); ax.set_title("Rainy days")
for sp in ("left", "top", "right"):
    ax.spines[sp].set_visible(False)
keep = [(i, k) for i, c in enumerate(cnt) for k in range(1, c + 1) if (i + k) % 4 == 0 or k == 1]
f.dets.append(("data_point", (ax, (np.array([i for i, _ in keep]), np.array([k for _, k in keep], float)))))
f.pert.append("O2 found only some of the hollow dots (bottom dot of each column + every 4th)")
f.done("h10_hollow_dot_stacks", "dot", {"categories": [f"{m}#{i}" for i, m in enumerate(months)], "values": cnt})
fx = json.load(open(FX / "h10_hollow_dot_stacks.json"))
fx["texts"] = [t for t in fx["texts"] if t["text"] not in ("J", "F", "A")]   # OCR misses some single letters
json.dump({**fx, "perturbations": fx["perturbations"] + ["OCR missed the labels J, F, A"]}, open(FX / "h10_hollow_dot_stacks.json", "w"), indent=1)

# H11 bars with values printed above + slanted category labels -------------------------------------------------
f = Fig(7, 6); ax = f.ax
c = ["China", "India", "United States", "Indonesia", "Brazil", "Bangladesh", "Nigeria", "Pakistan"]
v = [1354, 1214, 287, 232, 174, 164, 158, 149]
pb = ax.bar(c, v, color="#3d7dbf", width=0.3); ax.set_ylim(0, 1400); ax.set_yticks(range(0, 1401, 100))
for i, val in enumerate(v):
    ax.text(i, val + 15, str(val), ha="center", fontsize=8)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8); ax.grid(axis="y", color="#cccccc")
ax.set_title("Population of the most populated countries"); f.fig.subplots_adjust(bottom=0.25)
f.dets += [("bar", r_) for r_ in pb]
f.done("h11_printed_above_slanted_labels", "vertical_bar", {"categories": c, "values": v})
print("hard examples ->", EX, "| fixtures ->", FX)
