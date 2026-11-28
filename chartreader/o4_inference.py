"""
o4_inference.py  -  O4 (text-role association and axis understanding) as a stand-alone module.

Input : OCR text boxes [{'text', 'bbox':[x0,y0,x1,y1], 'confidence'?}] + (optional) O1 chart type.
Output: structured dict (chart title, axis titles, ordered tick labels per physical axis, axis metadata, other text).
No ground-truth annotation is read. The trained models are loaded from `o4_predictor_models.joblib`
(written by the O4 Stage 3-7 notebook). Requires: numpy, pandas, scikit-learn, joblib.
"""
import math, re, json
import numpy as np
import pandas as pd

ROLES = ["tick_label", "axis_title", "chart_title", "other"]
RID = {r: i for i, r in enumerate(ROLES)}
CT_CODES = {"vertical_bar": 0, "horizontal_bar": 1, "line": 2, "scatter": 3, "dot": 4}
O1_CLASSES = ["vertical_bar", "horizontal_bar", "line", "scatter", "dot"]   # O1 class order (must not change)

def text_features(s):
    s = s.fillna("").astype(str)
    n = s.str.len().clip(lower=1)
    f = pd.DataFrame(index=s.index)
    f["nchar"] = s.str.len()
    f["nwords"] = s.str.count(r"\S+")
    f["digit_share"] = s.str.count(r"\d") / n
    f["alpha_share"] = s.str.count(r"[A-Za-z]") / n
    f["upper_share"] = s.str.count(r"[A-Z]") / n
    f["has_pct"] = s.str.contains("%", regex=False).astype(int)
    f["has_paren"] = s.str.contains(r"[()]", regex=True).astype(int)
    f["is_year"] = s.str.fullmatch(r"(1[5-9]|20)\d\d").astype(int)
    f["has_space"] = s.str.contains(" ", regex=False).astype(int)
    f["is_numeric"] = s.str.replace(",", "", regex=False).str.strip().str.fullmatch(r"[-+\u2212]?\d+(\.\d+)?").astype(int)
    return f

def compute_context(df):
    """Per-image geometry and alignment features from boxes only (x_min,x_max,y_min,y_max,image_id).
    Everything is relative to the extent of the boxes of the same image, so it does not need the image size
    and is invariant to resizing (O3 resizes images to max side 1600 px)."""
    d = df.reset_index(drop=True)
    N = len(d)
    codes, _ = pd.factorize(d["image_id"].values)
    order = np.argsort(codes, kind="stable")
    X0, X1 = d["x_min"].values.astype(float)[order], d["x_max"].values.astype(float)[order]
    Y0, Y1 = d["y_min"].values.astype(float)[order], d["y_max"].values.astype(float)[order]
    counts = np.bincount(codes); starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    names = ["cxr", "cyr", "wr", "hr", "x0r", "x1r", "y0r", "y1r", "log_aspect", "h_ratio", "w_ratio", "is_tall", "log_n",
             "row_n", "col_n", "nn", "rank_x", "rank_y"]
    out = {k: np.zeros(N) for k in names}
    for s, c in zip(starts, counts):
        sl = slice(s, s + c)
        x0, x1, y0, y1 = X0[sl], X1[sl], Y0[sl], Y1[sl]
        w, h = np.maximum(x1 - x0, 1e-3), np.maximum(y1 - y0, 1e-3)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ex0, ey0 = x0.min(), y0.min()
        EW, EH = max(x1.max() - ex0, 1.0), max(y1.max() - ey0, 1.0)
        mh, mw = max(np.median(h), 1.0), max(np.median(w), 1.0)
        o = {"cxr": (cx - ex0) / EW, "cyr": (cy - ey0) / EH, "wr": w / EW, "hr": h / EH,
             "x0r": (x0 - ex0) / EW, "x1r": (x1 - ex0) / EW, "y0r": (y0 - ey0) / EH, "y1r": (y1 - ey0) / EH,
             "log_aspect": np.log(w / h), "h_ratio": h / mh, "w_ratio": w / mw, "is_tall": (h > w).astype(float),
             "log_n": np.full(c, np.log(c))}
        if c > 1:
            oy = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])
            same_row = (oy / np.maximum(np.minimum(h[:, None], h[None, :]), 1e-6)) >= 0.5
            np.fill_diagonal(same_row, False)
            tol = max(1.5, 0.35 * mh)
            cc = np.abs(cx[:, None] - cx[None, :]) < tol
            cr = np.abs(x1[:, None] - x1[None, :]) < tol
            cl = np.abs(x0[:, None] - x0[None, :]) < tol
            for m_ in (cc, cr, cl): np.fill_diagonal(m_, False)
            dist = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :]); np.fill_diagonal(dist, np.inf)
            o["row_n"] = same_row.sum(1).astype(float)
            o["col_n"] = np.maximum.reduce([cc.sum(1), cr.sum(1), cl.sum(1)]).astype(float)
            o["nn"] = dist.min(1) / mh
            o["rank_x"] = np.argsort(np.argsort(cx)) / (c - 1)
            o["rank_y"] = np.argsort(np.argsort(cy)) / (c - 1)
        else:
            o.update({"row_n": np.zeros(1), "col_n": np.zeros(1), "nn": np.full(1, 99.0), "rank_x": np.zeros(1), "rank_y": np.zeros(1)})
        for k in names: out[k][sl] = o[k]
    res = pd.DataFrame(out)
    inv = np.empty(N, dtype=int); inv[order] = np.arange(N)
    res = res.iloc[inv].reset_index(drop=True)
    res.index = df.index
    return res

def build_features(df):
    """All text-level features. df needs image_id, text, x_min, x_max, y_min, y_max."""
    F = pd.concat([text_features(df["text"]), compute_context(df)], axis=1)
    mx = F.groupby(df["image_id"].values)["nchar"].transform("max").clip(lower=1)
    F["nchar_rel"] = F["nchar"] / mx
    return F


def rule_roles(Fx, image_ids):
    aligned = (Fx["row_n"] >= 2) | (Fx["col_n"] >= 2)
    cy_na = Fx["cyr"].where(~aligned)
    top_na = cy_na.groupby(image_ids).transform("min")
    is_title = (~aligned) & (Fx["cyr"] <= top_na + 1e-12) & (Fx["cyr"] < 0.5)
    pred = np.where(aligned, RID["tick_label"], np.where(is_title, RID["chart_title"], RID["axis_title"]))
    return pred.astype(int)


def tick_features_from(sub, Fsub):
    """Tick-label-candidate features from candidate boxes only (+ global extent position). Used in training AND at inference."""
    Ft = compute_context(sub[["image_id", "x_min", "x_max", "y_min", "y_max", "text"]]).add_prefix("t_")
    G = Fsub[["cxr", "cyr", "wr", "hr"]].add_prefix("g_")
    return pd.concat([Ft, G, Fsub[["is_numeric", "nchar", "chart_type_code"]]], axis=1)


def rule_axis(Xt):
    r, c = Xt["t_row_n"].values, Xt["t_col_n"].values
    return np.where(r > c, 0, np.where(c > r, 1, np.where(Xt["t_cyr"].values > 0.5, 0, 1))).astype(int)


def to_num(s):
    s = s.astype(str).str.replace("\u2212", "-", regex=False).str.replace(r"[,\s%$\u20ac\u00a3]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def axis_features(L):
    """L: one row per tick label. Needs gid, text, c_al (position along axis), w_al, w_cr, horiz, is_numeric, is_year, nchar.
    Same function is used for training groups and at inference."""
    L = L.sort_values(["gid", "c_al"], kind="stable").copy()
    val = to_num(L["text"]); L["val"] = val
    L["dv"] = L.groupby("gid", sort=False)["val"].diff()
    L["dpos"] = L.groupby("gid", sort=False)["c_al"].diff()
    L["asp"] = L["w_al"] / L["w_cr"]
    gg = L.groupby("gid", sort=False)
    A_ = pd.DataFrame({"n": gg.size(), "share_num": gg["is_numeric"].mean(), "share_year": gg["is_year"].mean(),
                       "mean_nchar": gg["nchar"].mean(), "aspect_mean": gg["asp"].mean(), "horiz": gg["horiz"].first()})
    dp = gg["dpos"]
    A_["cv_space"] = dp.std() / dp.mean().abs().clip(lower=1e-6)
    A_["monotonic_num"] = ((gg["dv"].min() >= 0) | (gg["dv"].max() <= 0)).astype(float).where(gg["val"].apply(lambda s: s.notna().all()))
    Lv = L[val.notna()].copy()
    Lv["pp"], Lv["vv"], Lv["pv"] = Lv["c_al"] ** 2, Lv["val"] ** 2, Lv["c_al"] * Lv["val"]
    s = Lv.groupby("gid").agg(n=("val", "size"), sp=("c_al", "sum"), sv=("val", "sum"), spp=("pp", "sum"), svv=("vv", "sum"), spv=("pv", "sum"))
    cov = s["spv"] / s["n"] - s["sp"] * s["sv"] / s["n"] ** 2
    vp = s["spp"] / s["n"] - (s["sp"] / s["n"]) ** 2; vv = s["svv"] / s["n"] - (s["sv"] / s["n"]) ** 2
    r2 = (cov ** 2 / (vp * vv)).where((vp > 1e-9) & (vv > 1e-9) & (s["n"] >= 3)).clip(0, 1)
    A_["r2"] = r2.reindex(A_.index)
    return A_


def rule_values_content(X):
    return np.where((X["share_num"] >= 0.999) & (X["r2"].fillna(0) >= 0.98) & (X["monotonic_num"].fillna(0) == 1), "numerical", "categorical")
def rule_values_charttype(X):
    return np.where((X["horiz"] == 0) | (X["chart_type_code"] == CT_CODES["scatter"]), "numerical", "categorical")


def box_dist(b, g):
    dx = max(0.0, g[0] - b[2], b[0] - g[2]); dy = max(0.0, g[1] - b[3], b[1] - g[3])
    return math.hypot(dx, dy)

def assign_titles(titles, groups):
    """titles: list of (text, bbox). groups: {axis_name: bbox of its tick labels}. Each title goes to its nearest axis group,
    each axis keeps its nearest title. Returns ({axis_name: text}, {axis_name: bbox}, [unassigned (text,bbox)])."""
    if not titles or not groups: return {}, {}, list(titles)
    best = {}
    for t in titles:
        d = {a: box_dist(t[1], gb) for a, gb in groups.items()}
        a = min(d, key=d.get)
        if a not in best or d[a] < best[a][0]: best[a] = (d[a], t)
    assigned = {a: v[1][0] for a, v in best.items()}
    boxes = {a: v[1][1] for a, v in best.items()}
    used = {id(v[1]) for v in best.values()}
    return assigned, boxes, [t for t in titles if id(t) not in used]

AX_NAMES = ["horizontal_axis", "vertical_axis"]
class O4Predictor:
    def __init__(self, role_model, role_feats, ax_model, ax_feats, pos_model, pe_feats, vt_model, vt_feats, tick_model, tick_feats):
        self.rm, self.rf, self.am, self.af, self.pm, self.pf = role_model, role_feats, ax_model, ax_feats, pos_model, pe_feats
        self.vm, self.vf, self.tm, self.tf = vt_model, vt_feats, tick_model, tick_feats

    def predict(self, items, chart_type=None, mode="learned", image_id="img"):
        """items: [{'text','bbox':[x0,y0,x1,y1],'confidence'(optional)}]. mode: 'rules' | 'learned' | 'oracle' (oracle needs items['role'], items['axis'])."""
        items = [it for it in items if str(it.get("text", "")).strip() and it.get("bbox") is not None and
                 all(np.isfinite(it["bbox"]))]
        n = len(items)
        out = {"image_id": image_id, "chart_type": chart_type, "chart_title": None,
               "axis_titles": {"horizontal_axis": None, "vertical_axis": None}, "axes": {}, "other_text": [],
               "notes": "Axes are physical: horizontal_axis = tick labels along a row, vertical_axis = along a column. "
                        "tick_labels are ordered left->right (horizontal) and bottom->top (vertical)."}
        if n == 0: return out, pd.DataFrame()
        df = pd.DataFrame({"image_id": image_id, "text": [str(i["text"]) for i in items],
                           "x_min": [i["bbox"][0] for i in items], "y_min": [i["bbox"][1] for i in items],
                           "x_max": [i["bbox"][2] for i in items], "y_max": [i["bbox"][3] for i in items]})
        Fx = build_features(df); Fx["chart_type_code"] = CT_CODES.get(chart_type, np.nan)
        if mode == "oracle": roles = np.array([RID[i["role"]] for i in items])
        elif mode == "rules": roles = rule_roles(Fx, df["image_id"].values)
        else: roles = self.rm.predict(Fx[self.rf])
        axis = np.full(n, -1)
        tick_idx = np.where(roles == RID["tick_label"])[0]
        if len(tick_idx):
            sub = df.iloc[tick_idx]
            Xt = tick_features_from(sub, Fx.iloc[tick_idx])
            if mode == "oracle": axis[tick_idx] = [items[i]["axis"] for i in tick_idx]
            elif mode == "rules": axis[tick_idx] = rule_axis(Xt)
            else: axis[tick_idx] = self.am.predict(Xt[self.af])
        groups, gbox = {}, {}
        for a, nm in enumerate(AX_NAMES):
            idx = np.where(axis == a)[0]
            if len(idx) == 0: continue
            horiz = int(a == 0)
            d = df.iloc[idx]
            L = pd.DataFrame({"gid": nm, "text": d["text"].values, "horiz": horiz})
            L["w_al"] = ((d["x_max"] - d["x_min"]) if horiz else (d["y_max"] - d["y_min"])).clip(lower=1e-3).values
            L["w_cr"] = ((d["y_max"] - d["y_min"]) if horiz else (d["x_max"] - d["x_min"])).clip(lower=1e-3).values
            L["c_al"] = (((d["x_min"] + d["x_max"]) / 2) if horiz else ((d["y_min"] + d["y_max"]) / 2)).values
            tfx = text_features(L["text"]); L["is_numeric"], L["nchar"], L["is_year"] = tfx["is_numeric"].values, tfx["nchar"].values, tfx["is_year"].values
            L["n_group"] = len(L); L["w_al_ratio"] = L["w_al"] / L["w_al"].median(); L["w_cr_ratio"] = L["w_cr"] / L["w_cr"].median()
            L["rank_g"] = L["c_al"].rank(pct=True); L["log_ac"] = np.log(L["w_al"] / L["w_cr"])
            pos = L["c_al"].values + (self.pm.predict(L[self.pf]) if mode != "rules" else 0.0)
            order = np.argsort(pos if horiz else -pos, kind="stable")              # horizontal: left->right, vertical: bottom->top
            L["pos_est"] = pos
            # numeric direction along reading order
            vals = to_num(L["text"].iloc[order]).values
            if len(vals) < 2: direction = "too_few_ticks"
            elif np.isnan(vals).any(): direction = "not_all_numeric"
            else:
                dv = np.diff(vals)
                direction = ("increasing" if (dv >= 0).all() and (dv > 0).any() else "decreasing" if (dv <= 0).all() and (dv < 0).any()
                             else "constant" if (dv == 0).all() else "non_monotonic")
            AF = axis_features(L)
            AF["chart_type_code"] = CT_CODES.get(chart_type, np.nan)
            if mode == "rules":
                vt = (rule_values_charttype(AF)[0] if chart_type in CT_CODES else rule_values_content(AF)[0]); tk = "markers"
            else:
                vt = self.vm.predict(AF[self.vf])[0]; tk = self.tm.predict(AF[self.tf])[0]
            labs = []
            for rank_i, j in enumerate(order):
                it = items[idx[j]]
                labs.append({"position": rank_i, "text": it["text"], "estimated_pixel": float(pos[j]), "bbox": [float(v) for v in it["bbox"]],
                             **({"ocr_confidence": float(it["confidence"])} if it.get("confidence") is not None and np.isfinite(it["confidence"]) else {})})
            out["axes"][nm] = {"values_type": vt, "tick_type": tk, "value_direction": direction,
                               "reading_direction": "left_to_right" if horiz else "bottom_to_top", "n_ticks": len(labs), "tick_labels": labs}
            groups[nm] = [d["x_min"].min(), d["y_min"].min(), d["x_max"].max(), d["y_max"].max()]
        titles = [(items[i]["text"], [float(v) for v in items[i]["bbox"]]) for i in np.where(roles == RID["axis_title"])[0]]
        assigned, abox, left = assign_titles(titles, groups)
        out["axis_title_bboxes"] = abox
        for a, t in assigned.items(): out["axis_titles"][a] = t
        ct_idx = np.where(roles == RID["chart_title"])[0]
        if len(ct_idx):
            top = min(ct_idx, key=lambda i: (items[i]["bbox"][1] + items[i]["bbox"][3]) / 2)
            out["chart_title"] = items[top]["text"]; out["chart_title_bbox"] = [float(v) for v in items[top]["bbox"]]
            extra = [i for i in ct_idx if i != top]
        else: extra = []
        for t in left: out["other_text"].append({"text": t[0], "bbox": t[1], "predicted_role": "axis_title (not matched to an axis)"})
        for i in extra: out["other_text"].append({"text": items[i]["text"], "bbox": [float(v) for v in items[i]["bbox"]], "predicted_role": "chart_title (additional)"})
        for i in np.where(roles == RID["other"])[0]: out["other_text"].append({"text": items[i]["text"], "bbox": [float(v) for v in items[i]["bbox"]], "predicted_role": "other"})
        boxes = pd.DataFrame({"role_pred": [ROLES[r] for r in roles], "axis_pred": axis, "text": df["text"].values})
        return out, boxes


def load_o4(path="o4_predictor_models.joblib"):
    """Load the trained O4 predictor. Use the same scikit-learn version that trained the models (or retrain)."""
    import joblib
    d = joblib.load(path)
    return O4Predictor(d["role_model"], d["role_feats"], d["ax_model"], d["ax_feats"], d["pos_model"], d["PE_F"],
                       d["vt_model"], d["vt_feats"], d["tick_model"], d["tick_feats"])
