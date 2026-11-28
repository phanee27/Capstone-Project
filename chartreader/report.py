"""Final chart information, per-objective Markdown report and CSV."""
import csv
import io
import math


def _num(v):
    return v if isinstance(v, (int, float)) and v is not None and math.isfinite(v) else None


def _axis_info(R, phys):
    o4 = R["objectives"].get("O4_text_roles", {})
    o5 = R["objectives"].get("O5_data_extraction", {})
    nm = f"{phys}_axis"
    a4 = (o4.get("axes") or {}).get(nm, {})
    a5 = (o5.get("axes") or {}).get(phys, {})
    info = {"title": (o4.get("axis_titles") or {}).get(nm), "values_type": a4.get("values_type"),
            "tick_labels": [t["text"] for t in a4.get("tick_labels", [])]}
    if a5:
        info.update({"scale": a5.get("scale"), "calibrated": a5.get("status") in ("linear", "log"),
                     "range_from_ticks": [_num(a5.get("vmin")), _num(a5.get("vmax"))] if a5.get("status") in ("linear", "log") else None,
                     "reversed": a5.get("reversed"), "calibration_status": a5.get("status")})
    return info


ROW_KEYS = {"bars": ["series", "category", "value", "source"], "line": ["series", "x", "y", "source"],
            "scatter": ["x", "y"], "categorical_scatter": ["series", "category", "value"], "dot_value": ["category", "value"],
            "dot_count": ["category", "count"], "printed_values": ["text", "value", "near_text"],
            "bars_relative": ["category", "value", "source"]}


def _rw_axis_info(R, phys):
    o4 = R["objectives"].get("O4_text_roles", {})
    rw = R["objectives"].get("O5_realworld", {})
    nm = f"{phys}_axis"
    a4 = (o4.get("axes") or {}).get(nm, {})
    a5 = (rw.get("axes") or {}).get(phys)
    info = {"title": (o4.get("axis_titles") or {}).get(nm)}
    cat_axis = {"vertical_bar": "horizontal", "line": "horizontal", "line_points": "horizontal", "dot": "horizontal",
                "horizontal_bar": "vertical"}.get(rw.get("chart_type"))
    if rw.get("mode") == "categorical_scatter":
        cat_axis = "vertical" if "horizontal" in (rw.get("axes") or {}) and "vertical" not in (rw.get("axes") or {}) else "horizontal"
    if a5 and a5.get("status") in ("linear", "log") and phys != cat_axis:
        info.update({"values_type": "numerical", "scale": a5.get("scale"), "calibrated": True,
                     "range_from_ticks": [_num(a5.get("vmin")), _num(a5.get("vmax"))], "reversed": a5.get("reversed"),
                     "tick_labels": a5.get("ticks_used"), "tick_labels_rejected": a5.get("ticks_rejected"),
                     "calibrated_on_tick_marks": a5.get("tick_marks_used")})
    elif phys == cat_axis and rw.get("category_labels"):
        info.update({"values_type": "categorical", "tick_labels": rw.get("category_labels")})
    else:
        info.update({"values_type": a4.get("values_type"), "tick_labels": [t["text"] for t in a4.get("tick_labels", [])],
                     "calibrated": False, "calibration_status": (a5 or {}).get("status")})
    if phys == "vertical" and (rw.get("axes") or {}).get("vertical_secondary", {}).get("status") in ("linear", "log"):
        a2 = rw["axes"]["vertical_secondary"]
        info["secondary_axis"] = {"range_from_ticks": [_num(a2.get("vmin")), _num(a2.get("vmax"))], "tick_labels": a2.get("ticks_used")}
    return info


def _comparison(R):
    o5 = R["objectives"].get("O5_data_extraction", {})
    rw = R["objectives"].get("O5_realworld", {})
    out = {"baseline_O5": {"status": o5.get("status", "error" if "error" in o5 else None), "n_values": len(o5.get("data") or []),
                           "confidence": _num(o5.get("confidence"))}}
    if rw:
        out["real_world_layer"] = {"status": rw.get("status", "error" if "error" in rw else None), "n_values": len(rw.get("rows") or []),
                                   "confidence": _num(rw.get("confidence")), "mode": rw.get("mode")}
    out["reported"] = R.get("final_source", "baseline O5")
    return out


SCHEMA_VERSION = "1.0"          # chart_information.json layout; change when keys are renamed or removed


def build_chart_information(R):
    ci = _build_from_realworld(R) if R.get("final_source") == "real-world layer" else _build_from_baseline(R)
    return {"schema_version": SCHEMA_VERSION, **ci}


def _build_from_realworld(R):
    o1 = R["objectives"].get("O1_chart_type", {})
    o4 = R["objectives"].get("O4_text_roles", {})
    rw = R["objectives"]["O5_realworld"]
    keys = ROW_KEYS.get(rw.get("mode"), [])
    data = [{k: r.get(k) for k in keys if k in r} for r in rw.get("rows", [])]
    ct = rw.get("chart_type")
    return {"chart_type": {"line_points": "line", "categorical_scatter": "scatter"}.get(ct, ct),
            "chart_variant": rw.get("mode"), "chart_type_confidence": _num(o1.get("confidence")),
            "chart_type_source": str(o1.get("source")) + ("; changed by O5 from " + rw["chart_type_input"] if rw.get("chart_type_input") != ct else ""),
            "title": rw.get("chart_title", o4.get("chart_title")),
            "x_axis": _rw_axis_info(R, "horizontal"), "y_axis": _rw_axis_info(R, "vertical"),
            "series": [s.get("name") for s in rw.get("series", [])], "n_data_points": len(data), "data": data,
            "summary": rw.get("description"), "extraction_status": rw.get("status"), "confidence": _num(rw.get("confidence")),
            "extraction_notes": rw.get("notes", []), "printed_value_check": rw.get("printed_labels"),
            "other_text": [t["text"] for t in o4.get("other_text", [])][:20], "warnings": R.get("warnings", []),
            "o5_source": "real-world layer (v1.1)", "comparison": _comparison(R)}


def _build_from_baseline(R):
    o1 = R["objectives"].get("O1_chart_type", {})
    o4 = R["objectives"].get("O4_text_roles", {})
    o5 = R["objectives"].get("O5_data_extraction", {})
    ct = o1.get("chart_type")
    data = []
    for r in o5.get("data", []) or []:
        if ct in ("vertical_bar", "horizontal_bar"):
            data.append({"category": r.get("category"), "value": r.get("value")})
        elif ct == "line":
            data.append({"x": r.get("category"), "y": r.get("value"), "series": r.get("series")})
        elif ct == "scatter":
            data.append({"x": r.get("x"), "y": r.get("y"), "series": r.get("series")})
        elif ct == "dot":
            data.append({"category": r.get("category"), "count": r.get("count")})
    return {"chart_type": ct, "chart_type_confidence": _num(o1.get("confidence")), "chart_type_source": o1.get("source"),
            "title": o4.get("chart_title"), "x_axis": _axis_info(R, "horizontal"), "y_axis": _axis_info(R, "vertical"),
            "n_data_points": len(data), "data": data, "summary": o5.get("description"),
            "extraction_status": o5.get("status", "not run" if "error" not in o5 else "error"),
            "confidence": _num(o5.get("confidence")), "other_text": [t["text"] for t in o4.get("other_text", [])][:20],
            "warnings": R.get("warnings", []), "o5_source": "baseline O5 (validated C2)", "comparison": _comparison(R)}


def data_csv(R):
    rows = R.get("chart_information", {}).get("data") or []
    if not rows:
        return ""
    buf = io.StringIO()
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def _fmt(v, nd=4):
    if isinstance(v, float):
        return f"{v:.{nd}g}" if math.isfinite(v) else ""
    return "" if v is None else str(v)


def _table(rows, cols):
    if not rows:
        return "_none_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c)).replace("|", "/") for c in cols) + " |")
    return "\n".join(out) + "\n"


def to_markdown(R):
    o = R["objectives"]; ci = R["chart_information"]
    L = [f"# Chart report: {R['image']}\n", f"Image size: {R['image_size'][0]} x {R['image_size'][1]} px\n"]
    if R.get("input_preparation"):
        L.append("Input image " + "; ".join(R["input_preparation"]) + " before analysis.\n")
    L.append("## Final chart information\n")
    L.append(f"**{ci.get('summary') or 'No description (extraction did not succeed).'}**\n")
    acc = (ci.get("accessible_text") or {}).get("full")
    if acc:
        L.append("### Accessible description (for screen readers)\n")
        L.append(acc + "\n")
    L.append(f"- Chart type: {ci['chart_type']} ({ci['chart_type_source']}"
             + (f", confidence {ci['chart_type_confidence']:.2f}" if ci.get("chart_type_confidence") else "") + ")")
    L.append(f"- Title: {ci.get('title')}")
    for k in ("x_axis", "y_axis"):
        a = ci[k]
        L.append(f"- {k.replace('_', ' ')}: title {a.get('title')!r}, {a.get('values_type')}, scale {a.get('scale')}, "
                 f"ticks {a.get('tick_labels')[:12]}")
    L.append(f"- Extraction: {ci['extraction_status']}, confidence {_fmt(ci.get('confidence'), 3)}, {ci['n_data_points']} data points "
             f"(source: {ci.get('o5_source')})\n")
    cmp_ = ci.get("comparison") or {}
    if cmp_:
        L.append("**Baseline O5 vs real-world layer**\n")
        L.append(_table([{"O5 result": k, **v} for k, v in cmp_.items() if isinstance(v, dict)],
                        ["O5 result", "status", "n_values", "confidence", "mode"]))
    if ci.get("extraction_notes"):
        L.append("**How the values were read**\n\n" + "\n".join(f"- {n}" for n in ci["extraction_notes"]) + "\n")
    if ci["data"]:
        keys = []
        for r in ci["data"]:
            keys += [k for k in r if k not in keys]
        L.append(_table(ci["data"], keys))
    if ci["warnings"]:
        L.append("**Warnings**\n\n" + "\n".join(f"- {w}" for w in ci["warnings"]) + "\n")
    L.append("## O1 - chart type\n")
    o1 = o.get("O1_chart_type", {})
    L.append(f"Error: {o1['error']}\n" if "error" in o1 else
             f"{o1.get('chart_type')} ({o1.get('source')})" + (f", probabilities {o1.get('probabilities') or (o1.get('model_prediction') or {}).get('probabilities')}" ) + "\n")
    L.append("## O2 - components\n")
    o2 = o.get("O2_components", {})
    L.append(f"Error: {o2['error']}\n" if "error" in o2 else f"Counts: {o2.get('counts')}\n")
    L.append("## O3 - OCR\n")
    o3 = o.get("O3_ocr", {})
    L.append(f"Error: {o3['error']}\n" if "error" in o3 else f"{o3.get('n_text')} text lines\n\n" +
             _table([{"text": i["text"], "confidence": i.get("confidence"), "bbox": [round(v) for v in i["bbox"]]} for i in o3.get("items", [])],
                    ["text", "confidence", "bbox"]))
    L.append("## O4 - text roles and axes\n")
    o4 = o.get("O4_text_roles", {})
    if "error" in o4:
        L.append(f"Error: {o4['error']}\n")
    else:
        L.append(f"Mode: {o4.get('o4_mode')} | chart title: {o4.get('chart_title')!r} | axis titles: {o4.get('axis_titles')}\n")
        for nm, a in (o4.get("axes") or {}).items():
            L.append(f"**{nm}**: {a.get('values_type')}, {a.get('value_direction')}, {a.get('n_ticks')} tick labels\n")
            L.append(_table([{"position": t["position"], "text": t["text"], "tick pixel": t["estimated_pixel"]} for t in a.get("tick_labels", [])],
                            ["position", "text", "tick pixel"]))
    L.append("## O5 - calibration and data extraction\n")
    o5 = o.get("O5_data_extraction", {})
    if "error" in o5:
        L.append(f"Error: {o5['error']}\n")
    else:
        L.append(f"Status: {o5.get('status')} | confidence {_fmt(o5.get('confidence'), 3)} | {o5.get('o5_config')} | {o5.get('element_note') or ''}\n")
        L.append(_table([{"axis": k, **{kk: v.get(kk) for kk in ("status", "scale", "a", "b", "n_used", "max_px_res", "reversed", "confidence")}}
                         for k, v in (o5.get("axes") or {}).items()],
                        ["axis", "status", "scale", "a", "b", "n_used", "max_px_res", "reversed", "confidence"]))
    rw = o.get("O5_realworld")
    if rw:
        L.append("## O5 real-world layer (v1.1)\n")
        if "error" in rw:
            L.append(f"Error: {rw['error']}\n")
        else:
            L.append(f"Status: {rw.get('status')} | mode {rw.get('mode')} | chart type {rw.get('chart_type_input')} -> {rw.get('chart_type')} | "
                     f"confidence {_fmt(rw.get('confidence'), 3)} | tolerance {rw.get('tolerance_px')} px | plot area {rw.get('plot_area')}\n")
            L.append(_table([{"axis": k, "status": v.get("status"), "ticks used": v.get("ticks_used"), "ticks rejected": v.get("ticks_rejected"),
                              "on tick marks": v.get("tick_marks_used"), "max_px_res": v.get("max_px_res")}
                             for k, v in (rw.get("axes") or {}).items()],
                            ["axis", "status", "ticks used", "ticks rejected", "on tick marks", "max_px_res"]))
            L.append(f"Elements: {rw.get('elements')}  \nPrinted value labels: {rw.get('printed_labels')}  \nSeries: "
                     f"{[s_.get('name') for s_ in rw.get('series', [])]}\n")
            for n in rw.get("notes", []):
                L.append(f"- {n}")
            L.append("")
    L.append(f"\nTiming (s): {R.get('timing_seconds')}\n")
    return "\n".join(L)
