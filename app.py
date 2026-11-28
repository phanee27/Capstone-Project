"""Web app: upload a chart image, get an accessible description, the extracted data and every objective's output.

    python app.py            ->  open http://127.0.0.1:7860 in your browser
"""
import html
import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # local app: send no usage data to Gradio

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from chartreader import ChartReader, CHART_TYPES, APP_VERSION  # noqa: E402

READER = ChartReader()
ROOT = Path(__file__).resolve().parent

TYPE_LABEL = {"vertical_bar": "Vertical bar", "horizontal_bar": "Horizontal bar", "line": "Line", "scatter": "Scatter",
              "dot": "Dot plot"}
VARIANT_LABEL = {"bars": "bar values", "bars_relative": "relative bar lengths", "line": "line values",
                 "scatter": "point coordinates", "categorical_scatter": "values by category", "dot_value": "dot values",
                 "dot_count": "dot counts", "printed_values": "printed numbers only"}
STAGES = [("O1_chart_type", "O1", "Chart type"), ("O2_components", "O2", "Components"), ("O3_ocr", "O3", "Text (OCR)"),
          ("O4_text_roles", "O4", "Text roles"), ("O5_data_extraction", "O5", "Values")]
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.png"))
esc = lambda v: html.escape("" if v is None else str(v))


# ================================================================================================ HTML pieces
def stage_strip(R=None):
    """O1 -> O5 strip. Before a run: the steps. After: each step's status and time."""
    chips = []
    for key, code, name in STAGES:
        state, note = "idle", ""
        if R is not None:
            o = R["objectives"].get(key, {})
            t = (R.get("timing_seconds") or {}).get(key)
            note = f"{t:.1f} s" if isinstance(t, (int, float)) else ""
            if "error" in o:
                state, note = "bad", "failed"
            elif key == "O1_chart_type" and (o.get("confidence") or 1) < 0.6 and o.get("source") == "O1 model":
                state = "warn"
            elif key == "O5_data_extraction":
                st = R["chart_information"].get("extraction_status")
                state = "ok" if st == "ok" else "warn" if st in ("relative_only", "no_axes:printed_values") else "bad"
                rw = (R.get("timing_seconds") or {}).get("O5_realworld")
                if isinstance(t, (int, float)) and isinstance(rw, (int, float)):
                    note = f"{t + rw:.1f} s"
            else:
                state = "ok"
        icon = {"ok": "✓", "warn": "!", "bad": "✕", "idle": ""}[state]
        label = {"ok": "done", "warn": "check", "bad": "failed", "idle": ""}[state]
        chips.append(f"<li class='stage {state}' aria-label='{code} {name}{': ' + label if label else ''}'>"
                     f"<span class='code'>{code}</span><span class='name'>{name}</span>"
                     f"{f'<span class=badge aria-hidden=true>{icon}</span>' if icon else ''}"
                     f"{f'<span class=time>{esc(note)}</span>' if note else ''}</li>")
    return "<ol class='stages' aria-label='Pipeline steps'>" + "<li class='arrow' aria-hidden='true'>→</li>".join(chips) + "</ol>"


def header_html(R=None):
    return (f"<header class='hero'><div class='hero-top'><div><h1>Chart Reader</h1>"
            f"<p class='tag'>Turns a chart image into a description anyone can read or hear, and the data behind it.</p></div>"
            f"<span class='ver' title='App version'>v{APP_VERSION}</span></div>{stage_strip(R)}</header>")


PLACEHOLDER = ("<section class='card empty' role='status' aria-live='polite'><h2>No chart analysed yet</h2>"
               "<p>Upload a bar, line, scatter or dot chart on the left (or pick an example) and press "
               "<b>Analyse chart</b>. The description, the data and the output of every objective appear here.</p></section>")


def result_card(R):
    ci = R["chart_information"]
    acc = ci.get("accessible_text") or {}
    short = acc.get("short") or ci.get("summary") or "The values could not be read from this image."
    conf = ci.get("confidence")
    if isinstance(conf, (int, float)) and ci.get("extraction_status") == "ok":
        lvl = "high" if conf >= 0.8 else "medium" if conf >= 0.5 else "low"
        conf_txt = f"{lvl.capitalize()} <small>({conf:.2f})</small>"
    else:
        lvl, conf_txt = "low", "Not available"
    ct = TYPE_LABEL.get(ci.get("chart_type"), esc(ci.get("chart_type")) or "Unknown")
    src = ci.get("chart_type_source") or ""
    ctc = ci.get("chart_type_confidence")
    ct_note = ("set by you" if "user" in src.lower() else f"O1, {ctc:.0%} sure" if isinstance(ctc, (int, float)) else "O1")
    if "changed by O5" in src:
        ct_note = "corrected by O5"
    what = VARIANT_LABEL.get(ci.get("chart_variant"), "values")
    series = [s for s in (ci.get("series") or []) if s]
    tiles = [("Chart type", ct, ct_note), ("Values found", str(ci.get("n_data_points", 0)), what),
             ("Confidence", conf_txt, "of the extracted values"),
             ("Series", str(len(series)) if series else "1", ", ".join(map(esc, series[:3])) + ("…" if len(series) > 3 else ""))]
    tile_html = "".join(f"<div class='tile{' conf-' + lvl if k == 'Confidence' else ''}'><span class='k'>{k}</span>"
                        f"<span class='v'>{v}</span><span class='s'>{s}</span></div>" for k, v, s in tiles)
    warn = ci.get("warnings") or []
    warn_html = ("<div class='callout' role='note'><b>Please check</b><ul>" + "".join(f"<li>{esc(w)}</li>" for w in warn)
                 + "</ul></div>") if warn else ""
    return (f"<section class='card result' role='status' aria-live='polite' aria-label='Result'>"
            f"<h2 class='sr-only'>Result</h2><p class='lead'>{esc(short)}</p>"
            f"<div class='tiles'>{tile_html}</div>{warn_html}</section>")


def method_html(R):
    ci = R["chart_information"]
    cmp_ = ci.get("comparison") or {}
    notes = ci.get("extraction_notes") or []
    out = ["<div class='method'>"]
    src = str(ci.get("o5_source") or "").replace(" (v1.1)", "")
    out.append(f"<p>Values reported from the <b>{esc(src)}</b>.</p>")
    if R.get("input_preparation"):
        out.append(f"<p class='muted'>Input image {esc('; '.join(R['input_preparation']))} before analysis.</p>")
    if cmp_.get("real_world_layer"):
        b, n = cmp_["baseline_O5"], cmp_["real_world_layer"]
        out.append("<table class='cmp'><caption>Baseline O5 (validated C2 rule) and the real-world layer, run on the same image"
                   "</caption><thead><tr><th scope='col'>O5 version</th><th scope='col'>Status</th><th scope='col'>Values</th>"
                   "<th scope='col'>Confidence</th></tr></thead><tbody>")
        for name, d in (("Baseline O5", b), ("Real-world layer", n)):
            c = d.get("confidence")
            mark = " <span class='pill'>reported</span>" if (name == "Real-world layer") == (cmp_.get("reported") == "real-world layer") else ""
            out.append(f"<tr><th scope='row'>{name}{mark}</th><td>{esc(d.get('status'))}</td><td>{esc(d.get('n_values'))}</td>"
                       f"<td>{f'{c:.2f}' if isinstance(c, (int, float)) else '–'}</td></tr>")
        out.append("</tbody></table>")
    if notes:
        out.append("<h3>How the values were read</h3><ul>" + "".join(f"<li>{esc(x)}</li>" for x in notes) + "</ul>")
    pv = ci.get("printed_value_check") or {}
    if pv.get("n_assigned"):
        out.append(f"<p>Numbers printed on the chart: {pv['n_assigned']} matched to elements, {pv.get('n_agree', 0)} agree with the "
                   f"axis reading, {pv.get('n_disagree', 0)} disagree.</p>")
    t = R.get("timing_seconds", {})
    if t:
        out.append("<p class='muted'>Time per step: " + ", ".join(
            f"{ {'O5_data_extraction': 'O5 baseline', 'O5_realworld': 'O5 real-world'}.get(k, k.split('_')[0])} {v:.1f} s"
            for k, v in t.items() if isinstance(v, (int, float))) + "</p>")
    out.append("</div>")
    return "".join(out)


# ================================================================================================ analysis
def _df(rows, cols=None):
    df = pd.DataFrame(rows)
    return df[cols] if cols and len(df) else df


def _display(rows):
    """Extracted values for the screen: 4 significant figures (data.csv keeps full precision)."""
    def r(v):
        if isinstance(v, float):
            return float(f"{v:.4g}") if abs(v) < 1e6 else round(v)
        return v
    return pd.DataFrame([{k: r(v) for k, v in row.items()} for row in rows])


def _md_err(o):
    return f"**Error:** `{o['error']}`"


def analyse(image_path, chart_type, progress=gr.Progress()):
    if not image_path:
        raise gr.Error("Upload a chart image first (or pick one of the examples).")
    progress(0.05, desc="Reading the chart: O1 → O5")
    try:
        R = READER.run(image_path, chart_type=None if chart_type in ("auto", "auto (O1)") else chart_type)
    except Exception as e:
        raise gr.Error(f"The analysis stopped: {e}")
    progress(0.95, desc="Preparing the results")
    o, ci = R["objectives"], R["chart_information"]
    files = R.get("output_files", {})

    o1 = o.get("O1_chart_type", {})
    probs = o1.get("probabilities") or (o1.get("model_prediction") or {}).get("probabilities") or {}
    o1_md = (_md_err(o1) if "error" in o1 else
             f"**Prediction:** {TYPE_LABEL.get(o1.get('chart_type'), o1.get('chart_type'))} ({o1.get('source')})"
             + (f", confidence {o1['confidence']:.3f}" if "confidence" in o1 else "")
             + "  \nResNet50 classifier, 224 × 224 input.")
    o1_df = _df([{"chart type": TYPE_LABEL.get(k, k), "probability": round(v, 4)} for k, v in
                 sorted(probs.items(), key=lambda kv: -kv[1])])

    o2 = o.get("O2_components", {})
    o2_md = _md_err(o2) if "error" in o2 else ("**Detected:** " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in
                                                                           (o2.get("counts") or {}).items())
                                                + "  \nYOLO11n detector; boxes are drawn on the annotated image.")
    o2_df = _df([{"class": d["class"], "confidence": round(d["confidence"], 3), "box (x0, y0, x1, y1)": [round(v) for v in d["bbox"]]}
                 for d in o2.get("detections", [])])

    o3 = o.get("O3_ocr", {})
    o3_md = _md_err(o3) if "error" in o3 else f"**{o3.get('n_text')} text lines** read by PaddleOCR."
    o3_df = _df([{"text": i["text"], "confidence": round(i["confidence"], 3) if isinstance(i.get("confidence"), (int, float)) else None,
                  "box": [round(v) for v in i["bbox"]], "re-read": i.get("reread", "")} for i in o3.get("items", [])])

    o4 = o.get("O4_text_roles", {})
    if "error" in o4:
        o4_md, o4_df = _md_err(o4), pd.DataFrame()
    else:
        o4_md = (f"**Chart title:** {o4.get('chart_title') or '–'}  \n**Axis titles:** horizontal = "
                 f"{o4['axis_titles'].get('horizontal_axis') or '–'}, vertical = {o4['axis_titles'].get('vertical_axis') or '–'}  \n"
                 f"**Mode:** {o4.get('o4_mode')}  \n" +
                 "  \n".join(f"**{nm.replace('_', ' ')}:** {a.get('values_type')}, {a.get('n_ticks')} tick labels"
                             for nm, a in (o4.get("axes") or {}).items()))
        o4_df = _df([{"axis": nm.replace("_axis", ""), "order": t["position"], "text": t["text"], "tick pixel": round(t["estimated_pixel"], 1)}
                     for nm, a in (o4.get("axes") or {}).items() for t in a.get("tick_labels", [])])

    o5 = o.get("O5_data_extraction", {})
    if "error" in o5:
        o5_md, o5_df = _md_err(o5), pd.DataFrame()
    else:
        o5_md = (f"**Status:** {o5.get('status')} · **confidence:** {o5.get('confidence')} · {o5.get('o5_config')}  \n"
                 f"{o5.get('element_note') or ''}")
        o5_df = _df([{"axis": k, **{kk: v.get(kk) for kk in ("status", "scale", "a", "b", "n_used", "max_px_res", "reversed", "confidence")}}
                     for k, v in (o5.get("axes") or {}).items()])
    rw = o.get("O5_realworld", {})
    if not rw:
        rw_md, rw_df = "The real-world layer is switched off in `config.json` (`o5.realworld`).", pd.DataFrame()
    elif "error" in rw:
        rw_md, rw_df = _md_err(rw), pd.DataFrame()
    else:
        rw_md = (f"**Status:** {rw.get('status')} · **mode:** {rw.get('mode')} · **chart type:** {rw.get('chart_type_input')} → "
                 f"{rw.get('chart_type')} · **confidence:** {rw.get('confidence')}  \n**Plot area:** {rw.get('plot_area')}  \n"
                 f"**Elements:** {rw.get('elements')}  \n**Printed value labels:** {rw.get('printed_labels')}  \n**Series:** "
                 f"{', '.join(str(x.get('name')) for x in rw.get('series', [])) or '–'}")
        rw_df = _df([{"axis": k, "status": v.get("status"), "ticks used": ", ".join(map(str, v.get("ticks_used") or [])),
                      "ticks rejected": ", ".join(map(str, v.get("ticks_rejected") or [])), "on tick marks": v.get("tick_marks_used"),
                      "max px residual": v.get("max_px_res")} for k, v in (rw.get("axes") or {}).items()])

    data_df = _display(ci.get("data", []))
    clean = json.loads(open(files["chart_information"]).read()) if files.get("chart_information") else ci
    downloads = [files[k] for k in ("accessible_text", "accessible_audio", "json", "chart_information", "csv", "report",
                                    "annotated", "reconstructed") if files.get(k)]
    acc_text = (ci.get("accessible_text") or {}).get("full") or ""
    audio = files.get("accessible_audio")
    return (header_html(R), result_card(R), acc_text, gr.update(value=audio, visible=bool(audio)),
            data_df, files.get("reconstructed"), files.get("annotated"), method_html(R),
            o1_md, o1_df, o2_md, o2_df, o3_md, o3_df, o4_md, o4_df, o5_md, o5_df, rw_md, rw_df, clean, downloads)


EMPTY = {"data": ["category", "value"], "o1": ["chart type", "probability"], "o2": ["class", "confidence", "box (x0, y0, x1, y1)"],
         "o3": ["text", "confidence", "box", "re-read"], "o4": ["axis", "order", "text", "tick pixel"],
         "o5": ["axis", "status", "scale", "a", "b", "n_used", "max_px_res", "reversed", "confidence"],
         "rw": ["axis", "status", "ticks used", "ticks rejected", "on tick marks", "max px residual"]}
blank = lambda k: pd.DataFrame(columns=EMPTY[k])
WAIT = "_Appears after a chart is analysed._"


def reset():
    return (None, "auto", header_html(), PLACEHOLDER, "", gr.update(value=None, visible=False), blank("data"), None, None,
            "<p class='muted'>Appears after a chart is analysed.</p>",
            WAIT, blank("o1"), WAIT, blank("o2"), WAIT, blank("o3"), WAIT, blank("o4"), WAIT, blank("o5"), WAIT, blank("rw"), None, None)


# ================================================================================================ look
THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate", neutral_hue="slate", radius_size="md",
                       font=["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Inter", "Helvetica Neue", "Arial", "sans-serif"],
                       font_mono=["SF Mono", "Menlo", "Consolas", "monospace"])

CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
:focus-visible { outline: 3px solid var(--color-accent) !important; outline-offset: 2px; }

/* header */
.hero { padding: 22px 24px 18px; border-radius: 14px; border: 1px solid var(--border-color-primary);
        background: linear-gradient(135deg, color-mix(in srgb, var(--color-accent) 10%, transparent), transparent 70%); }
.hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.hero h1 { margin: 0; font-size: 28px; font-weight: 700; letter-spacing: -0.01em; }
.hero .tag { margin: 4px 0 0; color: var(--body-text-color-subdued); font-size: 15px; }
.hero .ver { font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 999px; white-space: nowrap;
             border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); }
.stages { list-style: none; display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 16px 0 0; padding: 0; }
.stages > li { margin: 0 !important; list-style: none; line-height: 1.2; }
.stages > li.stage { padding: 6px 12px; }
.stages .arrow { color: var(--body-text-color-subdued); padding: 0 2px; }
.stage { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; font-size: 13px;
         border: 1px solid var(--border-color-primary); background: var(--block-background-fill); }
.stage .code { font-weight: 700; }
.stage .time { color: var(--body-text-color-subdued); font-size: 12px; }
.stage .badge { display: inline-grid; place-items: center; width: 18px; height: 18px; border-radius: 50%; font-size: 11px;
                font-weight: 700; color: #fff; }
.stage.ok { border-color: #1a7f4b66; } .stage.ok .badge { background: #1a7f4b; }
.stage.warn { border-color: #b4690e88; } .stage.warn .badge { background: #b4690e; }
.stage.bad { border-color: #c0392b88; } .stage.bad .badge { background: #c0392b; }

/* cards */
.card { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 20px 22px;
        background: var(--block-background-fill); }
.card.empty h2 { margin: 0 0 6px; font-size: 18px; }
.card.empty p { margin: 0; color: var(--body-text-color-subdued); }
.result .lead { margin: 0 0 16px; font-size: 18px; line-height: 1.45; font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.tile { display: flex; flex-direction: column; gap: 2px; padding: 12px 14px; border-radius: 10px;
        border: 1px solid var(--border-color-primary); background: var(--background-fill-secondary); }
.tile .k { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--body-text-color-subdued); }
.tile .v { font-size: 20px; font-weight: 700; }
.tile .v small { font-size: 13px; font-weight: 500; color: var(--body-text-color-subdued); }
.tile .s { font-size: 12px; color: var(--body-text-color-subdued); min-height: 1em; }
.tile.conf-high { border-left: 4px solid #1a7f4b; } .tile.conf-medium { border-left: 4px solid #b4690e; }
.tile.conf-low { border-left: 4px solid #c0392b; }
.callout { margin-top: 14px; padding: 10px 14px; border-radius: 10px; border: 1px solid #b4690e66;
           background: color-mix(in srgb, #b4690e 9%, transparent); font-size: 14px; }
.callout ul { margin: 4px 0 0 18px; padding: 0; }
@media (max-width: 900px) { .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

/* description */
#acc-text textarea { font-size: 16px !important; line-height: 1.6 !important; }
.section-title { margin: 6px 0 -4px; font-size: 15px; font-weight: 700; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--body-text-color-subdued); margin-top: 6px; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }

/* method tab */
.method table.cmp { border-collapse: collapse; margin: 8px 0 14px; font-size: 14px; }
.method caption { text-align: left; font-size: 13px; color: var(--body-text-color-subdued); padding-bottom: 6px; }
.method table.cmp { border: 0 !important; border-style: hidden !important; }
.method table.cmp th, .method table.cmp td { border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; }
.method th, .method td { border-bottom: 1px solid var(--border-color-primary) !important; padding: 7px 18px 7px 0;
                         text-align: left; font-weight: normal; }
.method thead th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--body-text-color-subdued); }
.method tbody th { font-weight: 600; }
.method h3 { font-size: 15px; margin: 10px 0 4px; }
.method .pill { font-size: 11px; font-weight: 600; padding: 1px 8px; border-radius: 999px; margin-left: 6px;
                background: color-mix(in srgb, var(--color-accent) 18%, transparent); }
.muted { color: var(--body-text-color-subdued); font-size: 13px; }
#analyse-btn { font-size: 16px; }
footer { display: none !important; }
"""

ANNOT_LEGEND = ("<div class='legend' aria-label='Colours on the annotated image'>"
                "<span><i style='background:#787878'></i>bars</span><span><i style='background:#00a0ff'></i>lines</span>"
                "<span><i style='background:#ff8c00'></i>data points</span><span><i style='background:#1e50ff'></i>tick labels</span>"
                "<span><i style='background:#c800c8'></i>value read</span><span><i style='background:#00aa00'></i>printed value used</span>"
                "<span><i style='background:#969696'></i>plot area</span></div>")

# ================================================================================================ layout
with gr.Blocks(title="Chart Reader") as demo:
    head = gr.HTML(header_html())
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=320):
            gr.HTML("<h2 class='section-title'>1 · Your chart</h2>")
            # image_mode=None: Gradio passes the uploaded file as it is. Its default ("RGB") drops the alpha channel, which
            # turns transparent charts black; chartreader.image_input handles transparency and EXIF rotation instead.
            inp = gr.Image(type="filepath", label="Chart image", sources=["upload", "clipboard"], height=330, image_mode=None)
            ctype = gr.Dropdown([("Detect automatically (O1)", "auto")] + [(TYPE_LABEL.get(c, c), c) for c in CHART_TYPES],
                                value="auto", label="Chart type",
                                info="Leave on automatic, or set it if you know the type")
            with gr.Row():
                clear = gr.Button("Clear", variant="secondary", size="lg")
                btn = gr.Button("Analyse chart", variant="primary", size="lg", elem_id="analyse-btn", scale=2)
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=[inp], label="Or try an example")
            with gr.Accordion("How it works", open=False):
                gr.Markdown(
                    "1. **O1** recognises the chart type (ResNet50).\n"
                    "2. **O2** finds bars, lines, points and text regions (YOLO11n).\n"
                    "3. **O3** reads every piece of text (PaddleOCR).\n"
                    "4. **O4** decides what each text is: title, axis title, tick label, legend.\n"
                    "5. **O5** converts pixels to values using the tick labels, then reads every bar, point or line.\n\n"
                    "The result is described in plain sentences for screen readers, read aloud on macOS, and saved with "
                    "the data in `results/`. Values are measured from the image, so check them when the confidence is not high.")
        with gr.Column(scale=7, min_width=420):
            gr.HTML("<h2 class='section-title'>2 · Result</h2>")
            card = gr.HTML(PLACEHOLDER)
            acc = gr.Textbox(label="Accessible description: what a screen reader reads out", lines=9, max_lines=22,
                             interactive=False, buttons=["copy"], elem_id="acc-text",
                             placeholder="The full description of the chart appears here.")
            acc_audio = gr.Audio(label="Listen", type="filepath", interactive=False, visible=False)
            with gr.Tabs():
                with gr.Tab("Data"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, min_width=280):
                            data = gr.Dataframe(blank("data"), label="Extracted values (rounded; data.csv has full precision)",
                                                interactive=False, max_height=420, buttons=["copy", "fullscreen"])
                        with gr.Column(scale=4, min_width=260):
                            recon = gr.Image(label="Redrawn from the values", interactive=False, height=300)
                with gr.Tab("Annotated image"):
                    annotated = gr.Image(label="What each objective found on the image", interactive=False)
                    gr.HTML(ANNOT_LEGEND)
                with gr.Tab("How it was read"):
                    method = gr.HTML("<p class='muted'>Appears after a chart is analysed.</p>")
                with gr.Tab("Objective details"):
                    with gr.Tabs():
                        with gr.Tab("O1 Type"):
                            o1_md = gr.Markdown(WAIT); o1_df = gr.Dataframe(blank("o1"), interactive=False)
                        with gr.Tab("O2 Parts"):
                            o2_md = gr.Markdown(WAIT); o2_df = gr.Dataframe(blank("o2"), interactive=False, max_height=360)
                        with gr.Tab("O3 OCR"):
                            o3_md = gr.Markdown(WAIT); o3_df = gr.Dataframe(blank("o3"), interactive=False, max_height=360, wrap=True)
                        with gr.Tab("O4 Roles"):
                            o4_md = gr.Markdown(WAIT); o4_df = gr.Dataframe(blank("o4"), interactive=False, max_height=360)
                        with gr.Tab("O5 C2"):
                            o5_md = gr.Markdown(WAIT); o5_df = gr.Dataframe(blank("o5"), interactive=False)
                        with gr.Tab("O5 Real-world"):
                            rw_md = gr.Markdown(WAIT); rw_df = gr.Dataframe(blank("rw"), interactive=False, wrap=True)
                with gr.Tab("JSON"):
                    js = gr.JSON(label="chart_information.json", open=True, max_height=520)
                with gr.Tab("Downloads"):
                    dl = gr.File(file_count="multiple", interactive=False,
                                 label="Description (.txt, .wav), result.json, chart_information.json, data.csv, report.md, images")

    outputs = [head, card, acc, acc_audio, data, recon, annotated, method,
               o1_md, o1_df, o2_md, o2_df, o3_md, o3_df, o4_md, o4_df, o5_md, o5_df, rw_md, rw_df, js, dl]
    btn.click(analyse, [inp, ctype], outputs, show_progress="full")
    clear.click(reset, None, [inp, ctype] + outputs)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)),
                theme=THEME, css=CSS, footer_links=[])
