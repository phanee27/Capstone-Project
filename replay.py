"""Re-run the real-world O5 layer on saved results, without running O1, O2 or OCR again.

    python replay.py results/                       # every folder under results/ that has a result.json
    python replay.py results/my_chart               # one folder
    python replay.py results/ --images ~/charts     # where the original images are (if not saved in the folders)

The original image is needed for line tracing and colours. It is found as <folder>/input.* (saved by v1.1+),
or <--images>/<image name>. For results saved by v1.0 (no input copy) the image is rebuilt from annotated.png by
erasing the boxes and marks the app drew on it (APPROXIMATE: pixels under the drawn marks are filled from their
neighbours). Writes <folder>/replay.json and prints baseline-vs-new for every chart.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chartreader import realworld, report, accessible  # noqa: E402
from chartreader.image_input import load_rgb  # noqa: E402


def rebuild_from_annotated(folder, R):
    """Undo visualize.annotate(): draw the same shapes into a mask and fill those pixels from their neighbours."""
    im = Image.open(folder / "annotated.png").convert("RGB")
    mask = Image.new("L", im.size, 0); d = ImageDraw.Draw(mask)
    o = R["objectives"]
    for det in o.get("O2_components", {}).get("detections", []):
        d.rectangle(det["bbox"], outline=255, width=1)
    o4 = o.get("O4_text_roles", {})
    for nm in ("horizontal_axis", "vertical_axis"):
        for t in (o4.get("axes") or {}).get(nm, {}).get("tick_labels", []):
            d.rectangle(t["bbox"], outline=255, width=2)
    if o4.get("chart_title_bbox"):
        d.rectangle(o4["chart_title_bbox"], outline=255, width=2)
    for b in (o4.get("axis_title_bboxes") or {}).values():
        d.rectangle(b, outline=255, width=2)
    o5 = o.get("O5_data_extraction", {})
    ct = o.get("O1_chart_type", {}).get("chart_type")
    bars = [det["bbox"] for det in o.get("O2_components", {}).get("detections", []) if det["class"] == "bar"]
    for r in o5.get("data", []) or []:
        x = y = None
        if r.get("px_x") is not None and r.get("px_y") is not None:
            x, y = r["px_x"], r["px_y"]
        elif r.get("px") is not None and r.get("elem") is not None and r["elem"] < len(bars):
            b = bars[r["elem"]]
            x, y = ((b[0] + b[2]) / 2, r["px"]) if ct == "vertical_bar" else (r["px"], (b[1] + b[3]) / 2)
        if x is None:
            continue
        d.line([x - 4, y - 4, x + 4, y + 4], fill=255, width=2); d.line([x - 4, y + 4, x + 4, y - 4], fill=255, width=2)
    a = np.asarray(im).copy(); m = np.asarray(mask) > 0
    m = m | np.pad(m, 1)[2:, 1:-1] | np.pad(m, 1)[:-2, 1:-1]          # one pixel of margin (anti-aliasing)
    try:
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(m, return_indices=True)
        a = a[iy, ix]
    except Exception:
        a[m] = np.median(a[~m], 0)
    return a, "rebuilt from annotated.png (approximate)"


def find_image(folder, R, images_dir):
    for p in sorted(folder.glob("input.*")):
        im, _ = load_rgb(p)                                       # same loading as the app (upright, alpha on white)
        if list(im.size) == list(R.get("image_size", im.size)):     # a folder can hold an older, different input
            return np.asarray(im), str(p.name)
    if images_dir:
        p = Path(images_dir) / R["image"]
        if p.is_file():
            return np.asarray(load_rgb(p)[0]), str(p)
    if (folder / "annotated.png").is_file():
        return rebuild_from_annotated(folder, R)
    raise FileNotFoundError(f"no image for {folder}")


def replay(folder, images_dir=None, chart_type=None, tol_px=5.0):
    R = json.load(open(folder / "result.json"))
    rgb, src = find_image(folder, R, images_dir)
    o = R["objectives"]
    ct = chart_type or o.get("O1_chart_type", {}).get("chart_type")
    rw = realworld.extract(ct, o.get("O1_chart_type"), o.get("O2_components"), o.get("O3_ocr"), o.get("O4_text_roles"),
                           rgb, {"tol_px": tol_px})
    rw["image_source"] = src
    (folder / "replay.json").write_text(json.dumps(rw, indent=1, ensure_ascii=False))
    base = o.get("O5_data_extraction", {})
    # updated chart information + accessible description, next to (not over) the app's own files
    R2 = dict(R); R2["objectives"] = dict(o); R2["objectives"]["O5_realworld"] = rw
    ok_rw = rw.get("status") in ("ok", "no_axes:printed_values", "relative_only") and rw.get("rows")
    R2["final_source"] = "real-world layer" if ok_rw and not (rw["status"] != "ok" and base.get("status") == "ok") else "baseline O5"
    R2["warnings"] = rw.get("warnings", []) if R2["final_source"] == "real-world layer" else R.get("warnings", [])
    ci = report.build_chart_information(R2)
    ci["accessible_text"] = accessible.describe(ci)
    rw["accessible_text"] = ci["accessible_text"]
    (folder / "replay_chart_information.json").write_text(json.dumps(ci, indent=1, ensure_ascii=False, default=str))
    (folder / "replay_accessible_summary.txt").write_text(ci["accessible_text"]["full"] + "\n")
    return R, base, rw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("--images", default=None); ap.add_argument("--tol", type=float, default=5.0)
    a = ap.parse_args()
    p = Path(a.path)
    folders = [p] if (p / "result.json").is_file() else sorted(f.parent for f in p.glob("*/result.json"))
    print(f"{'chart':45s} {'baseline O5':38s} {'real-world layer':45s}")
    for f in folders:
        try:
            R, base, rw = replay(f, a.images, tol_px=a.tol)
        except Exception as e:
            print(f"{f.name[:45]:45s} replay failed: {e!r}"); continue
        b = f"{base.get('status', '-')} ({len(base.get('data') or [])} values)"
        n = f"{rw['status']} ({len(rw['rows'])} values, {rw['mode']})"
        print(f"{f.name[:45]:45s} {b[:38]:38s} {n:45s}")
        print(f"{'':45s} -> {rw['accessible_text']['short'][:200]}")


if __name__ == "__main__":
    main()
