"""Command line: run the O1 -> O5 pipeline on one image or a folder of images.

    python run_cli.py examples/vertical_bar.png
    python run_cli.py my_charts/ --out results
    python run_cli.py chart.jpg --type line          # override O1's chart type
"""
import argparse
import sys
from pathlib import Path

from chartreader import ChartReader, CHART_TYPES


def show(R):
    o, ci = R["objectives"], R["chart_information"]
    print("\n" + "=" * 90 + f"\n{R['image']}  ({R['image_size'][0]}x{R['image_size'][1]})\n" + "=" * 90)
    o1 = o.get("O1_chart_type", {})
    if "error" in o1:
        print("O1 chart type :", o1["error"])
    else:
        conf = f", {o1['confidence']:.2f}" if "confidence" in o1 else ""
        print(f"O1 chart type : {o1.get('chart_type')} ({o1.get('source')}{conf})")
    o2 = o.get("O2_components", {})
    print("O2 components :", o2.get("error") or o2.get("counts"))
    o3 = o.get("O3_ocr", {})
    if "error" in o3:
        print("O3 OCR        :", o3["error"])
    else:
        print(f"O3 OCR        : {o3.get('n_text')} text lines:", ", ".join(i["text"] for i in o3.get("items", [])[:12]))
    o4 = o.get("O4_text_roles", {})
    if "error" in o4:
        print("O4 text roles :", o4["error"])
    else:
        print(f"O4 title      : {o4.get('chart_title')!r} | axis titles {o4.get('axis_titles')}")
        for nm, a in (o4.get("axes") or {}).items():
            print(f"O4 {nm:15s}: {a.get('values_type')}, ticks {[t['text'] for t in a.get('tick_labels', [])][:12]}")
    o5 = o.get("O5_data_extraction", {})
    if "error" in o5:
        print("O5 extraction :", o5["error"])
    else:
        print(f"O5 baseline   : {o5.get('status')}, {len(o5.get('data') or [])} values, confidence {o5.get('confidence') or 0:.2f}")
    rw = o.get("O5_realworld")
    if rw:
        if "error" in rw:
            print("O5 real-world :", rw["error"])
        else:
            print(f"O5 real-world : {rw.get('status')}, {len(rw.get('rows') or [])} values ({rw.get('mode')}), "
                  f"confidence {rw.get('confidence') or 0:.2f}")
            for n in rw.get("notes", []):
                print("                -", n)
    print(f"Reported      : {R.get('final_source')}")
    acc = (R.get("chart_information", {}).get("accessible_text") or {}).get("full")
    if acc:
        print("\nAccessible description:\n" + acc)
    print("-" * 90 + f"\nSUMMARY: {ci.get('summary')}")
    for r in ci.get("data", [])[:15]:
        print("   ", r)
    if len(ci.get("data", [])) > 15:
        print(f"    ... {len(ci['data']) - 15} more")
    for w in ci.get("warnings", []):
        print("WARNING:", w)
    if R.get("output_files"):
        folder = Path(R["output_files"]["report"]).parent
        print(f"saved {len(R['output_files'])} files in {folder}")


def main():
    ap = argparse.ArgumentParser(description="Chart image -> machine-readable data (O1 to O5)")
    ap.add_argument("images", nargs="+", help="image files or folders")
    ap.add_argument("--type", choices=CHART_TYPES, default=None, help="set the chart type instead of using O1")
    ap.add_argument("--out", default=None, help="output folder (default: results/)")
    ap.add_argument("--config", default=None, help="config.json to use")
    a = ap.parse_args()
    files = []
    for s in a.images:
        p = Path(s)
        files += sorted(q for q in p.iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff")) if p.is_dir() else [p]
    if not files:
        sys.exit("no images found")
    reader = ChartReader(a.config)
    try:
        for f in files:
            sfx = f.suffix.lower().lstrip(".")
            out = Path(a.out) / (f"{f.stem}_{sfx}" if sfx else f.stem) if a.out else None
            show(reader.run(f, chart_type=a.type, out_dir=out))
    finally:
        reader.close()


if __name__ == "__main__":
    main()
