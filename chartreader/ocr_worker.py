"""O3 OCR worker: PaddleOCR in its own process (keeps Paddle and PyTorch apart).

Protocol: one JSON request per line on stdin  {"image": "<path>", "max_side": 1600}
          one reply per line on stdout, prefixed with @@JSON@@  {"items": [...], "sec": ...} or {"error": "..."}
Everything else PaddleOCR prints is ignored by the client.
"""
import json
import os
import sys
import time

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
PREFIX = "@@JSON@@"


def parse_paddle_result(result):
    import numpy as np
    rows = []
    for page in result or []:
        raw = getattr(page, "json", None)
        if raw is None and isinstance(page, dict):
            raw = page
        if callable(raw):
            raw = raw()
        if isinstance(raw, str):
            raw = json.loads(raw)
        raw = raw.get("res", raw)
        texts, scores = raw.get("rec_texts", []), raw.get("rec_scores", [])
        polys = raw.get("rec_polys", None)
        if polys is None or len(polys) == 0:
            polys = raw.get("dt_polys", [])
        for i, t in enumerate(texts):
            t = str(t).strip()
            if not t or i >= len(polys):
                continue
            p = np.asarray(polys[i], dtype=float).reshape(-1, 2)
            rows.append({"text": t, "confidence": float(scores[i]) if i < len(scores) else None,
                         "bbox": [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]})
    return rows


class PaddleReader:
    """Same settings as the O3 evaluation: lang='en', document orientation / unwarping / text-line orientation off."""
    def __init__(self):
        from paddleocr import PaddleOCR
        dev = "cpu"
        try:
            import paddle
            if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
                dev = "gpu:0"
        except Exception:
            pass
        kw = dict(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
        try:
            self.ocr = PaddleOCR(device=dev, **kw)
        except Exception:
            self.ocr = PaddleOCR(device="cpu", **kw)

    def read(self, image_path, max_side=1600, reread_vertical=True):
        import numpy as np
        from PIL import Image
        im = Image.open(image_path).convert("RGB")
        w, h = im.size
        s = min(1.0, max_side / max(w, h))
        if s < 1:
            im = im.resize((int(round(w * s)), int(round(h * s))), Image.BOX)   # area averaging, like cv2.INTER_AREA in O3
        bgr = np.asarray(im)[:, :, ::-1].copy()
        rows = parse_paddle_result(self.ocr.predict(input=bgr))
        if reread_vertical:
            rows = self.reread_vertical(im, rows)
        out = []
        for r in rows:
            o = {"text": r["text"], "confidence": r["confidence"], "bbox": [round(v / s, 2) for v in r["bbox"]]}
            for k in ("text_original", "reread"):
                if k in r:
                    o[k] = r[k]
            out.append(o)
        return out

    def reread_vertical(self, im, rows):
        """Rotated text (y-axis titles) is read poorly with text-line orientation off: e.g. 'Number of police officers'
        came back as 'Nurm o  o off  fers'. Each tall, narrow box is cut out, turned 90 degrees both ways and read again;
        the new reading replaces the old one only when PaddleOCR is more confident in it."""
        import numpy as np
        from PIL import Image, ImageOps
        W, H = im.size
        for r in rows:
            x0, y0, x1, y1 = r["bbox"]
            bw, bh = x1 - x0, y1 - y0
            if bh < 1.8 * max(bw, 1) or bh < 20:
                continue
            try:
                crop = im.crop((int(max(x0 - 3, 0)), int(max(y0 - 3, 0)), int(min(x1 + 3, W)), int(min(y1 + 3, H))))
                best = None
                for ang in (-90, 90):
                    c = crop.rotate(ang, expand=True, fillcolor=(255, 255, 255))
                    if c.size[1] < 48:
                        f = 48.0 / c.size[1]
                        c = c.resize((int(c.size[0] * f), 48), Image.BICUBIC)
                    c = ImageOps.expand(c, border=16, fill=(255, 255, 255))
                    res = parse_paddle_result(self.ocr.predict(input=np.asarray(c)[:, :, ::-1].copy()))
                    if not res:
                        continue
                    res.sort(key=lambda q: q["bbox"][0])
                    txt = " ".join(q["text"] for q in res).strip()
                    sc = float(np.mean([q["confidence"] or 0.0 for q in res]))
                    if txt and (best is None or sc > best[1]):
                        best = (txt, sc, ang)
                if best is not None and best[1] >= max(0.6, (r["confidence"] or 0.0) + 0.02) and len(best[0]) >= 2:
                    r["text_original"], r["text"], r["confidence"] = r["text"], best[0], best[1]
                    r["reread"] = f"rotated {'clockwise' if best[2] < 0 else 'anticlockwise'}"
            except Exception:
                continue
        return rows


def main():
    reader = PaddleReader()
    print(PREFIX + json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("quit"):
                break
            t0 = time.time()
            items = reader.read(req["image"], float(req.get("max_side", 1600)), bool(req.get("reread_vertical", True)))
            print(PREFIX + json.dumps({"items": items, "sec": time.time() - t0}), flush=True)
        except Exception as e:
            print(PREFIX + json.dumps({"error": repr(e)[:500]}), flush=True)


if __name__ == "__main__":
    main()
