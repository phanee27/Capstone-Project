"""Engineering check (no trained models needed): every objective must see the SAME pixels for awkward input files.

Before app 1.3.1, two kinds of file broke this:
  * transparent PNGs with black stored under the alpha channel -> black text on black, OCR found nothing;
  * EXIF-rotated phone JPEGs -> O2 (OpenCV) read them upright, O1/O3 (PIL) sideways, so boxes did not line up.

    python tests/make_examples.py && python tests/test_input_prep.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from chartreader import ChartReader  # noqa: E402
from chartreader.image_input import PreparedImage, load_rgb  # noqa: E402
from chartreader.o4_text_roles import TextRoleAnalyzer  # noqa: E402
from test_offline import FakeO1, FakeO2, FakeOCR, check  # noqa: E402


def cv2_read(path):
    import cv2                                         # what Ultralytics (O2) uses to read an image file
    return cv2.imread(str(path))[:, :, ::-1]


def test_plain_file_untouched(tmp):
    p = tmp / "plain.png"
    Image.open(ROOT / "examples" / "vertical_bar.png").convert("RGB").save(p)
    with PreparedImage(p) as prep:
        assert prep.notes == [] and prep.path == p, prep.notes
    q = tmp / "opaque_rgba.png"                        # matplotlib's default: RGBA, every pixel alpha 255
    Image.open(p).convert("RGBA").save(q)
    with PreparedImage(q) as prep:
        assert prep.notes == [] and prep.path == q, prep.notes
    print("plain RGB PNG and opaque RGBA PNG: passed to the models unchanged")


def make_transparent(src, dst):
    a = np.asarray(Image.open(src).convert("RGBA")).copy()
    bg = (a[..., :3] >= 250).all(-1)
    a[bg] = 0                                          # SVG/browser-style export: transparent pixels stored as black
    Image.fromarray(a, "RGBA").save(dst)


def test_transparent(tmp):
    p = tmp / "transparent.png"
    make_transparent(ROOT / "examples" / "vertical_bar.png", p)
    assert (np.asarray(Image.open(p).convert("RGB"))[0, 0] == 0).all(), "test image should be black under alpha"
    with PreparedImage(p) as prep:
        assert "transparent background filled with white" in prep.notes, prep.notes
        assert (np.asarray(prep.img)[0, 0] == 255).all()
        assert np.array_equal(cv2_read(prep.path), np.asarray(prep.img)), "O2 would see different pixels"
        tmp_copy = prep.path
    assert not tmp_copy.exists(), "temporary copy not removed"
    print("transparent PNG: background white, O2 and O1/O3 see the same pixels, temp copy removed")


def test_exif_rotated(tmp):
    upright = Image.open(ROOT / "examples" / "vertical_bar.png").convert("RGB")
    p = tmp / "phone.jpg"
    ex = Image.Exif(); ex[0x0112] = 6                  # stored rotated; viewer turns it 90 degrees clockwise
    upright.transpose(Image.ROTATE_90).save(p, exif=ex, quality=95)
    img, notes = load_rgb(p)
    assert img.size == upright.size, (img.size, upright.size)
    assert any("EXIF" in n for n in notes), notes
    with PreparedImage(p) as prep:
        a, b = cv2_read(prep.path).astype(int), np.asarray(prep.img).astype(int)
        assert a.shape == b.shape and np.abs(a - b).mean() < 1.0, "O2 and O1/O3 frames differ"
    print("EXIF-rotated JPEG: upright, same frame for every objective")


def test_pipeline_transparent(tmp):
    """Whole pipeline (stand-in O1/O2/OCR, real O4 rules + O5) on the transparent chart: values must still be right,
    and the file O2 and O3 open must hold exactly the pixels O5 measures."""
    fx = json.load(open(ROOT / "tests" / "fixtures" / "vertical_bar.json"))
    p = tmp / "vertical_bar_transparent.png"
    make_transparent(ROOT / "examples" / "vertical_bar.png", p)
    seen = {}

    class SpyO2(FakeO2):
        def predict(self, path):
            seen["o2"] = cv2_read(path); return super().predict(path)

    class SpyOCR(FakeOCR):
        def read(self, path):
            seen["o3"] = np.asarray(Image.open(path).convert("RGB")); return super().read(path)

    reader = ChartReader(o1=FakeO1("vertical_bar"), o2=SpyO2(fx), ocr=SpyOCR(fx), o4=TextRoleAnalyzer(None, "rules"),
                         verbose=False)
    R = reader.run(p, out_dir=tmp / "out")
    rgb = np.asarray(load_rgb(p)[0])
    assert np.array_equal(seen["o2"], rgb) and np.array_equal(seen["o3"], rgb), "objectives saw different pixels"
    assert R.get("input_preparation"), "input preparation not recorded"
    assert "Input image transparent background filled with white" in Path(R["output_files"]["report"]).read_text()
    check("transparent vertical_bar", R, fx)


def main():
    assert (ROOT / "tests" / "fixtures" / "vertical_bar.json").is_file(), "run tests/make_examples.py first"
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_plain_file_untouched(tmp)
        test_transparent(tmp)
        test_exif_rotated(tmp)
        test_pipeline_transparent(tmp)
    print("\nINPUT PREPARATION TEST PASSED")


if __name__ == "__main__":
    main()
