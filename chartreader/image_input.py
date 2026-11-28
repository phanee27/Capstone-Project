"""Load a chart image the same way for every objective.

O1 and O3 read the image with PIL, O2 (Ultralytics) reads it with OpenCV. The two disagree on two kinds of file:

* EXIF-rotated photos (phones store the pixels sideways and an "orientation" tag). OpenCV turns the image upright, PIL
  does not, so O2's boxes and O3's text boxes end up in different coordinate frames and the values come out wrong.
* Transparent images (RGBA, LA, or palette with transparency). Both libraries drop the alpha channel and keep whatever
  colour is stored under it. Many exporters (SVG renderers, browsers) store black there, so black text on a transparent
  background becomes black on black and OCR finds nothing.

load_rgb() returns the image as a person would see it: upright, with transparency laid over white. When that differs
from what OpenCV would read from the original file, prepare() writes a lossless PNG copy for O2 and O3 to read, so all
objectives see exactly the same pixels. Ordinary RGB/greyscale PNG and JPEG files are passed through untouched.
"""
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

OPENCV_SAFE = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _has_alpha(im):
    """True only when some pixel is actually see-through (many tools save opaque charts as RGBA with alpha 255)."""
    if not (im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (im.mode == "P" and "transparency" in im.info)):
        return False
    return im.convert("RGBA").getchannel("A").getextrema()[0] < 255


def load_rgb(path):
    """-> (PIL RGB image as displayed, list of notes on what was changed; empty when nothing was)."""
    im = Image.open(path)
    im.load()
    notes = []
    try:
        orientation = im.getexif().get(0x0112, 1)
    except Exception:
        orientation = 1
    if orientation not in (None, 1):
        im = ImageOps.exif_transpose(im)
        notes.append("turned upright using the photo's EXIF orientation tag")
    if _has_alpha(im):
        rgba = im.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(white, rgba)
        notes.append("transparent background filled with white")
    if getattr(im, "n_frames", 1) > 1:
        notes.append("first frame of an animated image used")
    if im.mode not in ("RGB", "L", "P", "RGBA", "LA") and not notes:     # opaque RGBA/LA: OpenCV and PIL agree
        notes.append(f"converted from {im.mode} to RGB")
    if Path(path).suffix.lower() not in OPENCV_SAFE and not notes:
        notes.append(f"converted from {Path(path).suffix.lower() or 'an unknown format'} to PNG for the detector")
    return im.convert("RGB"), notes


class PreparedImage:
    """Context manager: .img (RGB), .path (file for O2/O3 to read), .notes. Removes its temporary copy on exit."""

    def __init__(self, path):
        self.source = Path(path)
        self.img, self.notes = load_rgb(self.source)
        self._tmp = None
        self.path = self.source
        if self.notes:
            self._tmp = tempfile.mkdtemp(prefix="chartreader_")
            self.path = Path(self._tmp) / f"{self.source.stem}.png"
            self.img.save(self.path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None
