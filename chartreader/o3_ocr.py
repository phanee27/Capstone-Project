"""O3 - OCR (PaddleOCR, the engine selected in O3). Runs in a worker process by default."""
import json
import subprocess
import sys
import threading
import time
import queue

from .config import PROJECT_ROOT
from .ocr_worker import PREFIX


class OCREngine:
    """read(image_path) -> [{'text', 'confidence', 'bbox': [x0, y0, x1, y1]}] in ORIGINAL image pixels.
    mode='subprocess' (default): PaddleOCR in a persistent child process. mode='inprocess': in this process."""

    def __init__(self, max_side=1600, mode="subprocess", startup_timeout=900, reread_vertical=True):
        self.max_side, self.mode, self.reread_vertical = max_side, mode, reread_vertical
        self._proc = self._reader = None
        self.startup_timeout = startup_timeout

    # ------------------------------------------------------------------ subprocess mode
    def _start(self):
        self._proc = subprocess.Popen([sys.executable, "-u", "-m", "chartreader.ocr_worker"], cwd=str(PROJECT_ROOT),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1)
        self._q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        print("Starting PaddleOCR (the first run downloads its models; this can take a few minutes) ...", flush=True)
        msg = self._get(self.startup_timeout)
        if not msg.get("ready"):
            raise RuntimeError(f"OCR worker did not start: {msg}")

    def _pump(self):
        for line in self._proc.stdout:
            if line.startswith(PREFIX):
                self._q.put(json.loads(line[len(PREFIX):]))
        self._q.put({"error": "OCR worker exited"})

    def _get(self, timeout):
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("OCR worker did not answer in time")

    def read(self, image_path):
        if self.mode == "inprocess":
            if self._reader is None:
                from .ocr_worker import PaddleReader
                self._reader = PaddleReader()
            return self._reader.read(str(image_path), self.max_side, self.reread_vertical)
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        self._proc.stdin.write(json.dumps({"image": str(image_path), "max_side": self.max_side,
                                           "reread_vertical": self.reread_vertical}) + "\n")
        self._proc.stdin.flush()
        msg = self._get(600)
        if "error" in msg:
            raise RuntimeError("OCR failed: " + msg["error"])
        return msg["items"]

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"quit": True}) + "\n"); self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        self._proc = None
