"""chartreader - Making Chart Images Machine-Readable for Accessibility (O1 -> O5 pipeline)."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")        # macOS: torch and other libraries may each bring libomp
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # Apple Silicon: run unsupported ops on CPU

from .pipeline import ChartReader, CHART_TYPES, APP_VERSION  # noqa: E402

__all__ = ["ChartReader", "CHART_TYPES", "APP_VERSION"]
__version__ = APP_VERSION
