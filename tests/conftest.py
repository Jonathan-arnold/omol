import os
import sys

if sys.platform == "darwin":  # torch + numpy each ship libomp on macOS
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
