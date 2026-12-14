"""Entry point for Vercel: it finds this file and serves `app`. To run on your own computer, use run.bat."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from run import app  # noqa: E402, F401  (the backend folder must be on the path first)
