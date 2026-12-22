import os
import sys

# Make backend/ importable for all tests (backend/app.py, backend/api, backend/core)
_BACKEND = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)
