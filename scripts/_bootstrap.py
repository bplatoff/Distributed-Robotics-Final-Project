"""Put src/ on the path so the scripts run without an editable install.

Also provides ``require``, which turns a missing analysis dependency into an
actionable message. The split matters in practice: ``animate.py`` needs only NumPy and
Matplotlib and so runs in a bare environment, while the scripts that read the result
tables need pandas. Without this, running one of those in the wrong environment gives a
bare ``ModuleNotFoundError`` with no hint that another environment would work.
"""

import importlib
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def require(*modules: str) -> None:
    """Exit with a clear message if any of ``modules`` is not importable."""
    missing = []
    for m in modules:
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
    if not missing:
        return
    names = ", ".join(missing)
    sys.exit(
        f"error: this script needs {names}, which is not installed in the active\n"
        f"       Python ({sys.executable}).\n\n"
        f"  Use the project environment:   conda activate capcov\n"
        f"  or create it:                  conda env create -f environment.yml\n"
        f"  or install directly:           python -m pip install {' '.join(missing)}\n\n"
        f"  Note: scripts/animate.py needs only NumPy and Matplotlib and runs anywhere."
    )
