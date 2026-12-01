"""Launch the interactive simulator.

    python -m webapp [--port 8000] [--host 127.0.0.1] [--reload]
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path
from threading import Timer

# capcov is path-imported rather than installed, matching scripts/_bootstrap.py, so the
# app runs straight from a clone with no install step.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    try:
        import uvicorn
    except ImportError:
        sys.exit(
            "error: the web app needs fastapi and uvicorn, which are not installed in\n"
            f"       the active Python ({sys.executable}).\n\n"
            "  conda activate capcov        # or\n"
            "  python -m pip install fastapi 'uvicorn[standard]'"
        )

    url = f"http://{args.host}:{args.port}"
    print(f"interactive coverage simulator -> {url}")
    if not args.no_browser:
        Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(
        "webapp.server:app", host=args.host, port=args.port, reload=args.reload,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
