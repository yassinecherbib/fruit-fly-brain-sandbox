from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.kaggle_notebook import build_notebook


def main() -> int:
    notebook = build_notebook(ROOT)
    serialized = json.dumps(notebook, indent=1) + "\n"
    for target in (ROOT / "notebooks/kaggle_exact_recurrence.ipynb", ROOT / ".kaggle-exact-submit/kaggle_exact_recurrence.ipynb"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8")
    print("Generated current-source notebook and private submission copy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
