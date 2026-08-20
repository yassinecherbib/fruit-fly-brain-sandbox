from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "flybrain.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        access_log=False,
    )
