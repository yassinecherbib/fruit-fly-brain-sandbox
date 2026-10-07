"""Export the pinned FlyGym visual mesh for the local browser renderer."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.body import FlyGymVNCProxy

body = FlyGymVNCProxy(seed=7)
try:
    model = body.view_model()
    model["source"] = "NeLy-EPFL/flygym@38c8ec61034cd59bc5ba0de20688d4a3c0000d60"
    model["attribution"] = "FlyGym / NeuroMechFly (NeLy-EPFL), Apache-2.0"
    path = ROOT / "src/flybrain/static/fly-model.json"
    path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"path": str(path), "bytes": path.stat().st_size, "geoms": len(model["geoms"])}))
finally:
    body.close()
