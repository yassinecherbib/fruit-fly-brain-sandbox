"""Export pinned physical mesh geometry; compact unused vertices, never poses."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.flight import FlyBodyFlightProxy


def main():
    body = FlyBodyFlightProxy(root=ROOT)
    try:
        model = body.view_model()
        for mesh in model["meshes"].values():
            vertices, faces = np.asarray(mesh["vertices"]), np.asarray(mesh["faces"])
            used, mapped = np.unique(faces, return_inverse=True)
            mesh["vertices"] = vertices[used].tolist()
            mesh["faces"] = mapped.reshape(faces.shape).tolist()
        path = ROOT / "src/flybrain/static/flight-model.json.gz"
        payload = json.dumps(model, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
        print(f"Exported {len(model['geoms'])} physical meshes; {path.stat().st_size} compressed bytes")
    finally:
        body.close()


if __name__ == "__main__":
    main()
