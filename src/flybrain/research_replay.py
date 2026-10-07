"""Read-only preview of a verified research recording, separate from qualification."""
from pathlib import Path
import json
from functools import lru_cache

from .recording import file_sha256
from .replay import read_replay_page


def status(root: Path) -> dict:
    manifest = root / "runs/research-recording.json"
    if not manifest.exists():
        return {"state": "awaiting", "message": "Full-brain GPU recording is not available yet."}
    return json.loads(manifest.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _verify(path: str, size: int, modified: int, expected: str) -> None:
    if file_sha256(Path(path)) != expected:
        raise ValueError("research replay changed after its integrity check")


def frames(root: Path, cursor: int, limit: int, seek_s: float | None = None) -> dict:
    info = status(root)
    if info.get("state") != "ready":
        raise ValueError("the full-brain recording is not ready")
    path = (root / info["replay_relative_path"]).resolve()
    if not path.is_relative_to((root / "runs").resolve()):
        raise ValueError("research replay must remain inside the local run folder")
    stat = path.stat()
    _verify(str(path), stat.st_size, stat.st_mtime_ns, info["replay_sha256"])
    page = dict(read_replay_page(path, cursor=cursor, limit=min(limit,20), seek_s=seek_s))
    output_ids = set(map(str, info.get("output_ids", ())))
    for frame in page["frames"]:
        brain = frame["brain"]
        spikes = brain.get("spikes", [])
        brain["recorded_spike_count"] = len(spikes)
        # Only the browser preview is sampled. The verified Parquet retains
        # every spike and every body pose, and remains the scientific artifact.
        stride = max(1, (len(spikes)+999)//1000)
        brain["spikes"] = spikes[::stride]
        brain["preview_sampled"] = stride > 1
        brain["rates_hz"] = {k:v for k,v in brain.get("rates_hz", {}).items() if k in output_ids}
    page["validation_scope"] = "research_integrity"
    return page
