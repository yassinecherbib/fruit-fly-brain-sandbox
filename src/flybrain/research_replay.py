"""Read-only preview of a verified research recording, separate from qualification."""
from pathlib import Path
import json
from functools import lru_cache

from .recording import file_sha256
from .replay import read_replay_page

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .circuit import CompactRegionWeights


def build_preview(source: Path, destination: Path, *, output_ids: list[str],
                  region_weights: CompactRegionWeights | None = None) -> dict:
    """Derive bounded browser rows without altering the lossless recording."""
    if source.resolve() == destination.resolve():
        raise ValueError("preview must be separate from the scientific recording")
    frame_count = 0
    writer = None
    cumulative = 0
    entry_rows = None
    if region_weights is not None:
        entry_rows = np.repeat(np.arange(len(region_weights.neuron_ids)), np.diff(region_weights.offsets))
    try:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=20):
            rows = []
            for row in batch.to_pylist():
                brain = json.loads(row["brain_json"])
                spikes = brain.get("spikes", [])
                count = len(spikes)
                cumulative += count
                brain["recorded_spike_count"] = count
                brain["cumulative_spike_count"] = cumulative
                stride = max(1, (count + 999) // 1000)
                brain["spikes"] = spikes[::stride]
                brain["preview_sampled"] = stride > 1
                rates = brain.get("rates_hz", {})
                if region_weights is not None and rates:
                    values = np.zeros(len(region_weights.neuron_ids))
                    present = np.zeros(len(values), dtype=bool)
                    ids = np.asarray([int(key) for key in rates], dtype=np.int64)
                    positions = np.searchsorted(region_weights.neuron_ids, ids)
                    valid = positions < len(values)
                    valid[valid] &= region_weights.neuron_ids[positions[valid]] == ids[valid]
                    values[positions[valid]] = np.asarray(list(rates.values()), dtype=float)[valid]
                    present[positions[valid]] = True
                    weights = region_weights.weights * present[entry_rows]
                    denominator = np.bincount(region_weights.region_codes, weights=weights,
                                              minlength=len(region_weights.region_names))
                    numerator = np.bincount(region_weights.region_codes, weights=weights * values[entry_rows],
                                            minlength=len(region_weights.region_names))
                    brain["region_activity"] = {region_weights.region_names[i]: float(numerator[i] / denominator[i])
                                                for i in np.flatnonzero(denominator > 0)}
                brain["rates_hz"] = {key: value for key, value in rates.items() if key in output_ids}
                row["brain_json"] = json.dumps(brain, separators=(",", ":"))
                rows.append(row)
            table = pa.Table.from_pylist(rows)
            if writer is None:
                writer = pq.ParquetWriter(destination, table.schema, compression="zstd")
            writer.write_table(table, row_group_size=20)
            frame_count += len(rows)
    finally:
        if writer is not None:
            writer.close()
    return {"source_sha256": file_sha256(source), "preview_sha256": file_sha256(destination),
            "frames_recorded": frame_count, "spikes_recorded": cumulative,
            "region_measure": "synapse-weighted activity proxy from recorded rates"}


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
    if info.get("preview_relative_path"):
        path = (root / info["preview_relative_path"]).resolve()
        if not path.is_relative_to((root / "runs").resolve()):
            raise ValueError("research preview must remain inside the local run folder")
        stat = path.stat()
        _verify(str(path), stat.st_size, stat.st_mtime_ns, info["preview_sha256"])
    page = dict(read_replay_page(path, cursor=cursor, limit=min(limit,20), seek_s=seek_s))
    output_ids = set(map(str, info.get("output_ids", ())))
    for frame in page["frames"]:
        brain = frame["brain"]
        spikes = brain.get("spikes", [])
        brain.setdefault("recorded_spike_count", len(spikes))
        # Only the browser preview is sampled. The verified Parquet retains
        # every spike and every body pose, and remains the scientific artifact.
        stride = max(1, (len(spikes)+999)//1000)
        brain["spikes"] = spikes[::stride]
        brain["preview_sampled"] = brain.get("preview_sampled", False) or stride > 1
        brain["rates_hz"] = {k:v for k,v in brain.get("rates_hz", {}).items() if k in output_ids}
    page["validation_scope"] = "research_integrity"
    return page
