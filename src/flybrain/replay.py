from __future__ import annotations

import json
from math import ceil, floor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .exact_recurrence import CONTROL_WINDOW_MS, DT_MS
from .contracts import TelemetryFrame, jsonable


REPLAY_SCHEMA_VERSION = "1.0"
CONTROL_WINDOW_S = CONTROL_WINDOW_MS / 1000.0
JSON_COLUMNS = (
    "environment_json",
    "sensory_json",
    "brain_json",
    "motor_json",
    "body_json",
)
REPLAY_COLUMNS = (
    "schema_version",
    "frame_index",
    "time_s",
    "manifest_id",
    "mode",
    "stage",
    "seed",
    *JSON_COLUMNS,
    "camera_ref",
)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def build_neural_replay(
    spikes: pa.Table,
    *,
    duration_s: float,
    manifest_id: str,
    seed: int,
    stage: str = "complete-neural",
) -> pa.Table:
    required = {"time_s", "flywire_id"}
    if not required.issubset(spikes.column_names):
        raise ValueError("spikes must contain time_s and flywire_id")
    times = np.asarray(spikes.column("time_s").to_numpy(zero_copy_only=False), dtype=np.float64)
    ids = [str(value) for value in spikes.column("flywire_id").to_pylist()]
    if len(times) and (not np.isfinite(times).all() or np.any(times < 0) or np.any(times >= duration_s)):
        raise ValueError("spike timestamps are outside the requested experiment")
    steps = np.rint(times / (DT_MS / 1000.0)).astype(np.int64)
    if len(times) and np.max(np.abs(times - steps * DT_MS / 1000.0)) > 1e-9:
        raise ValueError("spike timestamps are not aligned to the 0.1 ms timestep")
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for step, neuron_id in zip(steps, ids):
        frame = int(step // int(round(CONTROL_WINDOW_MS / DT_MS)))
        by_frame.setdefault(frame, []).append({"timestep": int(step), "flywire_id": neuron_id})
    frame_count = int(ceil(float(duration_s) / CONTROL_WINDOW_S))
    rows: dict[str, list[Any]] = {name: [] for name in REPLAY_COLUMNS}
    for frame_index in range(frame_count):
        frame_spikes = by_frame.get(frame_index, [])
        rows["schema_version"].append(REPLAY_SCHEMA_VERSION)
        rows["frame_index"].append(frame_index)
        rows["time_s"].append(min((frame_index + 1) * CONTROL_WINDOW_S, float(duration_s)))
        rows["manifest_id"].append(str(manifest_id))
        rows["mode"].append("neural")
        rows["stage"].append(stage)
        rows["seed"].append(int(seed))
        rows["environment_json"].append(_json(None))
        rows["sensory_json"].append(_json(None))
        rows["brain_json"].append(_json({"spikes": frame_spikes, "rates_hz": {}, "region_activity": {}}))
        rows["motor_json"].append(_json(None))
        rows["body_json"].append(_json(None))
        rows["camera_ref"].append(None)
    return pa.table(rows)


def build_embodied_replay(
    frames: Sequence[TelemetryFrame],
    *,
    manifest_id: str,
    seed: int,
    camera_refs: Sequence[str | None] | None = None,
    stage: str = "complete-embodied",
) -> pa.Table:
    """Build one lossless replay row per 50 ms embodied control window."""

    if camera_refs is None:
        camera_refs = [None] * len(frames)
    if len(camera_refs) != len(frames):
        raise ValueError("camera_refs must contain one value per control window")
    rows: dict[str, list[Any]] = {name: [] for name in REPLAY_COLUMNS}
    previous_time = 0.0
    for frame_index, (frame, camera_ref) in enumerate(zip(frames, camera_refs)):
        expected_time = (frame_index + 1) * CONTROL_WINDOW_S
        if abs(float(frame.time_s) - expected_time) > 1e-9:
            raise ValueError("embodied frames must be contiguous 50 ms windows")
        spikes = []
        for spike in frame.brain.spikes:
            step = int(round(float(spike.time_s) / (DT_MS / 1000.0)))
            if not previous_time - 1e-12 <= spike.time_s <= frame.time_s + 1e-12:
                raise ValueError("spike is outside its embodied control window")
            spikes.append({"timestep": step, "flywire_id": str(int(spike.neuron_id))})
        rows["schema_version"].append(REPLAY_SCHEMA_VERSION)
        rows["frame_index"].append(frame_index)
        rows["time_s"].append(float(frame.time_s))
        rows["manifest_id"].append(str(manifest_id))
        rows["mode"].append("embodied")
        rows["stage"].append(stage)
        rows["seed"].append(int(seed))
        rows["environment_json"].append(_json(jsonable(frame.environment)))
        rows["sensory_json"].append(_json(jsonable(frame.sensory)))
        rows["brain_json"].append(
            _json(
                {
                    "backend": frame.brain.backend,
                    "spikes": spikes,
                    "rates_hz": {str(key): value for key, value in frame.brain.rates_hz.items()},
                    "region_activity": frame.brain.region_proxy_activity,
                    "simulated_window_s": frame.brain.simulated_window_s,
                    "wall_time_s": frame.brain.wall_time_s,
                }
            )
        )
        rows["motor_json"].append(_json(jsonable(frame.motor)))
        rows["body_json"].append(_json(jsonable(frame.body)))
        rows["camera_ref"].append(camera_ref)
        previous_time = float(frame.time_s)
    return pa.table(rows)


def write_replay(table: pa.Table, path: str | Path) -> Path:
    validate_replay_table(table)
    path = Path(path)
    pq.write_table(table, path, compression="zstd", row_group_size=100)
    return path


def validate_replay_table(table: pa.Table) -> None:
    missing = set(REPLAY_COLUMNS) - set(table.column_names)
    if missing:
        raise ValueError(f"replay table is missing columns: {sorted(missing)}")
    indices = table.column("frame_index").to_pylist()
    if indices != list(range(len(indices))):
        raise ValueError("replay frame indexes must be contiguous from zero")
    if any(value != REPLAY_SCHEMA_VERSION for value in table.column("schema_version").to_pylist()):
        raise ValueError("replay schema version is invalid")
    for column in JSON_COLUMNS:
        for value in table.column(column).to_pylist():
            json.loads(value)


def _read_row_range(file: pq.ParquetFile, start: int, stop: int) -> pa.Table:
    selected: list[int] = []
    offset = 0
    first_offset = 0
    for index in range(file.num_row_groups):
        rows = file.metadata.row_group(index).num_rows
        if offset + rows > start and offset < stop:
            if not selected:
                first_offset = offset
            selected.append(index)
        offset += rows
    if not selected:
        return pa.table({name: [] for name in REPLAY_COLUMNS})
    return file.read_row_groups(selected).slice(start - first_offset, stop - start)


def read_replay_page(
    path: str | Path,
    *,
    cursor: int,
    limit: int,
    seek_s: float | None = None,
) -> Mapping[str, Any]:
    if cursor < 0 or not 1 <= limit <= 500:
        raise ValueError("cursor must be non-negative and limit must be 1 through 500")
    file = pq.ParquetFile(str(path))
    total = int(file.metadata.num_rows)
    if seek_s is not None:
        if not np.isfinite(seek_s) or seek_s < 0:
            raise ValueError("seek_s must be a non-negative finite value")
        cursor = min(total, max(0, int(floor(seek_s / CONTROL_WINDOW_S))))
    stop = min(total, cursor + limit)
    table = _read_row_range(file, cursor, stop)
    frames: list[dict[str, Any]] = []
    for row in table.to_pylist():
        frame = {key: row[key] for key in row if key not in JSON_COLUMNS}
        for column in JSON_COLUMNS:
            frame[column.removesuffix("_json")] = json.loads(row[column])
        frames.append(frame)
    next_cursor = cursor + len(frames)
    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "cursor": cursor,
        "next_cursor": next_cursor,
        "total_frames": total,
        "complete": next_cursor >= total,
        "frames": frames,
    }
