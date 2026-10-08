from __future__ import annotations

import csv
import hashlib
import json
import queue
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import RunManifest, TelemetryFrame, jsonable


class RecordingError(RuntimeError):
    pass


class RunRecorder:
    """Lossless bounded-chunk writer for one reduced-circuit run."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        run_id: str,
        config: Mapping[str, Any],
        hashes: Mapping[str, str],
        source_commits: Mapping[str, str],
        registry_version: str,
        citations: tuple[str, ...],
        calibration: Mapping[str, Any],
        seed: int,
        enabled: bool = True,
        capabilities: Mapping[str, Any] | None = None,
        flush_interval_s: float = 5.0,
        batch_row_limit: int = 50_000,
        max_queued_batches: int = 1,
        snapshot: str = "783",
        neuron_id_column: str = "flywire_id",
    ) -> None:
        self.run_dir = Path(run_dir)
        if (snapshot, neuron_id_column) not in {("783", "flywire_id"), ("MaleCNS-v1.0", "body_id")}:
            raise ValueError("recording snapshot and neuron ID namespace must agree")
        self.snapshot = snapshot
        self.neuron_id_column = neuron_id_column
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.run_id = run_id
        self.config = jsonable(config)
        self.hashes = dict(hashes)
        self.source_commits = dict(source_commits)
        self.registry_version = registry_version
        self.citations = citations
        self.calibration = dict(calibration)
        self.seed = int(seed)
        self.enabled = bool(enabled)
        self.flush_interval_s = float(flush_interval_s)
        self.batch_row_limit = int(batch_row_limit)
        self.max_queued_batches = int(max_queued_batches)
        if self.flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be positive")
        if self.batch_row_limit <= 0:
            raise ValueError("batch_row_limit must be positive")
        if self.max_queued_batches != 1:
            raise ValueError("the lossless recorder policy requires one waiting batch")
        self.capabilities = jsonable(dict(capabilities or {}))
        self.created_utc = datetime.now(timezone.utc).isoformat()
        self.buffers: dict[str, list[dict[str, Any]]] = {
            "spikes": [],
            "telemetry": [],
            "regions": [],
            "events": [],
        }
        self.parts = {key: 0 for key in self.buffers}
        self.produced_files: list[str] = []
        self.last_flush_time_s = 0.0
        self.frames_written = 0
        self.spikes_written = 0
        self.performance: dict[str, Any] = {}
        self.warnings: list[str] = []
        self._writer_error: RecordingError | None = None
        self._state_lock = threading.Lock()
        self._pending_rows = 0
        self._closed = False
        self._write_queue: queue.Queue[
            tuple[float, dict[str, list[dict[str, Any]]], int] | None
        ] | None = None
        self._writer: threading.Thread | None = None
        self._write_manifest("initializing")
        if self.enabled:
            self._write_queue = queue.Queue(maxsize=self.max_queued_batches)
            self._writer = threading.Thread(
                target=self._writer_loop,
                name=f"parquet-writer-{self.run_id}",
                daemon=False,
            )
            self._writer.start()

    def _active_rows(self) -> int:
        return sum(len(rows) for rows in self.buffers.values())

    @property
    def backlog(self) -> int:
        with self._state_lock:
            pending = self._pending_rows
        return self._active_rows() + pending

    def _raise_writer_error(self) -> None:
        with self._state_lock:
            error = self._writer_error
        if error is not None:
            raise RecordingError(str(error))

    def record_event(self, event: Mapping[str, Any]) -> None:
        if self.enabled:
            if self._closed:
                raise RecordingError("recorder is already closed")
            self._raise_writer_error()
            self.buffers["events"].append(jsonable(dict(event)))

    def record(self, frame: TelemetryFrame) -> None:
        if not self.enabled:
            return
        if self._closed:
            raise RecordingError("recorder is already closed")
        self._raise_writer_error()
        sensory = frame.sensory
        motor = frame.motor
        body = frame.body
        self.buffers["telemetry"].append(
            {
                "run_id": frame.run_id,
                "time_s": frame.time_s,
                "state": frame.state,
                "visual_luminance": sensory.visual_luminance,
                "visual_change": sensory.threat_luminance,
                "visual_motion": sensory.visual_motion,
                "looming_expansion": sensory.looming_expansion,
                "visual_fields_json": json.dumps(jsonable(sensory.visual_fields), separators=(",", ":")),
                "visual_blank": sensory.visual_blank,
                "odor_left": sensory.odor_left,
                "odor_right": sensory.odor_right,
                "temperature_c": sensory.temperature_c,
                "forward": motor.forward,
                "turn": motor.turn,
                "gait": motor.gait,
                "flight_power": motor.flight_power,
                "flight_asymmetry": motor.flight_asymmetry,
                "brain_connected": motor.brain_connected,
                "x_mm": body.x_mm,
                "y_mm": body.y_mm,
                "z_mm": body.z_mm,
                "heading_rad": body.heading_rad,
                "speed_mm_s": body.speed_mm_s,
                "geometry_poses_json": json.dumps(jsonable(body.geometry_poses), separators=(",", ":")),
                "geometry_model": body.geometry_model,
                "simulation_speed": frame.simulation_speed,
                "render_fps": frame.render_fps,
                "memory_mb": frame.memory_mb,
                "writer_backlog": frame.writer_backlog,
            }
        )
        for spike in frame.brain.spikes:
            self.buffers["spikes"].append(
                {
                    "run_id": frame.run_id,
                    "time_s": spike.time_s,
                    self.neuron_id_column: spike.neuron_id,
                    "backend": frame.brain.backend,
                }
            )
        for region, activity in frame.brain.region_proxy_activity.items():
            self.buffers["regions"].append(
                {
                    "run_id": frame.run_id,
                    "time_s": frame.time_s,
                    "neuropil": region,
                    "activity_hz": activity,
                    "measure": "synapse-weighted activity proxy",
                }
            )
        for event in frame.events:
            self.record_event(event)
        self.frames_written += 1
        self.spikes_written += len(frame.brain.spikes)
        if (
            frame.time_s - self.last_flush_time_s >= self.flush_interval_s
            or self._active_rows() >= self.batch_row_limit
        ):
            self.flush(frame.time_s)

    def flush(self, time_s: float) -> None:
        if not self.enabled:
            return
        if self._closed:
            raise RecordingError("recorder is already closed")
        self._raise_writer_error()
        row_count = self._active_rows()
        if row_count == 0:
            self.last_flush_time_s = float(time_s)
            return
        batch = self.buffers
        self.buffers = {name: [] for name in batch}
        assert self._write_queue is not None
        with self._state_lock:
            self._pending_rows += row_count
        item = (float(time_s), batch, row_count)
        while True:
            try:
                self._write_queue.put(item, timeout=0.05)
                self.last_flush_time_s = float(time_s)
                break
            except queue.Full:
                try:
                    self._raise_writer_error()
                except RecordingError:
                    self.buffers = batch
                    with self._state_lock:
                        self._pending_rows -= row_count
                    raise
        self._raise_writer_error()

    def _writer_loop(self) -> None:
        assert self._write_queue is not None
        while True:
            item = self._write_queue.get()
            try:
                if item is None:
                    return
                _, batch, _ = item
                with self._state_lock:
                    failed = self._writer_error is not None
                if failed:
                    continue
                try:
                    self._write_batch(batch)
                except Exception as exc:
                    error = RecordingError(f"recording could not keep up: {exc}")
                    with self._state_lock:
                        if self._writer_error is None:
                            self._writer_error = error
            finally:
                if item is not None:
                    with self._state_lock:
                        self._pending_rows -= item[2]
                self._write_queue.task_done()

    def _write_batch(self, batch: Mapping[str, list[dict[str, Any]]]) -> None:
        for name, rows in batch.items():
            if not rows:
                continue
            part = self.parts[name]
            path = self.run_dir / f"{name}-{part:05d}.parquet"
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, path, compression="zstd")
            if len(pq.read_metadata(path).schema.names) == 0:
                raise RecordingError(f"empty Parquet schema written to {path}")
            self.produced_files.append(path.name)
            self.parts[name] += 1

    def _stop_writer(self) -> None:
        if self._writer is None or self._write_queue is None:
            return
        while self._writer.is_alive():
            try:
                self._write_queue.put(None, timeout=0.05)
                break
            except queue.Full:
                continue
        self._write_queue.join()
        self._writer.join(timeout=5.0)
        if self._writer.is_alive():
            raise RecordingError("Parquet writer did not stop cleanly")
        self._writer = None

    def finish(
        self,
        status: str,
        *,
        performance: Mapping[str, Any],
        warnings: tuple[str, ...] = (),
    ) -> None:
        if self._closed:
            self._raise_writer_error()
            return
        finish_error: RecordingError | None = None
        try:
            self.flush(float(performance.get("simulated_seconds", self.last_flush_time_s)))
        except RecordingError as exc:
            finish_error = exc
        try:
            self._stop_writer()
            self._raise_writer_error()
        except RecordingError as exc:
            finish_error = finish_error or exc
        self._closed = True
        self.performance = jsonable(dict(performance))
        self.warnings.extend(warnings)
        self._write_summary_csv()
        if finish_error is not None:
            self.warnings.append(str(finish_error))
            self._write_manifest("error")
            raise finish_error
        self._write_manifest(status)

    def _write_summary_csv(self) -> None:
        files = sorted(self.run_dir.glob("telemetry-*.parquet"))
        if not files:
            return
        output = self.run_dir / "summary.csv"
        header_written = False
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = None
            for path in files:
                rows = pq.read_table(path).to_pylist()
                if rows and writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    header_written = True
                if writer:
                    writer.writerows(rows)
        if header_written and output.name not in self.produced_files:
            self.produced_files.append(output.name)

    def _write_manifest(self, status: str) -> None:
        path = self.run_dir / "run-manifest.json"
        if path.name not in self.produced_files:
            self.produced_files.append(path.name)
        manifest = RunManifest(
            run_id=self.run_id,
            snapshot=self.snapshot,
            status=status,
            created_utc=self.created_utc,
            config=self.config,
            hashes=self.hashes,
            source_commits=self.source_commits,
            neuron_registry_version=self.registry_version,
            evidence_citations=self.citations,
            calibration=self.calibration,
            seed=self.seed,
            performance=self.performance,
            warnings=tuple(self.warnings),
            produced_files=tuple(self.produced_files),
            capabilities=self.capabilities,
        )
        path.write_text(json.dumps(jsonable(manifest), indent=2) + "\n", encoding="utf-8")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
