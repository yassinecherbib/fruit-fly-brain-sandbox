from __future__ import annotations

import csv
import hashlib
import json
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
    ) -> None:
        self.run_dir = Path(run_dir)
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
        self._write_manifest("initializing")

    @property
    def backlog(self) -> int:
        return sum(len(rows) for rows in self.buffers.values())

    def record_event(self, event: Mapping[str, Any]) -> None:
        if self.enabled:
            self.buffers["events"].append(jsonable(dict(event)))

    def record(self, frame: TelemetryFrame) -> None:
        if not self.enabled:
            return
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
                "odor_left": sensory.odor_left,
                "odor_right": sensory.odor_right,
                "temperature_c": sensory.temperature_c,
                "forward": motor.forward,
                "turn": motor.turn,
                "gait": motor.gait,
                "brain_connected": motor.brain_connected,
                "x_mm": body.x_mm,
                "y_mm": body.y_mm,
                "z_mm": body.z_mm,
                "heading_rad": body.heading_rad,
                "speed_mm_s": body.speed_mm_s,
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
                    "flywire_id": spike.neuron_id,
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
        if frame.time_s - self.last_flush_time_s >= 5.0 or self.backlog >= 50_000:
            self.flush(frame.time_s)

    def flush(self, time_s: float) -> None:
        if not self.enabled:
            return
        try:
            for name, rows in self.buffers.items():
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
                rows.clear()
            self.last_flush_time_s = float(time_s)
        except Exception as exc:
            raise RecordingError(f"recording could not keep up: {exc}") from exc

    def finish(
        self,
        status: str,
        *,
        performance: Mapping[str, Any],
        warnings: tuple[str, ...] = (),
    ) -> None:
        self.flush(float(performance.get("simulated_seconds", self.last_flush_time_s)))
        self.performance = jsonable(dict(performance))
        self.warnings.extend(warnings)
        self._write_summary_csv()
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
            snapshot="783",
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
