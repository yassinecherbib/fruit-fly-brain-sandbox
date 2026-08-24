from __future__ import annotations

import json
import multiprocessing as mp
import queue
import sys
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import psutil

from .adapters import DescendingDecoder, SensoryEncoder
from .activity import RegionActivityAggregator
from .body import FlyGymVNCProxy
from .brain import PersistentBrian2Brain
from .capabilities import (
    HARD_MEMORY_GB,
    SOFT_MEMORY_GB,
    build_capability_report,
    qualified_circuit,
)
from .circuit import CircuitDefinition, circuit_path
from .contracts import (
    BodyTelemetry,
    BrainStep,
    ExperimentConfig,
    StimulusSettings,
    TelemetryFrame,
    jsonable,
)
from .evidence import EvidenceRegistry
from .recording import RunRecorder, file_sha256
from .sensors import CompoundEyeSensor, EnvironmentState


def experiment_from_dict(data: Mapping[str, Any]) -> ExperimentConfig:
    values = dict(data)
    stimulus = values.get("stimulus", {})
    if not isinstance(stimulus, StimulusSettings):
        values["stimulus"] = StimulusSettings(**stimulus)
    if "lesions" in values:
        values["lesions"] = tuple(int(value) for value in values["lesions"])
    return ExperimentConfig(**values)


def _put_latest(output: mp.Queue, message: Mapping[str, Any]) -> None:
    try:
        output.put_nowait(dict(message))
    except queue.Full:
        try:
            output.get_nowait()
        except queue.Empty:
            pass
        output.put_nowait(dict(message))


def _combined_memory_gb() -> float:
    process = psutil.Process()
    rss = process.memory_info().rss
    try:
        parent = process.parent()
        if parent:
            rss += parent.memory_info().rss
    except psutil.Error:
        pass
    return rss / 1024**3


def _source_commits(dataset: Mapping[str, Any]) -> dict[str, str]:
    root = Path(dataset["data_root"]) / Path(dataset["paths"]["manifests"])
    path = root / "source_versions.json"
    if not path.exists():
        return {
            key: str(value.get("commit", "unknown"))
            for key, value in dataset.get("sources", {}).items()
            if isinstance(value, Mapping)
        }
    return json.loads(path.read_text(encoding="utf-8-sig"))


def simulation_worker(
    root_value: str,
    run_id: str,
    config_data: Mapping[str, Any],
    output: mp.Queue,
    commands: mp.Queue,
) -> None:
    root = Path(root_value)
    state = "initializing"
    recorder: RunRecorder | None = None
    simulated_s = 0.0
    wall_started = time.perf_counter()
    peak_memory_gb = 0.0
    events: list[dict[str, Any]] = []
    try:
        config = experiment_from_dict(config_data)
        dataset = json.loads((root / "config" / "dataset_manifest.json").read_text())
        registry = EvidenceRegistry.load(root / "config" / "populations.json")
        path = circuit_path(root, config.circuit_version)
        circuit = CircuitDefinition.load(path)
        if set(registry.all_ids) - set(circuit.neuron_ids):
            raise RuntimeError("selected circuit does not retain every evidence seed")
        encoder = SensoryEncoder(registry.population_ids, registry.sides)
        output_ids = (
            *registry.ids("descending_forward"),
            *registry.ids("descending_steering"),
        )
        decoder = DescendingDecoder(registry.population_ids, registry.sides)
        brain = PersistentBrian2Brain(
            circuit,
            seed=config.seed,
            backend=config.backend,
            background_rate_hz=config.background_rate_hz,
            selected_rate_ids=output_ids,
            lesions=config.lesions,
        )
        body = FlyGymVNCProxy(seed=config.seed)
        body_state = body.telemetry()
        environment = EnvironmentState(config.stimulus)
        eye = CompoundEyeSensor()
        data_root = Path(dataset["data_root"])
        run_dir = data_root / dataset["paths"]["runs"] / run_id
        hashes = {
            item["id"]: str(item["sha256"])
            for item in dataset["artifacts"]
        }
        hashes["circuit"] = file_sha256(path)
        recorder = RunRecorder(
            run_dir,
            run_id=run_id,
            config=asdict(config),
            hashes=hashes,
            source_commits=_source_commits(dataset),
            registry_version=registry.version,
            citations=registry.citations,
            calibration={
                "decoder_version": decoder.version,
                "control_window_ms": config.control_window_ms,
                "controller": body.label,
                "measured_controller_settling_interval_s": 0.15,
                "region_measure": "synapse-weighted activity proxy",
                "brain_initial_state": brain.initial_state,
            },
            seed=config.seed,
            enabled=config.recording_policy != "off",
            capabilities=jsonable(build_capability_report(root)),
        )
        state = "running"
        _put_latest(
            output,
            {
                "type": "status",
                "run_id": run_id,
                "state": state,
                "run_dir": str(run_dir),
            },
        )
        window_s = config.control_window_ms / 1000.0
        last_display_wall = 0.0
        display_count = 0
        stop_requested = False
        while simulated_s < config.duration_s and not stop_requested:
            while True:
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    break
                kind = command.get("type")
                if kind == "pause":
                    state = "paused"
                elif kind == "resume":
                    state = "running"
                elif kind == "stop":
                    stop_requested = True
                    state = "stopping"
                elif kind == "environment":
                    event = environment.patch(command.get("values", {}))
                    recorder.record_event(event)
                    events.append(event)
            if stop_requested:
                break
            if state == "paused":
                time.sleep(0.05)
                continue

            loop_started = time.perf_counter()
            threat_x, threat_y = environment.threat_position(body_state)
            camera_pixels = body.capture_compound_eye(
                threat_x, threat_y, environment.settings.threat_size_deg
            )
            sensory = eye.observe_camera(environment, body_state, camera_pixels)
            drives = encoder.encode(sensory)
            brain_step = brain.step(simulated_s, drives, window_s=window_s)
            motor = decoder.decode(
                brain_step,
                connected=config.brain_output_connected,
                silenced_ids=config.lesions,
            )
            body_state = body.step(motor, window_s)
            environment.advance(window_s)
            simulated_s = environment.elapsed_s
            memory_gb = _combined_memory_gb()
            peak_memory_gb = max(peak_memory_gb, memory_gb)
            if memory_gb >= HARD_MEMORY_GB:
                raise MemoryError(
                    f"hard memory stop reached ({memory_gb:.2f} GB >= {HARD_MEMORY_GB} GB)"
                )
            if memory_gb >= SOFT_MEMORY_GB:
                raise MemoryError(
                    f"soft memory limit reached ({memory_gb:.2f} GB >= {SOFT_MEMORY_GB} GB); run paused and terminated without data loss"
                )
            loop_wall = time.perf_counter() - loop_started
            simulation_speed = window_s / max(loop_wall, 1e-9)
            target_display = 5.0 if loop_wall > 1.0 / config.display_fps else config.display_fps
            now = time.perf_counter()
            should_display = now - last_display_wall >= 1.0 / target_display
            if should_display:
                display_count += 1
                last_display_wall = now
            frame = TelemetryFrame(
                run_id=run_id,
                state=state,
                time_s=simulated_s,
                sensory=sensory,
                brain=brain_step,
                motor=motor,
                body=body_state,
                environment=environment.as_dict(body_state),
                simulation_speed=simulation_speed,
                render_fps=target_display,
                memory_mb=memory_gb * 1024,
                writer_backlog=recorder.backlog,
                events=tuple(events[-4:]),
            )
            recorder.record(frame)
            if should_display:
                _put_latest(
                    output,
                    {"type": "telemetry", "data": jsonable(frame)},
                )
            remaining = window_s - (time.perf_counter() - loop_started)
            if remaining > 0:
                time.sleep(remaining)

        final_state = "stopped" if stop_requested else "completed"
        wall = time.perf_counter() - wall_started
        performance = {
            "simulated_seconds": simulated_s,
            "wall_seconds": wall,
            "realtime_ratio": simulated_s / max(wall, 1e-9),
            "peak_memory_gb": peak_memory_gb,
            "frames_recorded": recorder.frames_written,
            "spikes_recorded": recorder.spikes_written,
            "lost_records": 0,
            "display_frames": display_count,
        }
        recorder.finish(final_state, performance=performance)
        _put_latest(
            output,
            {
                "type": "final",
                "run_id": run_id,
                "state": final_state,
                "performance": performance,
                "run_dir": str(recorder.run_dir),
            },
        )
    except Exception as exc:
        if recorder is not None:
            try:
                recorder.record_event(
                    {"type": "error", "time_s": simulated_s, "message": str(exc)}
                )
                recorder.finish(
                    "error",
                    performance={
                        "simulated_seconds": simulated_s,
                        "wall_seconds": time.perf_counter() - wall_started,
                        "peak_memory_gb": peak_memory_gb,
                        "lost_records": 0,
                    },
                    warnings=(str(exc),),
                )
            except Exception:
                pass
        _put_latest(
            output,
            {
                "type": "error",
                "run_id": run_id,
                "state": "error",
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        )


@dataclass
class RunHandle:
    run_id: str
    process: mp.Process
    output: mp.Queue
    commands: mp.Queue
    state: str = "initializing"
    latest: Mapping[str, Any] | None = None
    final: Mapping[str, Any] | None = None


class RunManager:
    """Own exactly one brain-loading subprocess at a time."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.context = mp.get_context("spawn")
        self.runs: dict[str, RunHandle] = {}
        self.external_busy: Callable[[], bool] | None = None

    def _active(self) -> RunHandle | None:
        for handle in self.runs.values():
            self.poll(handle.run_id)
            if handle.state in {"initializing", "running", "paused", "stopping"}:
                return handle
        return None

    def create(self, config_data: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._active() is not None or (
            self.external_busy is not None and self.external_busy()
        ):
            raise RuntimeError("another brain worker is already active")
        config = experiment_from_dict(config_data)
        selected = qualified_circuit(self.root)
        if selected is None:
            raise RuntimeError(
                "live mode unavailable: no circuit passed the five-minute full-loop benchmark"
            )
        if config.circuit_version != selected:
            raise ValueError(f"the benchmark-selected circuit is {selected}")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        output = self.context.Queue(maxsize=4)
        commands = self.context.Queue(maxsize=32)
        process = self.context.Process(
            target=simulation_worker,
            args=(str(self.root), run_id, asdict(config), output, commands),
            name=f"flybrain-live-{run_id}",
        )
        handle = RunHandle(run_id, process, output, commands)
        self.runs[run_id] = handle
        process.start()
        return {"run_id": run_id, "state": handle.state}

    def send(self, run_id: str, command: Mapping[str, Any]) -> Mapping[str, Any]:
        handle = self.runs[run_id]
        handle.commands.put_nowait(dict(command))
        return {"run_id": run_id, "state": handle.state, "accepted": command["type"]}

    def poll(self, run_id: str) -> Mapping[str, Any]:
        handle = self.runs[run_id]
        while True:
            try:
                message = handle.output.get_nowait()
            except queue.Empty:
                break
            kind = message.get("type")
            if kind == "telemetry":
                handle.latest = message["data"]
                handle.state = str(message["data"].get("state", handle.state))
            elif kind in {"status", "final", "error"}:
                handle.state = str(message.get("state", handle.state))
                if kind in {"final", "error"}:
                    handle.final = message
        if not handle.process.is_alive() and handle.state in {
            "initializing",
            "running",
            "paused",
            "stopping",
        }:
            handle.state = "error"
            handle.final = {
                "state": "error",
                "message": f"simulation worker exited with code {handle.process.exitcode}",
            }
        return {
            "run_id": run_id,
            "state": handle.state,
            "latest": handle.latest,
            "final": handle.final,
        }

    def has_active_worker(self) -> bool:
        return self._active() is not None


def offline_worker(
    root_value: str,
    job_id: str,
    duration_ms: int,
    seed: int,
    output: mp.Queue,
) -> None:
    root = Path(root_value)
    try:
        import pandas as pd
        from brian2 import Hz, ms, prefs, seed as brian_seed

        dataset = json.loads((root / "config" / "dataset_manifest.json").read_text())
        data_root = Path(dataset["data_root"])
        model_root = root / "vendor" / "Drosophila_brain_model"
        sys.path.insert(0, str(model_root))
        from model import default_params, run_exp

        completeness = data_root / dataset["paths"]["model_ready"] / "Completeness_783.csv"
        connectivity = data_root / dataset["paths"]["model_ready"] / "Connectivity_783.parquet"
        result_dir = data_root / dataset["paths"]["runs"] / job_id
        result_dir.mkdir(parents=True, exist_ok=False)
        neuron_id = int(pd.read_csv(completeness, index_col=0).index[0])
        prefs.codegen.target = "numpy"
        brian_seed(int(seed))
        params = dict(default_params)
        params.update({"t_run": duration_ms * ms, "n_run": 1, "r_poi": 50 * Hz})
        output.put({"state": "running", "progress": 0.05})
        started = time.perf_counter()
        run_exp(
            exp_name=f"full_brain_{duration_ms}ms",
            neu_exc=[neuron_id],
            path_res=result_dir,
            path_comp=completeness,
            path_con=connectivity,
            params=params,
            n_proc=1,
            force_overwrite=True,
        )
        registry = EvidenceRegistry.load(root / "config" / "populations.json")
        selected_ids = set(registry.all_ids)
        upstream_path = result_dir / f"full_brain_{duration_ms}ms.parquet"
        raw_spikes = pd.read_parquet(upstream_path)
        selected_spikes = raw_spikes[
            raw_spikes["flywire_id"].astype("int64").isin(selected_ids)
        ].copy()
        selected_path = result_dir / "selected-neuron-spikes.parquet"
        selected_spikes.to_parquet(selected_path, index=False, compression="zstd")

        circuit = CircuitDefinition.load(circuit_path(root, "fafb-v783-500"))
        duration_s = duration_ms / 1000.0
        spike_counts = selected_spikes["flywire_id"].value_counts()
        rates = {
            int(neuron_id): float(count) / duration_s
            for neuron_id, count in spike_counts.items()
        }
        aggregator = RegionActivityAggregator(
            neuron_region_weights={
                neuron_id: circuit.region_weights.get(neuron_id, {})
                for neuron_id in selected_ids
            }
        )
        region_values = aggregator.rates_by_region(
            BrainStep(
                time_s=duration_s,
                backend="Brian2 NumPy — complete v783 offline",
                neuron_ids=tuple(sorted(selected_ids)),
                rates_hz=rates,
                simulated_window_s=duration_s,
                wall_time_s=time.perf_counter() - started,
            )
        )
        region_path = result_dir / "region-summary.parquet"
        pd.DataFrame(
            [
                {
                    "time_s": duration_s,
                    "neuropil": region,
                    "activity_hz": activity,
                    "measure": "synapse-weighted activity proxy",
                }
                for region, activity in sorted(region_values.items())
            ],
            columns=["time_s", "neuropil", "activity_hz", "measure"],
        ).to_parquet(region_path, index=False, compression="zstd")
        upstream_path.unlink()

        wall_seconds = time.perf_counter() - started
        manifest_path = result_dir / "offline-manifest.json"
        manifest = {
            "schema_version": "1.0",
            "job_id": job_id,
            "snapshot": "783",
            "mode": "offline complete-v783 neural experiment; not embodied",
            "duration_ms": duration_ms,
            "seed": seed,
            "backend": "Brian2 NumPy — slow",
            "stimulated_flywire_id": str(neuron_id),
            "selected_population_ids": [str(value) for value in sorted(selected_ids)],
            "selected_spike_count": int(len(selected_spikes)),
            "region_measure": "synapse-weighted activity proxy, not calcium activity",
            "dataset_hashes": {
                item["id"]: item["sha256"] for item in dataset["artifacts"]
            },
            "source_commits": _source_commits(dataset),
            "wall_seconds": wall_seconds,
            "produced_files": [selected_path.name, region_path.name, manifest_path.name],
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        output.put(
            {
                "state": "completed",
                "progress": 1.0,
                "wall_seconds": wall_seconds,
                "result_dir": str(result_dir),
                "manifest": str(manifest_path),
                "selected_spike_count": int(len(selected_spikes)),
                "mode": "offline complete-v783 neural experiment; not embodied",
            }
        )
    except Exception as exc:
        output.put({"state": "error", "message": str(exc)})


def kaggle_offline_worker(
    root_value: str,
    job_id: str,
    duration_s: int,
    seed: int,
    nonce: str,
    output: mp.Queue,
) -> None:
    """Run the remote batch path inside the existing spawned-worker boundary."""
    from .kaggle_backend import KaggleBackendError, run_batch

    root = Path(root_value)
    try:
        dataset = json.loads((root / "config" / "dataset_manifest.json").read_text())
        result_dir = Path(dataset["data_root"]) / dataset["paths"]["runs"] / job_id
        started = time.perf_counter()
        result = run_batch(
            root,
            result_dir,
            job_id=job_id,
            nonce=nonce,
            duration_s=duration_s,
            progress=lambda message: _put_latest(output, message),
        )
        _put_latest(
            output,
            {
                "state": "completed",
                "progress": 1.0,
                "execution_stage": "validated",
                "wall_seconds": time.perf_counter() - started,
                "result_dir": str(result.result_dir),
                "manifest": result.manifest,
                "replay_path": str(result.parquet_path),
                "backend": "kaggle_genn",
                "duration_s": duration_s,
                "mode": "offline neural batch + replay; not embodied",
            },
        )
    except KaggleBackendError as exc:
        _put_latest(output, {"state": "error", "execution_stage": "kaggle", "message": str(exc)})
    except Exception as exc:
        _put_latest(output, {"state": "error", "execution_stage": "kaggle", "message": str(exc)})


@dataclass
class OfflineHandle:
    job_id: str
    process: mp.Process
    output: mp.Queue
    state: str = "initializing"
    latest: Mapping[str, Any] | None = None
    backend: str = "brian2_numpy"


class OfflineJobManager:
    PRESETS_MS = {5, 10, 25, 50}
    KAGGLE_DURATIONS_S = {10, 60, 300}

    def __init__(self, root: str | Path, live: RunManager) -> None:
        self.root = Path(root)
        self.live = live
        self.context = mp.get_context("spawn")
        self.jobs: dict[str, OfflineHandle] = {}

    def create(
        self,
        duration_ms: int | None,
        seed: int,
        *,
        backend: str = "brian2_numpy",
        duration_s: int | None = None,
    ) -> Mapping[str, Any]:
        if backend not in {"brian2_numpy", "kaggle_genn"}:
            raise ValueError("offline backend must be brian2_numpy or kaggle_genn")
        if backend == "brian2_numpy":
            if duration_s is not None or int(duration_ms or 0) not in self.PRESETS_MS:
                raise ValueError("Brian2 duration_ms must be one of 5, 10, 25, or 50")
        elif duration_ms is not None or int(duration_s or 0) not in self.KAGGLE_DURATIONS_S:
            raise ValueError("Kaggle duration_s must be one of 10, 60, or 300")
        if self.live.has_active_worker() or any(
            item.process.is_alive() for item in self.jobs.values()
        ):
            raise RuntimeError("a brain worker is already active")
        job_id = datetime.now(timezone.utc).strftime("offline-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        output = self.context.Queue(maxsize=4)
        if backend == "brian2_numpy":
            process = self.context.Process(
                target=offline_worker,
                args=(str(self.root), job_id, int(duration_ms), int(seed), output),
                name=f"flybrain-offline-{job_id}",
            )
        else:
            nonce = uuid.uuid4().hex
            process = self.context.Process(
                target=kaggle_offline_worker,
                args=(str(self.root), job_id, int(duration_s), int(seed), nonce, output),
                name=f"flybrain-kaggle-{job_id}",
            )
        self.jobs[job_id] = OfflineHandle(job_id, process, output, backend=backend)
        process.start()
        return {"job_id": job_id, "state": "initializing", "backend": backend}

    def frames(self, job_id: str, cursor: int, limit: int) -> Mapping[str, Any]:
        if cursor < 0 or not 1 <= limit <= 500:
            raise ValueError("cursor must be non-negative and limit must be 1 through 500")
        handle = self.jobs[job_id]
        self.poll(job_id)
        details = handle.latest or {}
        replay_path = details.get("replay_path")
        if replay_path is None:
            result_dir = details.get("result_dir")
            if result_dir:
                candidate = Path(str(result_dir)) / "selected-neuron-spikes.parquet"
                if candidate.exists():
                    replay_path = str(candidate)
        if replay_path is None or not Path(str(replay_path)).exists():
            return {"frames": [], "next_cursor": cursor, "complete": handle.state in {"completed", "error"}}
        import pyarrow.parquet as pq

        table = pq.read_table(str(replay_path)).slice(cursor, limit)
        frames = table.to_pylist()
        total = pq.ParquetFile(str(replay_path)).metadata.num_rows
        next_cursor = cursor + len(frames)
        return {"frames": frames, "next_cursor": next_cursor, "complete": next_cursor >= total and handle.state == "completed"}

    def has_active_worker(self) -> bool:
        for job_id, handle in self.jobs.items():
            self.poll(job_id)
            if handle.state in {"initializing", "running"}:
                return True
        return False

    def poll(self, job_id: str) -> Mapping[str, Any]:
        handle = self.jobs[job_id]
        while True:
            try:
                handle.latest = handle.output.get_nowait()
                handle.state = str(handle.latest.get("state", handle.state))
            except queue.Empty:
                break
        if handle.process.is_alive() and handle.process.pid is not None:
            try:
                child_rss = psutil.Process(handle.process.pid).memory_info().rss
                parent_rss = psutil.Process().memory_info().rss
                memory_gb = (child_rss + parent_rss) / 1024**3
                if memory_gb >= SOFT_MEMORY_GB:
                    handle.process.terminate()
                    handle.process.join(timeout=5)
                    limit = HARD_MEMORY_GB if memory_gb >= HARD_MEMORY_GB else SOFT_MEMORY_GB
                    handle.state = "error"
                    handle.latest = {
                        "state": "error",
                        "message": (
                            f"offline job terminated at the {limit} GB memory limit "
                            f"({memory_gb:.2f} GB measured)"
                        ),
                    }
            except (psutil.Error, OSError):
                pass
        if not handle.process.is_alive() and handle.state in {"initializing", "running"}:
            handle.state = "error"
            handle.latest = {"state": "error", "message": "offline worker exited unexpectedly"}
        return {"job_id": job_id, "state": handle.state, "details": handle.latest}
