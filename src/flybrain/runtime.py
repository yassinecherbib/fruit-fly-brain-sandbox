from __future__ import annotations

import json
import math
import multiprocessing as mp
import queue
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import psutil

from .adapters import DescendingDecoder, SensoryEncoder, PopulationDecoder
from .backends import ReducedFAFBBrain, FullFAFBBrain, GaitProxyMotorBackend, population_output, fafb_source_hashes, verify_complete_artifact
from .activity import RegionActivityAggregator
from .body import FlyGymVNCProxy
from .flight import FlightDecoder, FlightSensoryEncoder, FlyBodyFlightProxy, verify_flight_assets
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
from .job_contracts import (
    ACTIVE_JOB_STATES,
    JOB_SCHEMA_VERSION,
    REMOTE_BACKENDS,
    build_request_manifest,
    canonical_hash,
    create_job_manifest,
    read_job_manifest,
    safe_error_message,
    update_job_manifest,
    validate_stimulus_events,
    write_json_atomic,
)
from .recording import RunRecorder, file_sha256
from .replay import build_neural_replay, read_replay_page, write_replay
from .sensors import CompoundEyeSensor, EnvironmentState
from .worker_lease import exclusive_brain_worker, brain_worker_busy


def experiment_from_dict(data: Mapping[str, Any]) -> ExperimentConfig:
    values = dict(data)
    stimulus = values.get("stimulus", {})
    if not isinstance(stimulus, StimulusSettings):
        values["stimulus"] = StimulusSettings(**stimulus)
    if "lesions" in values:
        values["lesions"] = tuple(int(value) for value in values["lesions"])
    return ExperimentConfig(**values)


def validate_run_policy(config: ExperimentConfig, *, selected_circuit: str | None) -> None:
    if config.runtime_policy == "scientific_unbounded":
        return
    if selected_circuit is None:
        raise RuntimeError("live mode unavailable: no circuit passed the five-minute full-loop benchmark")
    if config.circuit_version != selected_circuit:
        raise ValueError(f"the benchmark-selected circuit is {selected_circuit}")


def resolve_runtime_circuit(root: Path, config: ExperimentConfig, dataset: Mapping[str, Any]) -> Path:
    if config.circuit_version == "fafb-v783-complete":
        if config.runtime_policy != "scientific_unbounded":
            raise ValueError("complete Brian2 closed loop requires scientific_unbounded")
        return Path(dataset["data_root"]) / dataset["paths"]["model_ready"] / "circuit_complete_v783.npz"
    if config.circuit_version not in {f"fafb-v783-{size}" for size in (500, 1000, 2000, 5000)} | {"fafb-v783-flight-500"}:
        raise ValueError("unsupported runtime circuit version")
    return circuit_path(root, config.circuit_version)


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


@exclusive_brain_worker()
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
    brain = body = None
    simulated_s = 0.0
    wall_started = time.perf_counter()
    peak_memory_gb = 0.0
    events: list[dict[str, Any]] = []
    def progress(stage: str, **values: Any) -> None:
        _put_latest(output, {"type": "status", "run_id": run_id,
                            "state": state, "stage": stage, **values})
    try:
        progress("Loading neural circuit")
        config = experiment_from_dict(config_data)
        dataset = json.loads((root / "config" / "dataset_manifest.json").read_text())
        registry_path = root / "config" / ("populations_flight.json" if config.locomotion == "flight" else "populations.json")
        registry = EvidenceRegistry.load(registry_path)
        path = resolve_runtime_circuit(root, config, dataset)
        full_options = {}
        if config.circuit_version == "fafb-v783-complete":
            full_options["expected_source_hashes"] = fafb_source_hashes(dataset)
            verify_complete_artifact(path, expected_source_hashes=full_options["expected_source_hashes"])
        circuit = CircuitDefinition.load(path)
        if set(registry.all_ids) - set(circuit.neuron_ids):
            raise RuntimeError("selected circuit does not retain every evidence seed")
        encoder_class = FlightSensoryEncoder if config.locomotion == "flight" else SensoryEncoder
        encoder = encoder_class(registry.population_ids, registry.sides)
        output_ids = (
            *registry.ids("descending_forward"),
            *registry.ids("descending_steering"),
        )
        if config.locomotion == "flight":
            output_ids = (*registry.ids("descending_flight_initiation"), *registry.ids("descending_flight_power"))
        decoder_class = FlightDecoder if config.locomotion == "flight" else PopulationDecoder
        decoder = decoder_class(registry.population_ids, registry.sides, timescale_s=config.motor_timescale_s)
        brain_class = FullFAFBBrain if config.circuit_version == "fafb-v783-complete" else ReducedFAFBBrain
        brain = brain_class(
            circuit,
            seed=config.seed,
            backend=config.backend,
            background_rate_hz=config.background_rate_hz,
            selected_rate_ids=output_ids,
            lesions=config.lesions,
            background_excluded_ids=output_ids if config.background_policy == "exclude_outputs" else (),
            **full_options,
        )
        progress("Preparing FlyGym body and cameras")
        body = FlyBodyFlightProxy(seed=config.seed, root=root) if config.locomotion == "flight" else FlyGymVNCProxy(seed=config.seed)
        motor_backend = GaitProxyMotorBackend(body, decoder, connected=config.brain_output_connected, silenced_ids=config.lesions)
        body_state = body.telemetry()
        environment = EnvironmentState(config.stimulus)
        eye = CompoundEyeSensor(baseline_first_camera=True)
        data_root = Path(dataset["data_root"])
        run_dir = data_root / dataset["paths"]["runs"] / run_id
        hashes = {
            item["id"]: str(item["sha256"])
            for item in dataset["artifacts"]
        }
        hashes["circuit"] = file_sha256(path)
        hashes["population_registry"] = file_sha256(registry_path)
        if config.locomotion == "flight":
            hashes["flight_body_manifest"] = file_sha256(root / "config/flight_body.json")
        from .capabilities import upgrade_code_hashes
        hashes.update({f"code/{name}": value for name, value in upgrade_code_hashes(root).items()})
        commits = _source_commits(dataset)
        if config.locomotion == "flight":
            commits["flybody"] = body.asset_manifest["commit"]
        recorder = RunRecorder(
            run_dir,
            run_id=run_id,
            config=asdict(config),
            hashes=hashes,
            source_commits=commits,
            registry_version=registry.version,
            citations=registry.citations,
            calibration={
                "decoder_version": decoder.version,
                "encoder_version": encoder.version,
                "motor_timescale_s": decoder.timescale_s,
                "visual_mapping": ("LC9 contrast + LC4 looming + HS/VS pooled bilateral image motion; uncalibrated spiking proxy for graded visual cells" if config.locomotion == "flight" else "LC9 peak tile contrast + LC4 looming pooling by official side; uncalibrated rates, no anatomical retinotopy"),
                "runtime_policy": config.runtime_policy,
                "production_qualified": False,
                "control_window_ms": config.control_window_ms,
                "controller": body.label,
                "measured_controller_settling_interval_s": 0.15,
                "region_measure": "synapse-weighted activity proxy",
                "brain_initial_state": brain.initial_state,
                "locomotion": config.locomotion,
                **({"flight_setup": "3 mm airborne release; 47.5 degree pitch; zero initial velocity; no leg-powered launch",
                    "wing_pattern": "218 Hz analytic motor proxy; DNp01-gated 0.5 s bouts; DNg02 amplitude/steering",
                    "flight_cameras": "native flybody pinhole eye cameras, 240x320, not FlyGym fisheye calibration",
                    "body_source_commit": body.asset_manifest["commit"],
                    "stable_flight_qualified": False} if config.locomotion == "flight" else {}),
            },
            seed=config.seed,
            enabled=config.recording_policy != "off",
            capabilities=jsonable(build_capability_report(root)),
        )
        progress("First neural and physics window" + (" · compiling Cython" if config.backend == "cython" else ""),
                 run_dir=str(run_dir), frames_captured=0, spikes_captured=0)
        window_s = config.control_window_ms / 1000.0
        requested_windows = config.duration_s / window_s
        nearest_windows = round(requested_windows)
        total_windows = (
            nearest_windows
            if abs(requested_windows - nearest_windows) <= 1e-9
            else math.ceil(requested_windows)
        )
        completed_windows = 0
        last_display_wall = 0.0
        display_count = 0
        stop_requested = False
        last_recording_flush_wall = time.perf_counter()
        while completed_windows < total_windows and not stop_requested:
            while True:
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    break
                kind = command.get("type")
                if kind == "pause":
                    state = "paused"
                    progress("Paused")
                elif kind == "resume":
                    state = "running"
                    progress("Simulating")
                elif kind == "stop":
                    stop_requested = True
                    state = "stopping"
                    progress("Saving recording")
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
            if completed_windows == 0:
                progress("Rendering first measured compound-eye frame")
            camera_pixels = body.capture_compound_eye(
                threat_x, threat_y, environment.settings.threat_size_deg
            )
            sensory = eye.observe_camera(environment, body_state, camera_pixels)
            drives = encoder.encode(sensory)
            if completed_windows == 0:
                progress("First neural window" + (" · compiling Cython" if config.backend == "cython" else " · NumPy"))
            brain_step = brain.step(simulated_s, drives, window_s=window_s)
            if completed_windows == 0:
                progress("Advancing first physics window")
            motor_backend.connected = config.brain_output_connected
            body_state = motor_backend.step(population_output(brain_step, registry.population_ids), window_s)
            motor = motor_backend.last_command
            environment.advance(window_s)
            state = "running"
            completed_windows += 1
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
            measured_updates = 1.0 / max(now - last_display_wall, 1e-9) if display_count else 0.0
            if should_display:
                display_count += 1
                last_display_wall = now
            environment_values = environment.as_dict(body_state)
            events.extend(environment.take_events())
            frame = TelemetryFrame(
                run_id=run_id,
                state=state,
                time_s=simulated_s,
                sensory=sensory,
                brain=brain_step,
                motor=motor,
                body=body_state,
                environment=environment_values,
                simulation_speed=simulation_speed,
                render_fps=measured_updates,
                memory_mb=memory_gb * 1024,
                writer_backlog=recorder.backlog,
                events=tuple(events[-4:]),
            )
            recorder.record(frame)
            # A slow scientific run must persist data in wall time too. Waiting
            # five simulated seconds can otherwise hide recordings for minutes.
            if completed_windows == 1 or now - last_recording_flush_wall >= 2.0:
                recorder.flush(simulated_s)
                last_recording_flush_wall = now
            if should_display:
                _put_latest(
                    output,
                    {"type": "telemetry", "data": jsonable(frame),
                     "progress": {"stage": "Simulating", "frames_captured": recorder.frames_written,
                                  "spikes_captured": recorder.spikes_written, "run_dir": str(run_dir)}},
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
        recorder.finish(final_state, performance=performance,
                        warnings=("Flight motor proxy from airborne release; ground launch and sustained flight unqualified",) if config.locomotion == "flight" else ())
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
    finally:
        if brain is not None:
            brain.close()
        if body is not None:
            body.close()


@dataclass
class RunHandle:
    run_id: str
    process: mp.Process
    output: mp.Queue
    commands: mp.Queue
    state: str = "initializing"
    latest: Mapping[str, Any] | None = None
    final: Mapping[str, Any] | None = None
    progress: dict[str, Any] = field(default_factory=lambda: {"stage": "Starting worker", "frames_captured": 0, "spikes_captured": 0})
    wall_started: float = field(default_factory=time.perf_counter)
    wall_finished: float | None = None
    config: Mapping[str, Any] | None = None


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
        if brain_worker_busy(self.root) or self._active() is not None or (
            self.external_busy is not None and self.external_busy()
        ):
            raise RuntimeError("another brain worker is already active")
        config = experiment_from_dict(config_data)
        from .capabilities import qualified_upgrade_circuit
        selected = qualified_upgrade_circuit(self.root, config)
        validate_run_policy(config, selected_circuit=selected)
        dataset = json.loads((self.root / "config" / "dataset_manifest.json").read_text())
        path = resolve_runtime_circuit(self.root, config, dataset)
        if not path.is_file():
            raise ValueError("requested circuit artifact is unavailable")
        if config.locomotion == "flight":
            verify_flight_assets(self.root)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        output = self.context.Queue(maxsize=4)
        commands = self.context.Queue(maxsize=32)
        process = self.context.Process(
            target=simulation_worker,
            args=(str(self.root), run_id, asdict(config), output, commands),
            name=f"flybrain-live-{run_id}",
        )
        handle = RunHandle(run_id, process, output, commands, config=asdict(config))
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
                handle.progress.update(message.get("progress", {}))
            elif kind in {"status", "final", "error"}:
                handle.state = str(message.get("state", handle.state))
                handle.progress.update({key: value for key, value in message.items() if key not in {"type", "state", "run_id"}})
                if kind in {"final", "error"}:
                    handle.final = message
                    handle.wall_finished = time.perf_counter()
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
            handle.wall_finished = time.perf_counter()
        return {
            "run_id": run_id,
            "state": handle.state,
            "latest": handle.latest,
            "final": handle.final,
            "progress": handle.progress,
            "wall_elapsed_s": (handle.wall_finished or time.perf_counter()) - handle.wall_started,
            "config": handle.config,
        }

    def has_active_worker(self) -> bool:
        return self._active() is not None


@exclusive_brain_worker()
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
        result_dir.mkdir(parents=True, exist_ok=True)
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
        import pyarrow as pa

        replay_source = selected_spikes.copy()
        replay_source["flywire_id"] = replay_source["flywire_id"].astype(str)
        replay_path = result_dir / "replay-frames.parquet"
        write_replay(
            build_neural_replay(
                pa.Table.from_pandas(replay_source, preserve_index=False),
                duration_s=duration_ms / 1000.0,
                manifest_id=f"legacy-brian2-{job_id}",
                seed=seed,
                stage="complete-brian2-neural",
            ),
            replay_path,
        )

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
            "produced_files": [selected_path.name, replay_path.name, region_path.name, manifest_path.name],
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
                "replay_path": str(replay_path),
                "selected_spike_count": int(len(selected_spikes)),
                "mode": "offline complete-v783 neural experiment; not embodied",
            }
        )
    except Exception as exc:
        output.put({"state": "error", "message": str(exc)})


def _emit_job(output: mp.Queue, manifest_path: Path, message: Mapping[str, Any]) -> None:
    update_job_manifest(manifest_path, message)
    _put_latest(output, message)


@exclusive_brain_worker()
def remote_offline_worker(
    root_value: str,
    manifest_value: str,
    output: mp.Queue,
    resume: bool = False,
) -> None:
    """Run or resume one remote job without ever resubmitting on recovery."""
    root = Path(root_value)
    manifest_path = Path(manifest_value)
    manifest = read_job_manifest(manifest_path)
    request = manifest["request"]
    scientific = request["scientific"]
    backend = scientific["backend"]
    result_dir = manifest_path.parent
    started = time.perf_counter()

    def progress(message: Mapping[str, Any]) -> None:
        _emit_job(output, manifest_path, message)

    try:
        if backend == "kaggle_genn":
            from .kaggle_backend import run_batch

            result = run_batch(root, result_dir, request=request, progress=progress, resume=resume)
        elif backend == "persistent_genn":
            from .persistent_backend import run_batch

            result = run_batch(result_dir, request=request, progress=progress, resume=resume)
        else:
            raise ValueError(f"unsupported remote backend: {backend}")
        progress(
            {
                "state": "completed",
                "execution_stage": "validated",
                "progress": {
                    "kind": "determinate",
                    "simulated_s": scientific["duration_s"],
                    "target_s": scientific["duration_s"],
                },
                "wall_seconds": time.perf_counter() - started,
                "result_dir": str(result.result_dir),
                "validated_result": str(result.result_dir / "validated-result.json"),
                "replay_path": str(result.replay_path),
                "spike_path": str(result.spike_path),
                "backend": backend,
                "duration_s": scientific["duration_s"],
                "mode": scientific["mode"],
                "manifest_id": request["request_hash"],
            }
        )
    except Exception as exc:
        progress(
            {
                "state": "error",
                "execution_stage": "remote",
                "message": safe_error_message(exc),
            }
        )


@dataclass
class OfflineHandle:
    job_id: str
    manifest_path: Path
    process: mp.Process | None = None
    output: mp.Queue | None = None
    state: str = "queued"
    latest: Mapping[str, Any] | None = None
    backend: str = "brian2_numpy"
    recovered: bool = False


class OfflineJobManager:
    PRESETS_MS = {5, 10, 25, 50}
    REMOTE_DURATIONS_S = {10, 60, 300}

    def __init__(self, root: str | Path, live: RunManager) -> None:
        self.root = Path(root)
        self.live = live
        self.context = mp.get_context("spawn")
        self.jobs: dict[str, OfflineHandle] = {}
        dataset = json.loads((self.root / "config" / "dataset_manifest.json").read_text())
        self.dataset = dataset
        self.runs_root = Path(dataset["data_root"]) / dataset["paths"]["runs"]
        self._recover_manifests()

    def _recover_manifests(self) -> None:
        if not self.runs_root.exists():
            return
        for path in self.runs_root.glob("offline-*/job-manifest.json"):
            try:
                manifest = read_job_manifest(path)
            except (OSError, ValueError):
                continue
            job_id = str(manifest["job_id"])
            self.jobs[job_id] = OfflineHandle(
                job_id=job_id,
                manifest_path=path,
                state=str(manifest["state"]),
                latest=manifest,
                backend=str(manifest.get("backend", "brian2_numpy")),
                recovered=True,
            )

    def _code_version(self) -> str:
        try:
            return subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.root,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    def _active_handles(self) -> list[OfflineHandle]:
        active: list[OfflineHandle] = []
        for handle in self.jobs.values():
            if handle.process is not None and handle.process.is_alive():
                active.append(handle)
            elif handle.state in ACTIVE_JOB_STATES:
                active.append(handle)
        return active

    def _start_remote(self, handle: OfflineHandle, *, resume: bool) -> None:
        output = self.context.Queue(maxsize=8)
        process = self.context.Process(
            target=remote_offline_worker,
            args=(str(self.root), str(handle.manifest_path), output, resume),
            name=f"flybrain-{handle.backend}-{handle.job_id}",
        )
        handle.output = output
        handle.process = process
        handle.recovered = False
        process.start()

    def create(
        self,
        duration_ms: int | None,
        seed: int,
        *,
        backend: str = "brian2_numpy",
        mode: str = "neural",
        duration_s: int | None = None,
        stimulus: Mapping[str, Any] | None = None,
        stimulus_events: tuple[Mapping[str, Any], ...] = (),
    ) -> Mapping[str, Any]:
        if backend not in {"brian2_numpy", *REMOTE_BACKENDS}:
            raise ValueError("offline backend must be brian2_numpy, kaggle_genn, or persistent_genn")
        if mode not in {"neural", "embodied"}:
            raise ValueError("offline mode must be neural or embodied")
        if backend == "brian2_numpy":
            if mode != "neural":
                raise ValueError("the historical Brian2 offline backend is neural-only")
            if duration_s is not None or int(duration_ms or 0) not in self.PRESETS_MS:
                raise ValueError("Brian2 duration_ms must be one of 5, 10, 25, or 50")
            if stimulus_events:
                raise ValueError("the historical Brian2 offline backend does not accept scheduled environment changes")
        else:
            if duration_ms is not None or int(duration_s or 0) not in self.REMOTE_DURATIONS_S:
                raise ValueError("remote duration_s must be one of 10, 60, or 300")
            validate_stimulus_events(stimulus_events, int(duration_s))
            if backend == "kaggle_genn" and mode == "embodied":
                raise ValueError("Kaggle embodied execution is not qualified; use persistent_genn after configuring the real GPU runner")
        if brain_worker_busy(self.root) or self.live.has_active_worker() or self._active_handles():
            raise RuntimeError("a brain worker is already active")
        job_id = datetime.now(timezone.utc).strftime("offline-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        result_dir = self.runs_root / job_id
        result_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = result_dir / "job-manifest.json"
        if backend == "brian2_numpy":
            scientific = {
                "job_id": job_id,
                "backend": backend,
                "mode": mode,
                "duration_ms": int(duration_ms),
                "seed": int(seed),
                "snapshot": "783",
            }
            request = {
                "schema_version": JOB_SCHEMA_VERSION,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "scientific": scientific,
                "request_hash": canonical_hash(scientific),
            }
        else:
            request = build_request_manifest(
                job_id=job_id,
                nonce=uuid.uuid4().hex,
                backend=backend,
                mode=mode,
                duration_s=int(duration_s),
                seed=int(seed),
                stimulus=stimulus or {},
                stimulus_events=stimulus_events,
                dataset_hashes={item["id"]: item["sha256"] for item in self.dataset["artifacts"]},
                code_version=self._code_version(),
            )
        manifest = create_job_manifest(request)
        write_json_atomic(manifest_path, manifest)
        output = self.context.Queue(maxsize=8)
        if backend == "brian2_numpy":
            process = self.context.Process(
                target=offline_worker,
                args=(str(self.root), job_id, int(duration_ms), int(seed), output),
                name=f"flybrain-offline-{job_id}",
            )
        else:
            process = self.context.Process(
                target=remote_offline_worker,
                args=(str(self.root), str(manifest_path), output, False),
                name=f"flybrain-{backend}-{job_id}",
            )
        handle = OfflineHandle(job_id, manifest_path, process, output, "queued", manifest, backend)
        self.jobs[job_id] = handle
        process.start()
        return {"job_id": job_id, "state": "queued", "backend": backend, "mode": mode, "manifest_id": request["request_hash"]}

    def list(self) -> Mapping[str, Any]:
        jobs = [self.poll(job_id) for job_id in sorted(self.jobs, reverse=True)]
        return {"jobs": jobs}

    def frames(
        self,
        job_id: str,
        cursor: int,
        limit: int,
        *,
        seek_s: float | None = None,
    ) -> Mapping[str, Any]:
        handle = self.jobs[job_id]
        status = self.poll(job_id)
        manifest = read_job_manifest(handle.manifest_path)
        if status["state"] != "completed":
            raise ValueError("replay is available only after successful validation")
        replay_path = manifest.get("replay_path")
        if replay_path is None or not Path(str(replay_path)).exists():
            raise ValueError("validated replay frames are unavailable")
        page = dict(read_replay_page(replay_path, cursor=cursor, limit=limit, seek_s=seek_s))
        page.update(
            {
                "job_id": job_id,
                "manifest_id": manifest["request"]["request_hash"],
                "mode": manifest.get("mode", manifest["request"]["scientific"].get("mode", "neural")),
                "seed": manifest["request"]["scientific"].get("seed"),
            }
        )
        return page

    def has_active_worker(self) -> bool:
        for job_id in tuple(self.jobs):
            if self.poll(job_id)["state"] in ACTIVE_JOB_STATES:
                return True
        return False

    def _resume_recovered(self, handle: OfflineHandle, manifest: Mapping[str, Any]) -> None:
        if handle.backend not in REMOTE_BACKENDS:
            update_job_manifest(handle.manifest_path, {"state": "error", "message": "local offline worker was interrupted by the API restart"})
            return
        if manifest["state"] == "submitting":
            update_job_manifest(
                handle.manifest_path,
                {
                    "state": "blocked",
                    "message": "submission outcome is uncertain after restart; automatic resubmission is forbidden",
                },
            )
            return
        if manifest["state"] == "queued":
            self._start_remote(handle, resume=False)
        else:
            self._start_remote(handle, resume=True)

    def poll(self, job_id: str) -> Mapping[str, Any]:
        handle = self.jobs[job_id]
        manifest = read_job_manifest(handle.manifest_path)
        handle.state = str(manifest["state"])
        handle.latest = manifest
        if handle.recovered and handle.state in ACTIVE_JOB_STATES:
            self._resume_recovered(handle, manifest)
        if handle.output is not None:
            while True:
                try:
                    message = handle.output.get_nowait()
                    if handle.backend == "brian2_numpy" and isinstance(message, Mapping):
                        update_job_manifest(handle.manifest_path, message)
                except queue.Empty:
                    break
            manifest = read_job_manifest(handle.manifest_path)
            handle.state = str(manifest["state"])
            handle.latest = manifest
        if handle.process is not None and handle.process.is_alive() and handle.process.pid is not None:
            try:
                child_rss = psutil.Process(handle.process.pid).memory_info().rss
                parent_rss = psutil.Process().memory_info().rss
                memory_gb = (child_rss + parent_rss) / 1024**3
                if memory_gb >= SOFT_MEMORY_GB:
                    handle.process.terminate()
                    handle.process.join(timeout=5)
                    limit = HARD_MEMORY_GB if memory_gb >= HARD_MEMORY_GB else SOFT_MEMORY_GB
                    manifest = update_job_manifest(
                        handle.manifest_path,
                        {
                            "state": "error",
                            "message": f"offline job terminated at the {limit} GB memory limit ({memory_gb:.2f} GB measured)",
                        },
                    )
                    handle.state = "error"
                    handle.latest = manifest
            except (psutil.Error, OSError):
                pass
        if handle.process is not None and not handle.process.is_alive() and handle.state in ACTIVE_JOB_STATES:
            manifest = update_job_manifest(
                handle.manifest_path,
                {"state": "error", "message": f"offline worker exited unexpectedly with code {handle.process.exitcode}"},
            )
            handle.state = "error"
            handle.latest = manifest
        return {"job_id": job_id, "state": handle.state, "details": handle.latest}
