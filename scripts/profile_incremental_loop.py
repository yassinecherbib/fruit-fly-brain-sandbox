"""Incrementally profile the actual 500-neuron embodied loop.

Stages are deliberately cumulative, not isolated substitutions:

1. brain_only: synthetic SensoryFrame -> encoder -> Brian2 -> decoder
2. brain_camera: stage 1 + real FlyGym bilateral camera -> feature extractor
3. brain_camera_physics: stage 2 + MuJoCo body stepping
4. full_loop: stage 3 + lossless Parquet recording

Each stage runs in a spawned worker and publishes serialized telemetry through a
bounded multiprocessing Queue, matching the live worker's process boundary.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import sys
import tempfile
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import psutil


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.adapters import DescendingDecoder, LegacySensoryEncoder as SensoryEncoder  # noqa: E402
from flybrain.body import FlyGymVNCProxy  # noqa: E402
from flybrain.brain import PersistentBrian2Brain  # noqa: E402
from flybrain.circuit import CircuitDefinition, circuit_path  # noqa: E402
from flybrain.contracts import (  # noqa: E402
    BodyTelemetry,
    ExperimentConfig,
    SensoryFrame,
    TelemetryFrame,
    jsonable,
)
from flybrain.evidence import EvidenceRegistry  # noqa: E402
from flybrain.recording import RunRecorder  # noqa: E402
from flybrain.sensors import CompoundEyeSensor, EnvironmentState  # noqa: E402


STAGES = (
    "brain_only",
    "brain_camera",
    "brain_camera_physics",
    "full_loop",
)


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {key: 0.0 for key in ("mean", "stddev", "median", "p95", "min", "max")}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, round((len(ordered) - 1) * 0.95))
    midpoint = len(ordered) // 2
    median = (
        ordered[midpoint]
        if len(ordered) % 2
        else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    )
    return {
        "mean": fmean(values),
        "stddev": pstdev(values) if len(values) > 1 else 0.0,
        "median": median,
        "p95": ordered[p95_index],
        "min": ordered[0],
        "max": ordered[-1],
    }


def _put_latest(output: mp.Queue, message: dict[str, Any]) -> None:
    """Mirror the bounded, latest-state telemetry policy of the live worker."""

    try:
        output.put_nowait(message)
    except queue.Full:
        try:
            output.get_nowait()
        except queue.Empty:
            pass
        output.put_nowait(message)


def _synthetic_frame(time_s: float) -> SensoryFrame:
    """Dummy input for stage 1; intentionally skips every sensor implementation."""

    return SensoryFrame(
        time_s=time_s,
        visual_luminance=0.18,
        threat_luminance=0.45,
        visual_motion=0.25,
        looming_expansion=0.50,
        odor_concentration=0.40,
        odor_left=0.36,
        odor_right=0.44,
        temperature_c=28.0,
        temperature_warm_drive=0.30,
        temperature_cool_drive=0.0,
    )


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


def _profile_worker(
    root_value: str,
    stage: str,
    windows: int,
    warmup_windows: int,
    seed: int,
    telemetry_output: mp.Queue,
    result_output: mp.Queue,
) -> None:
    root = Path(root_value)
    body: FlyGymVNCProxy | None = None
    recorder: RunRecorder | None = None
    temporary_recording: tempfile.TemporaryDirectory[str] | None = None
    try:
        if stage not in STAGES:
            raise ValueError(f"unknown stage: {stage}")
        include_camera = stage != "brain_only"
        include_physics = stage in {"brain_camera_physics", "full_loop"}
        include_recording = stage == "full_loop"

        initialization_started = time.perf_counter()
        registry = EvidenceRegistry.load(root / "config" / "populations.json")
        circuit = CircuitDefinition.load(circuit_path(root, "fafb-v783-500"))
        config = ExperimentConfig(
            duration_s=(warmup_windows + windows) * 0.05,
            seed=seed,
            circuit_version="fafb-v783-500",
            background_rate_hz=2.0,
        )
        encoder = SensoryEncoder(registry.population_ids, registry.sides)
        decoder = DescendingDecoder(registry.population_ids, registry.sides)
        output_ids = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
        brain = PersistentBrian2Brain(
            circuit,
            seed=seed,
            background_rate_hz=config.background_rate_hz,
            selected_rate_ids=output_ids,
        )
        environment = EnvironmentState(config.stimulus)
        eye = CompoundEyeSensor()
        body_state = BodyTelemetry(0.0, 0.0, 0.8, 0.0, 0.0, "no MuJoCo in this stage")
        if include_camera:
            body = FlyGymVNCProxy(seed=seed)
            body_state = body.telemetry()
        if include_recording:
            temporary_recording = tempfile.TemporaryDirectory(prefix="flybrain-incremental-")
            recorder = RunRecorder(
                Path(temporary_recording.name) / "run",
                run_id=f"incremental-{stage}",
                config=asdict(config),
                hashes={},
                source_commits={},
                registry_version=registry.version,
                citations=registry.citations,
                calibration={"purpose": "incremental full-loop profile"},
                seed=seed,
            )
        initialization_s = time.perf_counter() - initialization_started

        component_times: dict[str, list[float]] = {
            "sensory": [],
            "encoder": [],
            "brain": [],
            "decoder": [],
            "physics": [],
            "recording": [],
            "ipc_publish": [],
            "total_window": [],
        }
        peak_memory_gb = _combined_memory_gb()
        telemetry_sent = 0
        simulated_s = 0.0

        def run_window(*, measure: bool, publish: bool) -> None:
            nonlocal body_state, peak_memory_gb, telemetry_sent, simulated_s
            started = time.perf_counter()

            sensory_started = time.perf_counter()
            if include_camera:
                assert body is not None
                threat_x, threat_y = environment.threat_position(body_state)
                camera_rgb = body.capture_compound_eye(
                    threat_x, threat_y, environment.settings.threat_size_deg
                )
                sensory = eye.observe_camera(environment, body_state, camera_rgb)
            else:
                sensory = _synthetic_frame(simulated_s)
            sensory_s = time.perf_counter() - sensory_started

            encoded_started = time.perf_counter()
            drives = encoder.encode(sensory)
            encoder_s = time.perf_counter() - encoded_started

            brain_started = time.perf_counter()
            brain_step = brain.step(simulated_s, drives, window_s=0.05)
            brain_s = time.perf_counter() - brain_started

            decoder_started = time.perf_counter()
            motor = decoder.decode(brain_step)
            decoder_s = time.perf_counter() - decoder_started

            physics_s = 0.0
            if include_physics:
                assert body is not None
                physics_started = time.perf_counter()
                body_state = body.step(motor, 0.05)
                physics_s = time.perf_counter() - physics_started

            environment.advance(0.05)
            simulated_s = environment.elapsed_s
            memory_gb = _combined_memory_gb()
            peak_memory_gb = max(peak_memory_gb, memory_gb)

            recording_s = 0.0
            frame = TelemetryFrame(
                run_id=f"incremental-{stage}",
                state="running",
                time_s=simulated_s,
                sensory=sensory,
                brain=brain_step,
                motor=motor,
                body=body_state,
                environment=environment.as_dict(body_state if include_camera else None),
                simulation_speed=0.0,
                render_fps=10.0,
                memory_mb=memory_gb * 1024,
                writer_backlog=recorder.backlog if recorder else 0,
            )
            if measure and include_recording:
                recording_started = time.perf_counter()
                assert recorder is not None
                recorder.record(frame)
                recording_s = time.perf_counter() - recording_started

            ipc_s = 0.0
            if measure and publish:
                ipc_started = time.perf_counter()
                _put_latest(telemetry_output, {"type": "telemetry", "data": jsonable(frame)})
                ipc_s = time.perf_counter() - ipc_started
                telemetry_sent += 1

            if measure:
                component_times["sensory"].append(sensory_s)
                component_times["encoder"].append(encoder_s)
                component_times["brain"].append(brain_s)
                component_times["decoder"].append(decoder_s)
                component_times["physics"].append(physics_s)
                component_times["recording"].append(recording_s)
                component_times["ipc_publish"].append(ipc_s)
                component_times["total_window"].append(time.perf_counter() - started)

        # Warm all stateful components before collecting statistics.
        for _ in range(warmup_windows):
            run_window(measure=False, publish=False)

        # 20 Hz control means one display publication every two windows at 10 FPS.
        for index in range(windows):
            run_window(measure=True, publish=index % 2 == 1)

        finish_s = 0.0
        if recorder:
            finish_started = time.perf_counter()
            recorder.finish(
                "completed",
                performance={
                    "simulated_seconds": simulated_s,
                    "lost_records": 0,
                    "profile_stage": stage,
                },
            )
            finish_s = time.perf_counter() - finish_started

        result_output.put(
            {
                "type": "result",
                "stage": stage,
                "initialization_s": initialization_s,
                "windows": windows,
                "warmup_windows": warmup_windows,
                "control_window_s": 0.05,
                "simulated_seconds_measured": windows * 0.05,
                "component_seconds": {
                    name: _summary(values) for name, values in component_times.items()
                },
                "peak_combined_memory_gb": peak_memory_gb,
                "telemetry_messages_sent": telemetry_sent,
                "recorder_finish_s": finish_s,
                "stage_features": {
                    "synthetic_sensory_direct_to_encoder": not include_camera,
                    "real_flygym_camera_and_feature_extraction": include_camera,
                    "mujoco_physics_step": include_physics,
                    "lossless_parquet_recording": include_recording,
                    "spawned_worker_and_bounded_telemetry_queue": True,
                },
            }
        )
    except Exception as exc:
        result_output.put(
            {
                "type": "error",
                "stage": stage,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        if body is not None:
            body.close()
        if temporary_recording is not None:
            temporary_recording.cleanup()


def _run_stage(
    context: mp.context.BaseContext,
    *,
    stage: str,
    windows: int,
    warmup_windows: int,
    seed: int,
) -> dict[str, Any]:
    telemetry_queue = context.Queue(maxsize=4)
    result_queue = context.Queue(maxsize=1)
    process = context.Process(
        target=_profile_worker,
        args=(
            str(ROOT),
            stage,
            windows,
            warmup_windows,
            seed,
            telemetry_queue,
            result_queue,
        ),
        name=f"flybrain-incremental-{stage}",
    )
    process.start()
    telemetry_received = 0
    result: dict[str, Any] | None = None
    while result is None:
        try:
            result = result_queue.get(timeout=0.05)
        except queue.Empty:
            pass
        while True:
            try:
                telemetry_queue.get_nowait()
                telemetry_received += 1
            except queue.Empty:
                break
        if not process.is_alive() and result is None:
            try:
                result = result_queue.get_nowait()
            except queue.Empty:
                raise RuntimeError(f"{stage} worker exited with code {process.exitcode}")
    process.join(timeout=15)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
        raise RuntimeError(f"{stage} worker did not exit cleanly")
    if result["type"] == "error":
        raise RuntimeError(f"{stage}: {result['message']}\n{result['traceback']}")
    result["telemetry_messages_received_by_parent"] = telemetry_received
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=120, help="Measured 50 ms control windows")
    parser.add_argument("--warmup-windows", type=int, default=5)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=STAGES,
        help="Cumulative stages to run; defaults to all stages in order",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "config" / "incremental_profile.json",
    )
    args = parser.parse_args()
    if args.windows < 4:
        raise ValueError("use at least four measured windows for meaningful variance")
    if args.warmup_windows < 0:
        raise ValueError("warmup windows must be non-negative")

    context = mp.get_context("spawn")
    results = []
    previous_mean = 0.0
    for stage in args.stages:
        print(f"Profiling {stage} ({args.windows} windows)...", flush=True)
        result = _run_stage(
            context,
            stage=stage,
            windows=args.windows,
            warmup_windows=args.warmup_windows,
            seed=args.seed,
        )
        mean_s = result["component_seconds"]["total_window"]["mean"]
        result["marginal_mean_window_s_vs_previous_stage"] = mean_s - previous_mean
        previous_mean = mean_s
        results.append(result)

    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "circuit_version": "fafb-v783-500",
        "method": (
            "Cumulative spawned-worker profile. Every later stage retains the prior "
            "stage's components. Telemetry is serialized through a bounded multiprocessing "
            "Queue at 10 simulated FPS (every two 50 ms control windows)."
        ),
        "requested_stages": list(args.stages),
        "stages": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
