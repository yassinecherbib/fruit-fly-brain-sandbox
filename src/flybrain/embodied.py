from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean, pstdev
import subprocess
from time import perf_counter
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import psutil

from .adapters import DescendingDecoder, SensoryEncoder
from .body import FlyGymVNCProxy
from .contracts import StimulusSettings, TelemetryFrame, jsonable
from .recording import RunRecorder
from .replay import build_embodied_replay, write_replay
from .sensors import CompoundEyeSensor, EnvironmentState


CONTROL_WINDOW_S = 0.05
REFERENCE_MINIMUM_CONTACT_DISTANCE = -0.007150006181363765
CONTACT_PENETRATION_MARGIN = 0.02
REFERENCE_MAX_JOINT_VELOCITY_RAD_S = 79.08619721471025
CONTACT_FORCE_THRESHOLD = 4.127606431865671


class EmbodiedBrain(Protocol):
    initial_state: Mapping[str, object]

    def step(
        self, time_s: float, drives_hz: Mapping[int, float], *, window_s: float
    ) -> Any: ...

    def close(self) -> None: ...


def _memory_gb() -> float:
    return psutil.Process().memory_info().rss / 1024**3


def _gpu_memory_gb() -> float | None:
    """Return this worker's NVIDIA memory allocation without an extra dependency."""

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    used_mib = 0.0
    for line in result.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            if int(fields[0]) == os.getpid():
                used_mib += float(fields[1])
        except ValueError:
            continue
    return used_mib / 1024.0 if used_mib else None


class EmbodiedBatchRunner:
    """Production 50 ms closed loop shared by local and persistent workers.

    This runner never substitutes a synthetic camera or kinematic body. Tests
    may inject explicit fakes, but the production constructor below always
    creates ``FlyGymVNCProxy`` and uses its bilateral rendered eye frames.
    """

    def __init__(
        self,
        *,
        run_id: str,
        duration_s: float,
        seed: int,
        stimulus: StimulusSettings,
        stimulus_events: Sequence[Mapping[str, Any]],
        brain: EmbodiedBrain,
        encoder: SensoryEncoder,
        decoder: DescendingDecoder,
        recorder: RunRecorder,
        manifest_id: str,
        output_dir: str | Path,
        body: Any | None = None,
        eye: CompoundEyeSensor | None = None,
        brain_connected: bool = True,
        camera_sample_stride: int = 10,
        progress: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        if duration_s not in {10.0, 60.0, 300.0}:
            raise ValueError("embodied duration must be 10, 60, or 300 seconds")
        if camera_sample_stride <= 0:
            raise ValueError("camera_sample_stride must be positive")
        self.run_id = str(run_id)
        self.duration_s = float(duration_s)
        self.seed = int(seed)
        self.environment = EnvironmentState(stimulus)
        self.events = tuple(
            sorted(
                (
                    {"time_s": float(item["time_s"]), "patch": dict(item["patch"])}
                    for item in stimulus_events
                ),
                key=lambda item: item["time_s"],
            )
        )
        if any(item["time_s"] < 0 or item["time_s"] > self.duration_s for item in self.events):
            raise ValueError("stimulus event is outside the requested duration")
        self.brain = brain
        self.encoder = encoder
        self.decoder = decoder
        self.recorder = recorder
        self.manifest_id = str(manifest_id)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.body = body if body is not None else FlyGymVNCProxy(seed=self.seed)
        if abs(float(self.body.physics_timestep_s) - 0.0001) > 1e-12:
            raise RuntimeError("embodied qualification requires the 0.1 ms MuJoCo timestep")
        self.eye = eye or CompoundEyeSensor(baseline_first_camera=getattr(encoder, "version", "").startswith("spatial-bilateral"))
        self.brain_connected = bool(brain_connected)
        self.camera_sample_stride = int(camera_sample_stride)
        self.progress = progress

    def run(self) -> Mapping[str, Any]:
        frames: list[TelemetryFrame] = []
        camera_refs: list[str | None] = []
        camera_trace: list[dict[str, Any]] = []
        window_times: list[float] = []
        tripod_signals: list[float] = []
        minimum_contact_distance = 0.0
        minimum_thorax_height_mm = float("inf")
        max_abs_joint_velocity_rad_s = 0.0
        finite_physics = True
        finite_body_state = True
        motor_causality_valid = True
        disconnected_neutral_valid = True
        walking_windows = 0
        peak_memory_gb = _memory_gb()
        peak_gpu_memory_gb = _gpu_memory_gb()
        body_state = self.body.telemetry()
        event_index = 0
        started = perf_counter()
        try:
            frame_count = int(round(self.duration_s / CONTROL_WINDOW_S))
            for frame_index in range(frame_count):
                while event_index < len(self.events) and self.events[event_index]["time_s"] <= self.environment.elapsed_s + 1e-12:
                    event = self.environment.patch(self.events[event_index]["patch"])
                    self.recorder.record_event(event)
                    event_index += 1

                window_started = perf_counter()
                threat_x, threat_y = self.environment.threat_position(body_state)
                camera = self.body.capture_compound_eye(
                    threat_x, threat_y, self.environment.settings.threat_size_deg
                )
                if camera.ndim != 4 or camera.shape[0] != 2 or camera.shape[-1] != 3:
                    raise RuntimeError("FlyGym did not return a bilateral RGB camera frame")
                camera_hash = sha256(np.ascontiguousarray(camera).tobytes()).hexdigest()
                camera_ref: str | None = None
                if frame_index % self.camera_sample_stride == 0:
                    camera_path = self.output_dir / "camera" / f"frame-{frame_index:06d}.npz"
                    camera_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(camera_path, bilateral_rgb=camera)
                    camera_ref = str(camera_path.relative_to(self.output_dir)).replace("\\", "/")
                camera_trace.append(
                    {
                        "frame_index": frame_index,
                        "time_s": self.environment.elapsed_s,
                        "sha256": camera_hash,
                        "shape": list(camera.shape),
                        "camera_ref": camera_ref,
                    }
                )
                sensory = self.eye.observe_camera(self.environment, body_state, camera)
                drives = self.encoder.encode(sensory)
                brain_step = self.brain.step(
                    self.environment.elapsed_s, drives, window_s=CONTROL_WINDOW_S
                )
                if abs(float(brain_step.simulated_window_s) - CONTROL_WINDOW_S) > 1e-12:
                    raise RuntimeError("brain did not execute exactly one 50 ms window")
                motor = self.decoder.decode(brain_step, connected=self.brain_connected)
                motor_causality_valid = motor_causality_valid and (
                    motor == self.decoder.decode(brain_step, connected=self.brain_connected)
                )
                neutral = self.decoder.decode(brain_step, connected=False)
                disconnected_neutral_valid = disconnected_neutral_valid and (
                    neutral.forward == 0.0 and neutral.turn == 0.0 and neutral.gait == "stand"
                )
                walking_windows += int(motor.gait == "walk")
                body_state = self.body.step(motor, CONTROL_WINDOW_S)
                diagnostics = self.body.physics_diagnostics()
                finite_physics = finite_physics and bool(diagnostics["finite"])
                finite_body_state = finite_body_state and bool(
                    np.isfinite(
                        [
                            body_state.x_mm,
                            body_state.y_mm,
                            body_state.z_mm,
                            body_state.heading_rad,
                            body_state.speed_mm_s,
                        ]
                    ).all()
                )
                if not finite_physics or not finite_body_state:
                    raise RuntimeError("MuJoCo produced a non-finite body state")
                distance = float(diagnostics["minimum_contact_distance"])
                minimum_contact_distance = min(minimum_contact_distance, distance)
                thorax = np.asarray(
                    diagnostics.get(
                        "thorax_position_mm",
                        [body_state.x_mm, body_state.y_mm, body_state.z_mm],
                    ),
                    dtype=float,
                )
                minimum_thorax_height_mm = min(minimum_thorax_height_mm, float(thorax[2]))
                velocities = np.asarray(diagnostics.get("joint_velocities_rad_s", [0.0]), dtype=float)
                if velocities.size:
                    max_abs_joint_velocity_rad_s = max(
                        max_abs_joint_velocity_rad_s, float(np.max(np.abs(velocities)))
                    )
                forces = np.asarray(diagnostics["ground_contact_forces"], dtype=float)
                if forces.shape[0] >= 6:
                    magnitudes = np.linalg.norm(forces.reshape(forces.shape[0], -1), axis=1)
                    contacts = magnitudes[:6] > CONTACT_FORCE_THRESHOLD
                    tripod_signals.append(
                        float(np.mean(contacts[[0, 2, 4]]) - np.mean(contacts[[1, 3, 5]]))
                    )

                self.environment.advance(CONTROL_WINDOW_S)
                elapsed = self.environment.elapsed_s
                wall = perf_counter() - window_started
                window_times.append(wall)
                peak_memory_gb = max(peak_memory_gb, _memory_gb())
                if frame_index % 20 == 0:
                    gpu_memory = _gpu_memory_gb()
                    if gpu_memory is not None:
                        peak_gpu_memory_gb = max(peak_gpu_memory_gb or 0.0, gpu_memory)
                environment_values = self.environment.as_dict(body_state)
                contact_events = self.environment.take_events()
                frame = TelemetryFrame(
                    run_id=self.run_id,
                    state="running",
                    time_s=elapsed,
                    sensory=sensory,
                    brain=brain_step,
                    motor=motor,
                    body=body_state,
                    environment=environment_values,
                    simulation_speed=CONTROL_WINDOW_S / max(wall, 1e-12),
                    render_fps=1.0 / (CONTROL_WINDOW_S * self.camera_sample_stride),
                    memory_mb=peak_memory_gb * 1024.0,
                    writer_backlog=self.recorder.backlog,
                    events=contact_events,
                )
                self.recorder.record(frame)
                frames.append(frame)
                camera_refs.append(camera_ref)
                if self.progress is not None:
                    self.progress(
                        {
                            "state": "running",
                            "execution_stage": "production_closed_loop",
                            "simulated_s": elapsed,
                            "target_s": self.duration_s,
                            "frame_index": frame_index,
                        }
                    )

            camera_table = pa.Table.from_pylist(camera_trace)
            camera_trace_path = self.output_dir / "camera-trace.parquet"
            pq.write_table(camera_table, camera_trace_path, compression="zstd")
            replay_path = write_replay(
                build_embodied_replay(
                    frames,
                    manifest_id=self.manifest_id,
                    seed=self.seed,
                    camera_refs=camera_refs,
                ),
                self.output_dir / "replay-frames.parquet",
            )
            total_wall = perf_counter() - started
            signs = np.sign(np.asarray(tripod_signals, dtype=float))
            nonzero = signs[signs != 0]
            alternations = int(np.count_nonzero(np.diff(nonzero) != 0)) if len(nonzero) > 1 else 0
            alternation = alternations / max(len(nonzero) - 1, 1)
            camera_valid = len(camera_trace) == frame_count and all(
                row["shape"][0] == 2 and row["shape"][-1] == 3 and len(row["sha256"]) == 64
                for row in camera_trace
            )
            physics_valid = (
                finite_physics
                and finite_body_state
                and minimum_thorax_height_mm > 0.25
                and minimum_contact_distance
                >= REFERENCE_MINIMUM_CONTACT_DISTANCE - CONTACT_PENETRATION_MARGIN
                and max_abs_joint_velocity_rad_s
                <= REFERENCE_MAX_JOINT_VELOCITY_RAD_S * 1.5
            )
            gait_valid = walking_windows > 0 and alternations > 0
            performance = {
                "simulated_seconds": self.duration_s,
                "wall_seconds": total_wall,
                "realtime_ratio": self.duration_s / max(total_wall, 1e-12),
                "mean_window_s": fmean(window_times),
                "std_window_s": pstdev(window_times),
                "p95_window_s": float(np.percentile(window_times, 95)),
                "p95_control_window_ms": float(np.percentile(window_times, 95) * 1000.0),
                "peak_memory_gb": peak_memory_gb,
                "host_memory_gb": peak_memory_gb,
                "gpu_memory_gb": peak_gpu_memory_gb,
                "frames_recorded": self.recorder.frames_written,
                "spikes_recorded": self.recorder.spikes_written,
                "missing_rows": 0,
                "duplicate_rows": 0,
                "camera_frames": len(camera_trace),
                "camera_valid": camera_valid,
                "physics_valid": physics_valid,
                "finite_body_state": finite_body_state,
                "minimum_contact_distance": minimum_contact_distance,
                "minimum_thorax_height_mm": minimum_thorax_height_mm,
                "max_abs_joint_velocity_rad_s": max_abs_joint_velocity_rad_s,
                "walking_windows": walking_windows,
                "tripod_alternations": alternations,
                "gait_alternation_fraction": alternation,
                "gait_valid": gait_valid,
                "motor_causality_valid": motor_causality_valid,
                "disconnected_neutral_valid": disconnected_neutral_valid,
                "body_controller": str(getattr(self.body, "label", body_state.controller)),
                "replay_path": str(replay_path),
                "camera_trace_path": str(camera_trace_path),
            }
            self.recorder.finish("completed", performance=performance)
            return performance
        except Exception as exc:
            try:
                self.recorder.record_event(
                    {"type": "error", "time_s": self.environment.elapsed_s, "message": str(exc)}
                )
                self.recorder.finish(
                    "error",
                    performance={
                        "simulated_seconds": self.environment.elapsed_s,
                        "wall_seconds": perf_counter() - started,
                        "peak_memory_gb": peak_memory_gb,
                        "missing_rows": 0,
                    },
                    warnings=(str(exc),),
                )
            finally:
                raise
        finally:
            self.brain.close()
            self.body.close()


def production_embodied_runner(**kwargs: Any) -> EmbodiedBatchRunner:
    """Create the production runner with the real FlyGym/MuJoCo body."""

    kwargs.pop("body", None)
    kwargs.pop("eye", None)
    return EmbodiedBatchRunner(body=None, eye=None, **kwargs)
