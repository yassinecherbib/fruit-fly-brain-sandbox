"""Explicit causal controls; none is evidence of behavioral computation by itself."""
from __future__ import annotations

from dataclasses import replace
from math import hypot
from pathlib import Path
from statistics import fmean, pstdev
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np
import psutil

from .adapters import PopulationDecoder, SensoryEncoder
from .backends import population_output
from .circuit import CircuitDefinition
from .contracts import BrainStep, MotorCommand, StimulusSettings, TelemetryFrame
from .sensors import CompoundEyeSensor, EnvironmentState


CONDITIONS = ("intact", "no_input", "sensory_lesion", "output_lesion", "pathway_lesion", "shuffled", "replay", "trivial")


def degree_preserving_shuffle(circuit: CircuitDefinition, *, seed: int, swaps: int | None = None) -> CircuitDefinition:
    """Directed double-edge swaps retain each source's signed weighted edges."""
    pre = np.asarray(circuit.pre_indices)
    post = np.asarray(circuit.post_indices).copy()
    count = len(pre)
    target = count * 5 if swaps is None else int(swaps)
    if count < 2 or target <= 0:
        raise ValueError("shuffle requires at least two edges and positive swaps")
    pairs = set(zip(map(int, pre), map(int, post)))
    if len(pairs) != count:
        raise ValueError("shuffle requires unique directed edges")
    rng = np.random.default_rng(seed)
    completed = 0
    attempts = 0
    original = post.copy()
    while completed < target and attempts < max(100, target * 30):
        attempts += 1
        i, j = rng.integers(0, count, size=2)
        a, b, c, d = int(pre[i]), int(post[i]), int(pre[j]), int(post[j])
        if i == j or a == c or b == d or a == d or c == b:
            continue
        if (a, d) in pairs or (c, b) in pairs:
            continue
        pairs.remove((a, b))
        pairs.remove((c, d))
        pairs.update(((a, d), (c, b)))
        post[i], post[j] = d, b
        completed += 1
    if completed == 0 or np.array_equal(post, original):
        raise ValueError("no nontrivial degree-preserving shuffle achieved")
    return replace(circuit, version=f"{circuit.version}-shuffle-{seed}", post_indices=tuple(map(int, post)),
        metadata={**circuit.metadata, "shuffle": {"seed": seed, "requested_swaps": target, "completed_swaps": completed, "attempts": attempts,
            "preserves": "directed degree and source edge sign/count/type; weighted incoming strength is not preserved"}})


def trial_seeds(trials: int = 30, *, seed: int = 0) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if trials <= 0 or seed < 0:
        raise ValueError("trials must be positive and seed non-negative")
    return tuple(range(seed, seed + 10)), tuple(range(seed + 10, seed + 10 + trials))


def summarize_trials(rows: Sequence[Mapping]) -> dict:
    if not rows:
        raise ValueError("no trials")
    distances = [float(row["distance_mm"]) for row in rows]
    return {"trials": len(rows), "success_fraction": fmean(float(row["success"]) for row in rows),
            "mean_distance_mm": fmean(distances), "std_distance_mm": pstdev(distances),
            "median_distance_mm": float(np.median(distances)), "distance_mm": distances}


class ReplayBrain:
    model = "replayed-neural-output-control"

    def __init__(self, steps: Sequence[BrainStep]):
        self.steps = tuple(steps)
        self.reset(0)

    @property
    def initial_state(self):
        return {"model": self.model, "source_frames": len(self.steps), "sensory_input_used": False}

    def reset(self, seed: int) -> None:
        self.position = 0
        self._lesions = set()
        self._latest = BrainStep(0)

    def step(self, time_s: float, drives_hz: Mapping[int, float], *, window_s: float = .05) -> BrainStep:
        if self.position >= len(self.steps):
            raise ValueError("neural replay exhausted")
        step = self.steps[self.position]
        if abs(step.time_s - time_s - window_s) > 1e-9 or abs(step.simulated_window_s - window_s) > 1e-9:
            raise ValueError("replay window or simulation time differs from source")
        self.position += 1
        self._latest = replace(step, backend=self.model, rates_hz={value: 0 if value in self._lesions else rate for value, rate in step.rates_hz.items()},
            spikes=tuple(spike for spike in step.spikes if spike.neuron_id not in self._lesions))
        return self._latest

    def lesion(self, ids: Sequence[int]) -> None:
        self._lesions.update(map(int, ids))

    def population_activity(self, population: Sequence[int]) -> float:
        return fmean(self._latest.rates_hz.get(value, 0) for value in population) if population else 0

    def close(self) -> None:
        self.position = len(self.steps)


def run_control_episode(*, brain, body, registry, recorder, condition: str, duration_s: float,
                        stimulus: StimulusSettings, success_distance_mm: float = 1, window_s: float = .05,
                        pathway_ids: Sequence[int] = ()) -> tuple[dict, tuple[BrainStep, ...]]:
    """Own and close all episode resources, including setup and failure paths."""
    try:
        return _run_control_episode(brain=brain, body=body, registry=registry, recorder=recorder,
            condition=condition, duration_s=duration_s, stimulus=stimulus,
            success_distance_mm=success_distance_mm, window_s=window_s, pathway_ids=pathway_ids)
    except Exception as exc:
        if not recorder._closed:
            recorder.finish("error", performance={"frames_recorded": recorder.frames_written}, warnings=(str(exc),))
        raise
    finally:
        try:
            brain.close()
        finally:
            body.close()


def _run_control_episode(*, brain, body, registry, recorder, condition: str, duration_s: float,
                        stimulus: StimulusSettings, success_distance_mm: float = 1, window_s: float = .05,
                        pathway_ids: Sequence[int] = ()) -> tuple[dict, tuple[BrainStep, ...]]:
    """All controls use the same injected physical body factory and recording path.

    Production callers supply FlyGymVNCProxy; tests may explicitly use a test
    body. Forward displacement is only a fixed locomotion criterion, not a
    claim of target-directed behavior. Replay retains output population traces.
    """
    if condition not in CONDITIONS or duration_s <= 0 or window_s <= 0 or success_distance_mm < 0:
        raise ValueError("invalid episode configuration")
    windows = round(duration_s / window_s)
    if windows <= 0 or abs(windows * window_s - duration_s) > 1e-9:
        raise ValueError("duration must be an integer number of control windows")
    sensory_ids = tuple(value for name, ids in registry.population_ids.items() if not name.startswith(("descending", "motor")) for value in ids)
    output_ids = tuple(value for name, ids in registry.population_ids.items() if name.startswith(("descending", "motor")) for value in ids)
    if condition == "pathway_lesion" and not pathway_ids:
        raise ValueError("pathway lesion requires explicit neuron IDs")
    lesions = sensory_ids if condition == "sensory_lesion" else output_ids if condition == "output_lesion" else tuple(pathway_ids) if condition == "pathway_lesion" else ()
    eye = CompoundEyeSensor(baseline_first_camera=True)
    encoder = SensoryEncoder(registry.population_ids, registry.sides)
    decoder = PopulationDecoder(registry.population_ids, registry.sides)
    environment = EnvironmentState(stimulus)
    state = body.telemetry()
    if hasattr(body, "physics_timestep_s") and abs(body.physics_timestep_s - .0001) > 1e-12:
        raise ValueError("scientific controls require the 0.1 ms reference physics timestep")
    origin = state
    replay = []
    output_spikes = 0
    started = perf_counter()
    peak_memory_gb = 0.0
    finite_physics = True
    minimum_contact_distance = 0.0
    try:
        if lesions:
            brain.lesion(lesions)
        for index in range(windows):
            process = psutil.Process()
            memory = process.memory_info().rss
            parent = process.parent()
            if parent:
                memory += parent.memory_info().rss
            memory_gb = memory / 1024**3
            peak_memory_gb = max(peak_memory_gb, memory_gb)
            if memory_gb >= 10:
                raise MemoryError("causal experiment reached combined-process 10 GB soft limit")
            x, y = environment.threat_position(state)
            camera = body.capture_compound_eye(x, y, stimulus.threat_size_deg)
            observation = eye.observe_camera(environment, state, camera)
            drives = {} if condition in {"no_input", "trivial"} else encoder.encode(observation)
            step = BrainStep((index+1)*window_s, backend="trivial-control-no-brain", simulated_window_s=window_s) if condition == "trivial" else brain.step(environment.elapsed_s, drives, window_s=window_s)
            output = population_output(step, registry.population_ids)
            motor = MotorCommand(forward=.2, gait="walk", decoder_version="explicit-constant-control-v1") if condition == "trivial" else decoder.decode(output, silenced_ids=lesions)
            state = body.step(motor, window_s)
            if hasattr(body, "physics_diagnostics"):
                diagnostics = body.physics_diagnostics()
                finite_physics = finite_physics and bool(diagnostics["finite"])
                minimum_contact_distance = min(minimum_contact_distance, float(diagnostics["minimum_contact_distance"]))
                if not finite_physics:
                    raise RuntimeError("MuJoCo produced non-finite physics")
            if not np.isfinite([state.x_mm, state.y_mm, state.z_mm, state.heading_rad, state.speed_mm_s]).all():
                raise RuntimeError("body produced non-finite telemetry")
            environment.advance(window_s)
            output_spikes += sum(spike.neuron_id in output_ids for spike in step.spikes)
            if condition == "intact":
                replay.append(replace(step, neuron_ids=output_ids, rates_hz={value: step.rates_hz.get(value, 0) for value in output_ids},
                    spikes=tuple(spike for spike in step.spikes if spike.neuron_id in output_ids), region_proxy_activity={}))
            recorder.record(TelemetryFrame(recorder.run_id, "running", environment.elapsed_s, observation, step, motor, state,
                environment.as_dict(state), environment.elapsed_s / max(perf_counter()-started, 1e-9), 0,
                memory_gb * 1024, recorder.backlog))
        distance = hypot(state.x_mm-origin.x_mm, state.y_mm-origin.y_mm)
        metrics = {"condition": condition, "distance_mm": distance, "success": distance >= success_distance_mm,
            "success_distance_mm": success_distance_mm, "output_spikes": output_spikes, "simulated_seconds": duration_s,
            "wall_seconds": perf_counter()-started, "peak_memory_gb": peak_memory_gb,
            "body_controller": state.controller, "encoder_version": encoder.version, "decoder_version": decoder.version,
            "motor_timescale_s": decoder.timescale_s, "frames_recorded": windows, "production_qualified": False}
        metrics.update(finite_physics=finite_physics, minimum_contact_distance=minimum_contact_distance)
        recorder.finish("completed", performance=metrics)
        return metrics, tuple(replay)
    except Exception as exc:
        recorder.finish("error", performance={"simulated_seconds": environment.elapsed_s, "wall_seconds": perf_counter()-started}, warnings=(str(exc),))
        raise
