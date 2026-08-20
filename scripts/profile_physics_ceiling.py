from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.body import FlyGymVNCProxy  # noqa: E402
from flybrain.contracts import MotorCommand  # noqa: E402


def _summary(samples: list[float]) -> dict[str, float | list[float]]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "samples_s": samples,
        "mean_s": statistics.fmean(samples),
        "stddev_s": statistics.pstdev(samples),
        "median_s": statistics.median(samples),
        "p95_s": ordered[p95_index],
        "min_s": ordered[0],
        "max_s": ordered[-1],
    }


def _timed_wrapper(
    original: Callable[..., object], totals: dict[str, float], name: str
) -> Callable[..., object]:
    def wrapped(*args: object, **kwargs: object) -> object:
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            totals[name] += time.perf_counter() - started

    return wrapped


def profile(windows: int, warmup_windows: int) -> dict[str, object]:
    if windows < 1 or warmup_windows < 1:
        raise ValueError("windows and warmup-windows must be positive")

    command = MotorCommand(forward=0.5, turn=0.0, gait="walk")
    initialized = time.perf_counter()
    body = FlyGymVNCProxy(seed=7)
    initialization_s = time.perf_counter() - initialized
    try:
        for _ in range(warmup_windows):
            body.step(command, 0.05)

        uninstrumented: list[float] = []
        for _ in range(windows):
            started = time.perf_counter()
            body.step(command, 0.05)
            uninstrumented.append(time.perf_counter() - started)

        totals = {
            "observation": 0.0,
            "controller": 0.0,
            "apply_action": 0.0,
            "mujoco_step": 0.0,
        }
        original_observation_cls = body._observation_cls
        original_controller_step = body._controller.step
        original_apply = body._apply
        original_sim_step = body._sim.step

        class TimedObservation:
            from_sim = staticmethod(
                _timed_wrapper(
                    original_observation_cls.from_sim, totals, "observation"
                )
            )

        body._observation_cls = TimedObservation
        body._controller.step = _timed_wrapper(
            original_controller_step, totals, "controller"
        )
        body._apply = _timed_wrapper(original_apply, totals, "apply_action")
        body._sim.step = _timed_wrapper(original_sim_step, totals, "mujoco_step")

        instrumented: list[float] = []
        for _ in range(windows):
            started = time.perf_counter()
            body.step(command, 0.05)
            instrumented.append(time.perf_counter() - started)

        attributed_s = sum(totals.values())
        instrumented_s = sum(instrumented)
        python_or_wrapper_s = max(0.0, instrumented_s - attributed_s)
        mean_full_s = statistics.fmean(uninstrumented)
        mean_native_s = totals["mujoco_step"] / windows
        result = {
            "schema_version": "1.0",
            "physics_timestep_s": body.physics_timestep_s,
            "control_window_s": 0.05,
            "substeps_per_window": round(0.05 / body.physics_timestep_s),
            "initialization_s": initialization_s,
            "warmup_windows": warmup_windows,
            "measured_windows": windows,
            "uninstrumented_full_loop": _summary(uninstrumented),
            "instrumented_full_loop": _summary(instrumented),
            "component_mean_per_window_s": {
                name: value / windows for name, value in totals.items()
            },
            "unattributed_python_and_timing_overhead_mean_per_window_s": (
                python_or_wrapper_s / windows
            ),
            "native_mujoco_fraction_of_uninstrumented_full_loop": (
                mean_native_s / mean_full_s
            ),
            "theoretical_best_ratio_if_only_python_side_were_free": (
                0.05 / mean_native_s
            ),
            "observed_full_loop_ratio": 0.05 / mean_full_s,
            "notes": [
                "Component wrappers are diagnostic and add timing overhead.",
                "The native fraction uses mj_step measured inside the real controlled loop.",
                "The theoretical ratio is a ceiling, not an expected compiled-controller result.",
            ],
        }
    finally:
        body.close()

    native_body = FlyGymVNCProxy(seed=7)
    try:
        native_body.step(command, 0.05)
        data = native_body._sim.mj_data
        state_arrays = {
            name: getattr(data, name).copy()
            for name in (
                "qpos",
                "qvel",
                "act",
                "ctrl",
                "qacc_warmstart",
                "mocap_pos",
                "mocap_quat",
                "userdata",
                "plugin_state",
            )
            if hasattr(data, name)
        }
        state_time = float(data.time)
        native_only: list[float] = []
        for _ in range(windows):
            data.time = state_time
            for name, values in state_arrays.items():
                getattr(data, name)[:] = values
            native_body._mj.mj_forward(native_body._sim.mj_model, data)
            started = time.perf_counter()
            for _ in range(result["substeps_per_window"]):
                native_body._sim.step()
            native_only.append(time.perf_counter() - started)
        direct_native_mean_s = statistics.fmean(native_only)
        result["restored_state_native_mujoco_only"] = _summary(native_only)
        result["restored_state_native_ceiling_ratio"] = (
            0.05 / direct_native_mean_s
        )
        return result
    finally:
        native_body.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--warmup-windows", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(profile(args.windows, args.warmup_windows), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
