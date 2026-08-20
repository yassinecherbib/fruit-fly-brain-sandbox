from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.body import FlyGymVNCProxy  # noqa: E402
from flybrain.contracts import MotorCommand  # noqa: E402


OFFICIAL_REFERENCE_S = 0.0001
PREVIOUS_APP_S = 0.0005


def _rmse(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - expected) ** 2)))


def _run(timestep_s: float, duration_s: float, sample_s: float, seed: int) -> dict[str, object]:
    body = FlyGymVNCProxy(
        seed=seed,
        physics_timestep_s=timestep_s,
        allow_experimental_physics_timestep=True,
    )
    command = MotorCommand(forward=0.8, turn=0.0, gait="walk")
    samples = max(1, round(duration_s / sample_s))
    diagnostics: list[dict[str, object]] = []
    started = time.perf_counter()
    try:
        for _ in range(samples):
            body.step(command, sample_s)
            diagnostics.append(body.physics_diagnostics())
    finally:
        wall_s = time.perf_counter() - started
        body.close()

    thorax = np.stack([row["thorax_position_mm"] for row in diagnostics])
    quaternion = np.stack([row["thorax_quaternion"] for row in diagnostics])
    tarsus = np.stack([row["tarsus_positions_mm"] for row in diagnostics])
    joints = np.stack([row["joint_angles_rad"] for row in diagnostics])
    velocities = np.stack([row["joint_velocities_rad_s"] for row in diagnostics])
    forces = np.stack([row["ground_contact_forces"] for row in diagnostics])
    force_norm = np.linalg.norm(forces, axis=2)
    contact_distances = np.asarray(
        [row["minimum_contact_distance"] for row in diagnostics], dtype=float
    )
    finite = all(bool(row["finite"]) for row in diagnostics)
    return {
        "timestep_s": timestep_s,
        "duration_s": duration_s,
        "sample_s": sample_s,
        "wall_s": wall_s,
        "realtime_ratio": duration_s / max(wall_s, 1e-12),
        "finite": finite,
        "thorax": thorax,
        "quaternion": quaternion,
        "tarsus": tarsus,
        "joints": joints,
        "velocities": velocities,
        "force_norm": force_norm,
        "minimum_contact_distance": float(np.min(contact_distances)),
        "max_abs_joint_velocity_rad_s": float(np.max(np.abs(velocities))),
        "forward_distance_mm": float(thorax[-1, 0] - thorax[0, 0]),
    }


def _add_contact_metrics(run: dict[str, object], threshold: float) -> None:
    contacts = np.asarray(run["force_norm"]) > threshold
    tripod_a = contacts[:, [0, 2, 4]].mean(axis=1)
    tripod_b = contacts[:, [1, 3, 5]].mean(axis=1)
    tripod_signal = tripod_a - tripod_b
    signs = np.sign(tripod_signal)
    nonzero = signs[signs != 0]
    alternations = int(np.count_nonzero(np.diff(nonzero) != 0)) if len(nonzero) > 1 else 0
    run["contacts"] = contacts
    run["contact_duty_cycle"] = contacts.mean(axis=0)
    run["tripod_alternations"] = alternations
    run["tripod_signal_std"] = float(np.std(tripod_signal))


def _evaluate(candidate: dict[str, object], baseline: dict[str, object]) -> dict[str, object]:
    thorax = np.asarray(candidate["thorax"])
    baseline_thorax = np.asarray(baseline["thorax"])
    tarsus = np.asarray(candidate["tarsus"])
    baseline_tarsus = np.asarray(baseline["tarsus"])
    joints = np.asarray(candidate["joints"])
    baseline_joints = np.asarray(baseline["joints"])
    duty = np.asarray(candidate["contact_duty_cycle"])
    baseline_duty = np.asarray(baseline["contact_duty_cycle"])
    distance = float(candidate["forward_distance_mm"])
    baseline_distance = float(baseline["forward_distance_mm"])
    distance_relative_error = abs(distance - baseline_distance) / max(
        abs(baseline_distance), 0.1
    )
    metrics = {
        "thorax_trajectory_rmse_mm": _rmse(thorax, baseline_thorax),
        "tarsus_trajectory_rmse_mm": _rmse(tarsus, baseline_tarsus),
        "joint_trajectory_rmse_rad": _rmse(joints, baseline_joints),
        "contact_duty_cycle_max_error": float(np.max(np.abs(duty - baseline_duty))),
        "forward_distance_relative_error": distance_relative_error,
        "tripod_alternation_relative_error": abs(
            int(candidate["tripod_alternations"]) - int(baseline["tripod_alternations"])
        )
        / max(int(baseline["tripod_alternations"]), 1),
        "minimum_thorax_height_mm": float(np.min(thorax[:, 2])),
        "minimum_tarsus_height_mm": float(np.min(tarsus[:, :, 2])),
        "minimum_contact_distance": float(candidate["minimum_contact_distance"]),
        "max_abs_joint_velocity_rad_s": float(candidate["max_abs_joint_velocity_rad_s"]),
    }
    gates = {
        "finite_state": bool(candidate["finite"]),
        "thorax_above_ground": metrics["minimum_thorax_height_mm"] > 0.25,
        "no_excess_contact_penetration": metrics["minimum_contact_distance"]
        >= float(baseline["minimum_contact_distance"]) - 0.02,
        "thorax_trajectory_close": metrics["thorax_trajectory_rmse_mm"] <= 0.25,
        "tarsus_trajectory_close": metrics["tarsus_trajectory_rmse_mm"] <= 0.35,
        "joint_trajectory_close": metrics["joint_trajectory_rmse_rad"] <= 0.25,
        "contact_duty_close": metrics["contact_duty_cycle_max_error"] <= 0.20,
        "forward_progress_close": metrics["forward_distance_relative_error"] <= 0.25,
        "tripod_alternation_close": metrics["tripod_alternation_relative_error"] <= 0.35,
        "bounded_joint_velocity": metrics["max_abs_joint_velocity_rad_s"]
        <= max(float(baseline["max_abs_joint_velocity_rad_s"]) * 1.5, 1.0),
    }
    return {"metrics": metrics, "gates": gates, "passed": all(gates.values())}


def _json_summary(run: dict[str, object]) -> dict[str, object]:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in run.items()
        if key
        not in {
            "thorax",
            "quaternion",
            "tarsus",
            "joints",
            "velocities",
            "force_norm",
            "contacts",
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--sample-ms", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=783)
    parser.add_argument(
        "--timesteps-ms",
        nargs="+",
        type=float,
        default=(0.1, 0.25, 0.5, 0.75, 1.0, 2.0),
    )
    args = parser.parse_args()
    timesteps_s = [value / 1000.0 for value in args.timesteps_ms]
    if not math.isclose(timesteps_s[0], OFFICIAL_REFERENCE_S):
        raise ValueError("the first timestep must be FlyGym's official 0.1 ms reference")
    runs = [
        _run(value, args.duration, args.sample_ms / 1000.0, args.seed)
        for value in timesteps_s
    ]
    baseline = runs[0]
    contact_force_threshold = max(
        float(np.percentile(np.asarray(baseline["force_norm"]), 65)) * 0.1,
        1e-8,
    )
    for run in runs:
        _add_contact_metrics(run, contact_force_threshold)
    results = []
    for run in runs:
        row = _json_summary(run)
        row["reference"] = math.isclose(float(run["timestep_s"]), OFFICIAL_REFERENCE_S)
        row["previous_app_setting"] = math.isclose(
            float(run["timestep_s"]), PREVIOUS_APP_S
        )
        row["validation"] = (
            {"passed": True, "gates": {"official_reference": True}, "metrics": {}}
            if row["reference"]
            else _evaluate(run, baseline)
        )
        results.append(row)
    passing = [
        row for row in results if row["validation"]["passed"] and not row["reference"]
    ]
    recommended = min(
        (float(row["timestep_s"]) for row in passing),
        default=OFFICIAL_REFERENCE_S,
    )
    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "official_reference_timestep_s": OFFICIAL_REFERENCE_S,
        "previous_app_timestep_s": PREVIOUS_APP_S,
        "production_timestep_s": OFFICIAL_REFERENCE_S,
        "shared_contact_force_threshold": contact_force_threshold,
        "policy": "A relaxed timestep must pass every finite-state, contact, gait, trajectory, and velocity gate against FlyGym's official 0.1 ms reference.",
        "recommended_timestep_s": recommended,
        "results": results,
    }
    output = ROOT / "config" / "physics_timestep_benchmark.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
