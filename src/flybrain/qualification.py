from __future__ import annotations

from typing import Any, Mapping, Sequence


REALTIME_RATIO_MIN = 1.0
P95_WINDOW_MS_MAX = 50.0
HOST_MEMORY_GB_MAX = 10.0
GPU_MEMORY_GB_MAX = 14.0


def _number(value: object, default: float) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def classify_embodied_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Classify three five-minute embodied results without weakening a gate."""
    failures: list[str] = []
    if len(runs) != 3:
        failures.append("exactly three qualification seeds are required")
    real_time = True
    seen_seeds: set[int] = set()
    for index, run in enumerate(runs):
        prefix = f"run[{index}]"
        seed = int(run.get("seed", -1))
        if seed in seen_seeds:
            failures.append(f"{prefix} repeats seed {seed}")
        seen_seeds.add(seed)
        if _number(run.get("simulated_seconds"), 0.0) < 300.0:
            failures.append(f"{prefix} is shorter than 300 simulated seconds")
        if int(run.get("lost_records", 1)) != 0 or int(run.get("duplicate_records", 1)) != 0:
            failures.append(f"{prefix} did not record every row exactly once")
        for gate in (
            "hashes_valid",
            "output_reproducible",
            "camera_valid",
            "physics_valid",
            "gait_valid",
            "motor_causality_valid",
            "disconnected_neutral_valid",
        ):
            if run.get(gate) is not True:
                failures.append(f"{prefix} failed {gate}")
        if _number(run.get("host_memory_gb"), float("inf")) >= HOST_MEMORY_GB_MAX:
            failures.append(f"{prefix} exceeded the host memory limit")
        if _number(run.get("gpu_memory_gb"), float("inf")) >= GPU_MEMORY_GB_MAX:
            failures.append(f"{prefix} exceeded the GPU memory limit")
        if _number(run.get("realtime_ratio"), 0.0) < REALTIME_RATIO_MIN:
            real_time = False
        if _number(run.get("p95_control_window_ms"), float("inf")) > P95_WINDOW_MS_MAX:
            real_time = False
    if failures:
        classification = "blocked"
    elif real_time:
        classification = "qualified_embodied_realtime"
    else:
        classification = "qualified_embodied_batch_replay"
    return {
        "schema_version": "1.0",
        "result": "pass" if not failures else "fail",
        "classification": classification,
        "qualified": not failures,
        "live_enabled": classification == "qualified_embodied_realtime",
        "failures": failures,
        "seed_count": len(seen_seeds),
    }
