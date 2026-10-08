from __future__ import annotations

from typing import Any, Mapping, Sequence
from pathlib import Path
import json
from hashlib import sha256


def embodied_model_identity(root: str | Path, *, populations_path: str | Path | None = None,
                            encoder_version: str | None = None, decoder_version: str | None = None,
                            background_policy: str = "exclude_outputs", motor_timescale_s: float | None = .15) -> dict:
    """Identity of the sensory, neural, decoder and native body implementation."""
    from .adapters import SensoryEncoder, PopulationDecoder
    from .job_contracts import canonical_hash
    root = Path(root)
    files = ("adapters.py", "backends.py", "brain.py", "genn_brain.py", "exact_recurrence.py",
             "sensors.py", "body.py", "embodied.py", "contracts.py", "recording.py", "qualification.py")
    def source_hash(path: Path) -> str:
        # Python treats source CRLF and LF identically. Git checkouts on the
        # Windows app and Linux GPU worker must share a scientific identity.
        return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    registry_path = Path(populations_path) if populations_path else root / "config/populations.json"
    return {"encoder_version": encoder_version or SensoryEncoder.version,
            "decoder_version": decoder_version or PopulationDecoder.version,
            "population_registry_hash": canonical_hash(json.loads(registry_path.read_text(encoding="utf-8"))),
            "source_normalization": "CRLF to LF; registry canonical JSON",
            "code_hashes": {name: source_hash(root / "src/flybrain" / name) for name in files},
            "runner_sha256": source_hash(root / "scripts/run_embodied_batch.py"),
            "background_policy": background_policy, "background_rate_hz": 2.0,
            "motor_timescale_s": motor_timescale_s}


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
