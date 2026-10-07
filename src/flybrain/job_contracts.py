from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .exact_recurrence import manifest_hash as recurrence_hash


JOB_SCHEMA_VERSION = "2.0"
JOB_STATES = frozenset(
    {
        "queued",
        "submitting",
        "starting",
        "running",
        "downloading",
        "validating",
        "completed",
        "error",
        "blocked",
    }
)
ACTIVE_JOB_STATES = frozenset(JOB_STATES - {"completed", "error", "blocked"})
TERMINAL_JOB_STATES = frozenset({"completed", "error", "blocked"})
REMOTE_BACKENDS = frozenset({"kaggle_genn", "persistent_genn"})
ENVIRONMENT_FIELDS = frozenset(
    {
        "temperature_c",
        "odor_type",
        "odor_x_mm",
        "odor_y_mm",
        "odor_radius_mm",
        "odor_intensity",
        "odor_diffusion",
        "odor_decay",
        "threat_size_deg",
        "threat_speed_mm_s",
        "threat_trajectory",
    }
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_hash(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_stimulus_events(
    events: Sequence[Mapping[str, Any]], duration_s: float
) -> tuple[dict[str, Any], ...]:
    normalized: list[dict[str, Any]] = []
    last_time = -1.0
    for index, event in enumerate(events):
        time_s = float(event.get("time_s", -1))
        patch = event.get("patch")
        if not 0.0 <= time_s < float(duration_s):
            raise ValueError(f"stimulus_events[{index}].time_s must be within the experiment")
        if time_s < last_time:
            raise ValueError("stimulus_events must be ordered by non-decreasing time_s")
        if not isinstance(patch, Mapping) or not patch:
            raise ValueError(f"stimulus_events[{index}].patch must not be empty")
        unknown = set(patch) - ENVIRONMENT_FIELDS
        if unknown:
            raise ValueError(f"stimulus_events[{index}] contains unsupported fields: {sorted(unknown)}")
        normalized.append({"time_s": time_s, "patch": dict(patch)})
        last_time = time_s
    return tuple(normalized)


def build_request_manifest(
    *,
    job_id: str,
    nonce: str,
    backend: str,
    mode: str,
    duration_s: int,
    seed: int,
    stimulus: Mapping[str, Any],
    stimulus_events: Sequence[Mapping[str, Any]],
    dataset_hashes: Mapping[str, str],
    code_version: str,
) -> dict[str, Any]:
    if backend not in REMOTE_BACKENDS:
        raise ValueError("remote backend must be kaggle_genn or persistent_genn")
    if mode not in {"neural", "embodied"}:
        raise ValueError("mode must be neural or embodied")
    if int(duration_s) not in {10, 60, 300}:
        raise ValueError("remote duration_s must be 10, 60, or 300")
    events = validate_stimulus_events(stimulus_events, duration_s)
    scientific = {
        "job_id": str(job_id),
        "nonce": str(nonce),
        "backend": backend,
        "mode": mode,
        "duration_s": int(duration_s),
        "seed": int(seed),
        "stimulus": dict(stimulus),
        "stimulus_events": list(events),
        "snapshot": "783",
        "graph": {"neurons": 138_639, "aggregated_directed_edges": 15_091_983},
        "dataset_hashes": dict(sorted(dataset_hashes.items())),
        "recurrence_hash": recurrence_hash(),
        "code_version": str(code_version),
    }
    return {
        "schema_version": JOB_SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "scientific": scientific,
        "request_hash": canonical_hash(scientific),
    }


def write_json_atomic(path: str | Path, value: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def read_job_manifest(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != JOB_SCHEMA_VERSION:
        raise ValueError("unsupported durable job manifest schema")
    if data.get("state") not in JOB_STATES:
        raise ValueError("durable job manifest has an invalid state")
    return data


def create_job_manifest(request: Mapping[str, Any]) -> dict[str, Any]:
    scientific = request.get("scientific", {})
    return {
        "schema_version": JOB_SCHEMA_VERSION,
        "job_id": scientific.get("job_id"),
        "backend": scientific.get("backend"),
        "mode": scientific.get("mode"),
        "state": "queued",
        "execution_stage": "queued",
        "progress": {"kind": "indeterminate", "simulated_s": 0.0, "target_s": scientific.get("duration_s")},
        "request": dict(request),
        "created_at_utc": request.get("created_at_utc", utc_now()),
        "updated_at_utc": utc_now(),
        "events": [{"state": "queued", "at_utc": utc_now()}],
    }


def update_job_manifest(path: str | Path, update: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path)
    manifest = read_job_manifest(path)
    state = str(update.get("state", manifest["state"]))
    if state not in JOB_STATES:
        raise ValueError(f"invalid job state: {state}")
    manifest.update(dict(update))
    manifest["state"] = state
    manifest["updated_at_utc"] = utc_now()
    events = list(manifest.get("events", []))
    previous = events[-1].get("state") if events else None
    if state != previous:
        events.append({"state": state, "at_utc": manifest["updated_at_utc"], "stage": manifest.get("execution_stage")})
    manifest["events"] = events[-64:]
    write_json_atomic(path, manifest)
    return manifest


_SECRET_PATTERN = re.compile(
    r"(?i)(token|password|secret|authorization|kaggle[_-]?(?:key|username))\s*[:=]\s*[^\s,;]+"
)


def safe_error_message(value: object, limit: int = 2_000) -> str:
    text = _SECRET_PATTERN.sub(r"\1=[redacted]", str(value))
    home = str(Path.home())
    if home:
        text = text.replace(home, "[user-home]")
    return text[:limit]

