from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import psutil

from .contracts import CapabilityReport
from .evidence import EvidenceRegistry
from .toolchain import ensure_msvc_environment


SOFT_MEMORY_GB = 10
HARD_MEMORY_GB = 12


def _compiler_report() -> dict[str, Any]:
    return ensure_msvc_environment()


def _load_benchmarks(root: Path) -> tuple[dict[str, Any], str | None, str]:
    path = root / "config" / "benchmarks.json"
    if not path.exists():
        return {"results": []}, None, "not-run"
    data = json.loads(path.read_text(encoding="utf-8"))
    qualified = [
        row
        for row in data.get("results", [])
        if row.get("passed")
        and float(row.get("duration_s", 0)) >= 300
        and float(row.get("realtime_ratio", 0)) >= 1
        and float(row.get("peak_memory_gb", HARD_MEMORY_GB + 1)) < SOFT_MEMORY_GB
        and int(row.get("lost_records", 1)) == 0
    ]
    qualified.sort(key=lambda row: int(str(row["circuit_version"]).rsplit("-", 1)[-1]))
    selected = qualified[-1]["circuit_version"] if qualified else None
    return data, selected, "qualified" if selected else "no-qualified-circuit"


def build_capability_report(root: str | Path) -> CapabilityReport:
    root = Path(root)
    dataset = json.loads((root / "config" / "dataset_manifest.json").read_text())
    registry = EvidenceRegistry.load(root / "config" / "populations.json")
    _, selected, benchmark_status = _load_benchmarks(root)
    memory = psutil.virtual_memory()
    data_root = Path(dataset["data_root"])
    drive = data_root.anchor or str(data_root)
    storage = psutil.disk_usage(drive)
    compiler = _compiler_report()
    brian_available = importlib.util.find_spec("brian2") is not None
    mujoco_available = importlib.util.find_spec("mujoco") is not None
    flygym_available = importlib.util.find_spec("flygym") is not None
    # This is an offline batch capability, not an accepted live neural
    # backend. Authentication is checked without reading/copying credentials.
    from .kaggle_backend import availability as kaggle_availability
    kaggle = kaggle_availability()
    warnings = []
    if not compiler["cython_compile_verified"]:
        warnings.append("Brian2 Cython acceleration is unavailable; NumPy — slow is the fallback.")
    if selected is None:
        warnings.append(
            "No circuit has passed the required five-minute full-loop benchmark; live mode is unavailable."
        )
    return CapabilityReport(
        snapshot="783",
        neural_backends={
            "numpy": {
                "available": brian_available,
                "verified": brian_available,
                "label": "NumPy — slow",
            },
            "cython": {
                "available": brian_available and compiler["cython_compile_verified"],
                "verified": compiler["cython_compile_verified"],
                "label": "Cython — compiled" if compiler["cython_compile_verified"] else "Cython — unavailable",
            },
            "cuda": {"available": False, "reason": "CPU-only laptop policy"},
            "kaggle_genn": {
                **kaggle,
                "label": "Kaggle PyGeNN — offline batch + replay only",
            },
        },
        compiler=compiler,
        mujoco={
            "available": mujoco_available and flygym_available,
            "cpu_only": True,
            "rendering": "FlyGym bilateral raw compound-eye RGB verified; MuJoCo CPU physics",
        },
        memory={
            "installed_gb": round(memory.total / 1024**3, 2),
            "available_gb": round(memory.available / 1024**3, 2),
            "soft_limit_gb": SOFT_MEMORY_GB,
            "hard_stop_gb": HARD_MEMORY_GB,
        },
        storage={
            "runs_root": str(data_root / dataset["paths"]["runs"]),
            "free_gb": round(storage.free / 1024**3, 2),
        },
        modalities={
            key: {
                "enabled": bool(value.get("coupling_enabled")),
                "neuron_count": len(value.get("neurons", [])),
                "neurons": [
                    {
                        "flywire_id": int(row["flywire_id"]),
                        "side": row.get("side", "unknown"),
                        "type": row.get("type"),
                    }
                    for row in value.get("neurons", [])
                ],
                "confidence": value.get("confidence"),
                "disabled_reason": value.get("disabled_reason"),
            }
            for key, value in registry.populations.items()
        },
        selected_circuit=selected,
        benchmark_status=benchmark_status,
        warnings=tuple(warnings),
    )


def qualified_circuit(root: str | Path) -> str | None:
    return _load_benchmarks(Path(root))[1]
