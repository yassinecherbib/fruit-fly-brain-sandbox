from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import psutil

from .contracts import CapabilityReport, ExperimentConfig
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
    flight_populations = {}
    if (root / "config/populations_flight.json").is_file():
        flight_registry = EvidenceRegistry.load(root / "config/populations_flight.json")
        flight_populations = {key: value for key, value in flight_registry.populations.items() if key.startswith("descending_flight")}
    from .flight import verify_flight_assets
    flight_available = False
    flight_reason = "Run scripts/bootstrap_flight.py to install pinned body assets"
    if (root / "config/flight_body.json").is_file():
        try:
            verify_flight_assets(root)
            flight_available = (root / "config/circuits/circuit_flight_500.json.gz").is_file()
            flight_reason = "Airborne release assay; analytic wing motor proxy; sustained flight unqualified"
        except RuntimeError as exc:
            flight_reason = str(exc)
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
    kaggle = kaggle_availability(root)
    from .persistent_backend import availability as persistent_availability
    persistent = persistent_availability(root)
    warnings = []
    if not compiler["cython_compile_verified"]:
        warnings.append("Brian2 Cython acceleration is unavailable; NumPy — slow is the fallback.")
    if selected is None:
        warnings.append(
            "No circuit has passed the required five-minute full-loop benchmark; live mode is unavailable."
        )
    upgraded_selected = qualified_upgrade_circuit(root, ExperimentConfig())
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
            "persistent_genn": {
                **persistent,
                "label": "Persistent GPU PyGeNN — offline batch + replay",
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
            for key, value in (dict(registry.populations) | flight_populations).items()
        },
        selected_circuit=selected,
        benchmark_status=benchmark_status,
        warnings=tuple(warnings),
        runtime_policies={
            "scientific_unbounded": {"available": brian_available and mujoco_available and flygym_available,
                "flight": {"available": flight_available and brian_available and mujoco_available,
                           "reason": flight_reason, "circuits": ["fafb-v783-flight-500", "fafb-v783-complete"]},
                "qualified": False, "label": "Recorded science; simulation time; slower runs allowed",
                "circuits": [f"fafb-v783-{size}" for size in (500, 1000, 2000, 5000) if (root / "config/circuits" / f"circuit_{size}.json.gz").is_file()] +
                    (["fafb-v783-complete"] if (data_root / dataset["paths"]["model_ready"] / "circuit_complete_v783.npz").is_file() else [])},
            "interactive_realtime": {"available": upgraded_selected is not None, "selected_circuit": upgraded_selected,
                "reason": "Upgraded encoder, filter and background require a matching five-minute full-loop qualification"},
        },
    )


def qualified_circuit(root: str | Path) -> str | None:
    return _load_benchmarks(Path(root))[1]


def upgrade_code_hashes(root: str | Path) -> dict[str, str]:
    from .recording import file_sha256
    root = Path(root)
    return {name: file_sha256(root / "src/flybrain" / name) for name in
        ("adapters.py", "backends.py", "brain.py", "sensors.py", "runtime.py", "body.py", "flight.py", "recording.py", "contracts.py", "worker_lease.py")}


def qualified_upgrade_circuit(root: str | Path, config: ExperimentConfig) -> str | None:
    """Accept only evidence matching the upgraded model and actual code files."""
    from .adapters import SensoryEncoder, PopulationDecoder
    root = Path(root)
    path = root / "config/embodied_upgrade_qualification.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        if data.get("code_hashes") != upgrade_code_hashes(root):
            return None
        for row in data.get("results", []):
            if (row.get("circuit_version") == config.circuit_version and row.get("passed") is True
                and row.get("encoder_version") == SensoryEncoder.version and row.get("decoder_version") == PopulationDecoder.version
                and row.get("background_policy") == config.background_policy
                and float(row.get("background_rate_hz", -1)) == config.background_rate_hz
                and row.get("backend") == config.backend
                and float(row.get("motor_timescale_s", 0)) == config.motor_timescale_s
                and float(row.get("control_window_ms", 0)) == config.control_window_ms
                and float(row.get("duration_s", 0)) >= 300 and float(row.get("realtime_ratio", 0)) >= 1
                and float(row.get("peak_memory_gb", 12)) < 10 and row.get("lost_records") == 0
                and row.get("physics_valid") is True and row.get("camera_valid") is True
                and int(row.get("output_spikes", 0)) > 0):
                from .circuit import circuit_path
                from .recording import file_sha256
                circuit = circuit_path(root, config.circuit_version)
                if (circuit.is_file() and row.get("circuit_sha256") == file_sha256(circuit)
                    and row.get("population_registry_sha256") == file_sha256(root / "config/populations.json")):
                    return config.circuit_version
    except (ValueError, TypeError, OSError):
        return None
    return None
