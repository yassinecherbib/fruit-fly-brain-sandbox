from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "config" / "environment_manifest.json"
PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "brian2",
    "fastapi",
    "uvicorn",
    "websockets",
    "psutil",
    "mujoco",
    "flygym",
    "pygenn",
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(path: Path) -> str | None:
    git = path / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head if len(head) == 40 else None
        reference = head.removeprefix("ref: ")
        loose = git / reference
        if loose.exists():
            return loose.read_text(encoding="utf-8").strip()
        packed = git / "packed-refs"
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith(("#", "^")):
                commit, name = line.split(" ", 1)
                if name == reference:
                    return commit
    except (OSError, ValueError):
        return None
    return None


def _version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    candidates = ("GeNN", "pygenn") if name == "pygenn" else (name,)
    for candidate in candidates:
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    module = __import__(name)
    return str(getattr(module, "__version__", "installed-version-unknown"))


def _capture(command: list[str]) -> str | None:
    executable = shutil.which(command[0])
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, *command[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (result.stdout or result.stderr).strip()
    return text[:2_000] or None


def environment_record(name: str) -> dict[str, Any]:
    dataset_manifest = json.loads(
        (ROOT / "config" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    data_root = Path(dataset_manifest["data_root"])
    python_header = Path(sys.prefix) / "Include" / "Python.h"
    if not python_header.exists():
        python_header = Path(sys.base_prefix) / "Include" / "Python.h"
    return {
        "environment": name,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "python_base_prefix": sys.base_prefix,
        "python_header_sha256": _sha256(python_header),
        "packages": {package: _version(package) for package in PACKAGES},
        "sources": {
            "flygym_commit": _git_commit(data_root / "flygym" / "source"),
            "brain_model_commit": _git_commit(ROOT / "vendor" / "Drosophila_brain_model"),
        },
        "dataset_manifest_sha256": _sha256(ROOT / "config" / "dataset_manifest.json"),
        "toolchain": {
            "compiler": platform.python_compiler(),
            "nvidia_smi": _capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
            "nvcc": _capture(["nvcc", "--version"]),
        },
    }


def _validate_record(name: str, record: dict[str, Any]) -> None:
    failures: list[str] = []
    if name == "base" and record["python"] != "3.14.6":
        failures.append("base Python must be exactly 3.14.6")
    if name == "genn" and not str(record["python"]).startswith("3.12."):
        failures.append("PyGeNN Python must be 3.12.x")
    required = {
        "base": {"brian2": "2.10.1", "flygym": "2.1.0", "mujoco": "3.9.0"},
        "genn": {"brian2": "2.10.1", "pygenn": "5.4.0"},
    }[name]
    for package, expected in required.items():
        if record["packages"].get(package) != expected:
            failures.append(f"{package} must be {expected}")
    manifest = json.loads(
        (ROOT / "config" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    for source, key in (("flygym", "flygym_commit"), ("brain_model", "brain_model_commit")):
        if record["sources"].get(key) != manifest["sources"][source]["commit"]:
            failures.append(f"{source} source commit does not match dataset_manifest.json")
    if not record.get("python_header_sha256"):
        failures.append("matching Python development headers are unavailable")
    if not str(record["toolchain"].get("compiler", "")).startswith("MSC v."):
        failures.append("MSVC compiler identity is unavailable")
    if failures:
        raise RuntimeError("; ".join(failures))


def write_manifest(name: str) -> Path:
    data: dict[str, Any] = {"schema_version": "1.0", "environments": {}}
    if OUTPUT.exists():
        try:
            existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
            if isinstance(existing.get("environments"), dict):
                data["environments"].update(existing["environments"])
        except (OSError, ValueError):
            pass
    record = environment_record(name)
    _validate_record(name, record)
    data["environments"][name] = record
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(OUTPUT)
    return OUTPUT


def main() -> int:
    parser = argparse.ArgumentParser(description="Record the exact FAFB development environment")
    parser.add_argument("--environment", choices=("base", "genn"), required=True)
    args = parser.parse_args()
    path = write_manifest(args.environment)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
