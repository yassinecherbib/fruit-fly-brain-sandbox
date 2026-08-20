from __future__ import annotations

import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any


def _has_io_header() -> bool:
    include = os.environ.get("INCLUDE", "")
    return any((Path(item) / "io.h").exists() for item in include.split(";") if item)


def _developer_scripts() -> tuple[Path, ...]:
    candidates: list[Path] = []
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.exists():
        result = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-format", "json"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if result.returncode == 0:
            try:
                installations = json.loads(result.stdout)
            except json.JSONDecodeError:
                installations = []
            for installation in installations:
                root = Path(installation.get("installationPath", ""))
                candidates.append(root / r"VC\Auxiliary\Build\vcvars64.bat")

    # Support the compact installation path used by this workstation, followed
    # by the normal Visual Studio installer locations.
    candidates.extend(
        [
            Path(r"C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
            Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
            Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        ]
    )
    return tuple(dict.fromkeys(path for path in candidates if path.exists()))


def _load_environment(script: Path) -> bool:
    result = subprocess.run(
        f'call "{script}" >nul && set',
        shell=True,
        executable=os.environ.get("COMSPEC", "cmd.exe"),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return False
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            os.environ[key] = value
    return bool(shutil.which("cl.exe") and _has_io_header())


@lru_cache(maxsize=1)
def ensure_msvc_environment() -> dict[str, Any]:
    """Load the installed x64 MSVC/Windows SDK environment when necessary."""

    loaded = False
    if not (shutil.which("cl.exe") and _has_io_header()):
        for script in _developer_scripts():
            if _load_environment(script):
                loaded = True
                break
    compiler = shutil.which("cl.exe")
    io_header = _has_io_header()
    verified = bool(compiler and io_header)
    return {
        "cl_exe": compiler,
        "io_h": io_header,
        "cython_compile_verified": verified,
        "environment_loaded": loaded,
        "status": "available" if verified else "not available",
    }
