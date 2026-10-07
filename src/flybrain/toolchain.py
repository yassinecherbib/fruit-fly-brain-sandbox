from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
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
    captured: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            if key.casefold() == "path":
                key = "PATH"
                if key in captured and "\\VC\\Tools\\" not in value:
                    continue
            elif key.casefold() == "include":
                key = "INCLUDE"
            captured[key] = value
    # Python can inherit both ``Path`` and ``PATH`` on Windows. MSBuild copies
    # the environment into a case-insensitive dictionary and aborts on that
    # duplicate, so canonicalise the variables supplied by vcvars first.
    for existing in tuple(os.environ):
        if existing.casefold() in {"path", "include"} and existing not in {"PATH", "INCLUDE"}:
            del os.environ[existing]
    os.environ.update(captured)
    return bool(shutil.which("cl.exe") and _has_io_header())


def _canonicalise_windows_environment() -> None:
    path_values = [value for key, value in os.environ.items() if key.casefold() == "path"]
    include_values = [value for key, value in os.environ.items() if key.casefold() == "include"]
    preferred_path = next((value for value in path_values if "\\VC\\Tools\\" in value), None)
    preferred_path = preferred_path or (path_values[-1] if path_values else "")
    preferred_include = next((value for value in include_values if "\\VC\\Tools\\" in value), None)
    preferred_include = preferred_include or (include_values[-1] if include_values else "")
    for existing in tuple(os.environ):
        if existing.casefold() in {"path", "include"}:
            del os.environ[existing]
    if preferred_path:
        os.environ["PATH"] = preferred_path
    if preferred_include:
        os.environ["INCLUDE"] = preferred_include


@lru_cache(maxsize=1)
def ensure_msvc_environment() -> dict[str, Any]:
    """Load the installed x64 MSVC/Windows SDK environment when necessary."""

    loaded = False
    if not (shutil.which("cl.exe") and _has_io_header()):
        for script in _developer_scripts():
            if _load_environment(script):
                loaded = True
                break
    _canonicalise_windows_environment()
    compiler = shutil.which("cl.exe")
    io_header = _has_io_header()
    verified = bool(compiler and io_header)
    if verified and os.environ.get("LIB"):
        # setuptools otherwise runs vcvarsall/vswhere again for every code
        # object, despite our already loaded and checked SDK environment.
        os.environ.setdefault("DISTUTILS_USE_SDK", "1")
    return {
        "cl_exe": compiler,
        "io_h": io_header,
        "cython_compile_verified": verified,
        "environment_loaded": loaded,
        "status": "available" if verified else "not available",
    }


def configure_brian2_cache(prefs: Any) -> Path:
    """Use a process-scoped Cython cache so a killed run cannot block restart."""

    cache = Path(tempfile.gettempdir()) / "flybrain-brian2-cache" / str(os.getpid())
    cache.mkdir(parents=True, exist_ok=True)
    prefs.codegen.runtime.cython.cache_dir = str(cache)
    return cache
