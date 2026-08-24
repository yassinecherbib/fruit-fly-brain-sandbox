from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


UPSTREAM_REPOSITORY = "https://github.com/eonsystemspbc/fly-brain.git"
UPSTREAM_COMMIT = "680b7b3d8d1134bf3cbd289b892cf5d37f097d34"
PYGENN_ARCHIVE = "https://github.com/genn-team/genn/archive/refs/tags/5.4.0.zip"
NEURON_COUNT = 138_639
EDGE_COUNT = 15_091_983
ANATOMICAL_CONTACT_COUNT = 54_492_922
SIMULATED_SECONDS_PER_SCIENTIFIC_RUN = 300.0
SCIENTIFIC_RUNS_PER_WEEK = 3
SAFE_SESSION_HOURS = 10.0
SAFE_WEEKLY_GPU_HOURS = 24.0
SAFE_SPIKE_STORAGE_GIB = 16.0
FILES = {
    "data/2025_Completeness_783.csv": (
        "52b0ac6094cd32c546f8d4c341e094376f48f4e791f8db9b166de5dff8199ea4"
    ),
    "data/2025_Connectivity_783.parquet": (
        "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"
    ),
}


def run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    print(f"\n$ {' '.join(command)}", flush=True)
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=check,
        text=True,
    )


def capture(command: list[str]) -> str:
    try:
        return subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ).stdout.strip()
    except OSError as exc:
        return f"unavailable: {exc}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_cuda_path() -> Path:
    """Expose Kaggle's CUDA toolkit to GeNN's source build.

    GeNN 5.4 only builds its ``cuda_backend`` extension when ``CUDA_PATH``
    points at a real toolkit directory. Kaggle puts ``nvcc`` on ``PATH`` but
    does not currently export ``CUDA_PATH``, which otherwise produces a
    CPU-only PyGeNN wheel and a later ``KeyError: 'cuda'``.
    """

    configured = os.environ.get("CUDA_PATH")
    if configured and Path(configured).is_dir():
        cuda_path = Path(configured)
    else:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("nvcc is unavailable; a CUDA Kaggle runtime is required")
        cuda_path = Path(nvcc).resolve().parent.parent
        os.environ["CUDA_PATH"] = str(cuda_path)
    if not (cuda_path / "include").is_dir() or not (cuda_path / "lib64").is_dir():
        raise RuntimeError(f"CUDA_PATH does not contain a complete toolkit: {cuda_path}")
    configure_cuda_linker()
    print(f"Configured CUDA_PATH={cuda_path}", flush=True)
    return cuda_path


def configure_cuda_linker() -> Path:
    """Make Kaggle's CUDA driver discoverable by GeNN's wheel linker.

    Kaggle currently provides the runtime driver as ``libcuda.so.1`` but not
    the unversioned ``libcuda.so`` development symlink requested by GeNN 5.4's
    ``-lcuda`` link flag. Create that name in a user-owned directory and add it
    to GCC's library search path. The link targets the real driver library, not
    a copied binary or a system-directory modification.
    """

    driver_library: Path | None = None
    for candidate in (
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
        Path("/usr/lib64/nvidia/libcuda.so.1"),
        Path("/usr/local/nvidia/lib64/libcuda.so.1"),
    ):
        if candidate.exists():
            driver_library = candidate.resolve()
            break
    if driver_library is None:
        ldconfig = capture(["ldconfig", "-p"])
        match = re.search(r"libcuda\.so\.1[^=]*=>\s*(\S+)", ldconfig)
        if match:
            candidate = Path(match.group(1))
            if candidate.exists():
                driver_library = candidate.resolve()
    if driver_library is None:
        raise RuntimeError("CUDA driver library libcuda.so.1 is unavailable")

    link_dir = Path("/kaggle/working/.cuda-link")
    link_dir.mkdir(parents=True, exist_ok=True)
    linker_name = link_dir / "libcuda.so"
    if linker_name.is_symlink() or linker_name.exists():
        if linker_name.resolve() != driver_library:
            linker_name.unlink()
    if not linker_name.exists():
        linker_name.symlink_to(driver_library)

    existing = os.environ.get("LIBRARY_PATH", "")
    entries = [entry for entry in existing.split(os.pathsep) if entry]
    if str(link_dir) not in entries:
        os.environ["LIBRARY_PATH"] = os.pathsep.join([str(link_dir), *entries])
    print(
        f"Configured CUDA linker shim {linker_name} -> {driver_library}",
        flush=True,
    )
    return linker_name


def install_pygenn() -> None:
    configure_cuda_path()
    try:
        from pygenn.genn_model import backend_modules

        if "cuda" in backend_modules:
            return
    except ImportError:
        pass
    # A cached wheel may have been built before CUDA_PATH was set. Force a
    # clean source rebuild so the cuda_backend extension is included.
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--verbose",
            "--no-cache-dir",
            "--force-reinstall",
            "--no-deps",
            PYGENN_ARCHIVE,
        ]
    )
    run(
        [
            sys.executable,
            "-c",
            (
                "from pygenn.genn_model import backend_modules; "
                "assert 'cuda' in backend_modules, "
                "f'PyGeNN CUDA backend missing: {tuple(backend_modules)}'; "
                "print('PyGeNN backends:', tuple(backend_modules))"
            ),
        ]
    )


def prepare_upstream(workdir: Path) -> Path:
    repo = workdir / "upstream-fly-brain"
    if not repo.exists():
        run(["git", "clone", "--no-checkout", UPSTREAM_REPOSITORY, str(repo)])
    run(["git", "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], cwd=repo)
    run(["git", "checkout", "--detach", UPSTREAM_COMMIT], cwd=repo)
    actual_commit = capture(["git", "-C", str(repo), "rev-parse", "HEAD"])
    if actual_commit != UPSTREAM_COMMIT:
        raise RuntimeError(
            f"upstream commit mismatch: expected {UPSTREAM_COMMIT}, got {actual_commit}"
        )

    for relative, expected_hash in FILES.items():
        destination = repo / relative
        actual_hash = sha256(destination) if destination.exists() else ""
        if actual_hash != expected_hash:
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = (
                "https://raw.githubusercontent.com/eonsystemspbc/fly-brain/"
                f"{UPSTREAM_COMMIT}/{relative}"
            )
            print(f"Downloading verified model artifact: {relative}", flush=True)
            urllib.request.urlretrieve(url, destination)
            actual_hash = sha256(destination)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"model artifact hash mismatch for {relative}: {actual_hash}"
            )
    return repo


def load_rows(repo: Path, run_label: str) -> list[dict[str, str]]:
    path = repo / "data" / "benchmark-results.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("framework") == "GeNN (GPU)"
            and row.get("n_run") == "1"
            and row.get("run_label") == run_label
        ]


def numeric(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise RuntimeError(f"missing {key!r} in benchmark result: {row}")
    return float(value)


def find_spike_file(repo: Path, row: dict[str, str]) -> Path:
    relative = row.get("spike_path", "")
    if not relative:
        raise RuntimeError("recorded benchmark did not report a spike file")
    path = repo / relative
    if not path.exists():
        raise RuntimeError(f"recorded spike file does not exist: {path}")
    return path


def projection(
    recorded: dict[str, str], spike_file: Path
) -> dict[str, float | int | bool]:
    duration_s = numeric(recorded, "t_run")
    ratio = numeric(recorded, "realtime_ratio")
    setup_s = numeric(recorded, "setup_time")
    build_s = numeric(recorded, "build_time")
    simulation_s = numeric(recorded, "sim_time")
    total_s = numeric(recorded, "total_time")
    spikes = int(recorded.get("spikes", "0") or 0)
    non_simulation_s = max(0.0, total_s - setup_s - build_s - simulation_s)
    io_s_per_simulated_s = non_simulation_s / duration_s
    projected_run_s = (
        setup_s
        + build_s
        + (SIMULATED_SECONDS_PER_SCIENTIFIC_RUN / ratio)
        + (io_s_per_simulated_s * SIMULATED_SECONDS_PER_SCIENTIFIC_RUN)
    )
    projected_week_s = projected_run_s * SCIENTIFIC_RUNS_PER_WEEK
    bytes_per_simulated_s = spike_file.stat().st_size / duration_s
    projected_spike_bytes = (
        bytes_per_simulated_s * SIMULATED_SECONDS_PER_SCIENTIFIC_RUN
    )
    spike_rate_hz = spikes / (NEURON_COUNT * duration_s)
    return {
        "measured_duration_s": duration_s,
        "measured_realtime_ratio": ratio,
        "measured_spikes": spikes,
        "measured_mean_population_rate_hz": spike_rate_hz,
        "measured_spike_file_bytes": spike_file.stat().st_size,
        "measured_compressed_bytes_per_spike": (
            spike_file.stat().st_size / spikes if spikes else 0.0
        ),
        "projected_five_minute_wall_hours": projected_run_s / 3600.0,
        "projected_three_seed_wall_hours": projected_week_s / 3600.0,
        "projected_five_minute_spike_gib": projected_spike_bytes / (1024**3),
        "fits_safe_ten_hour_session": projected_run_s <= SAFE_SESSION_HOURS * 3600,
        "fits_safe_twenty_four_hour_week": (
            projected_week_s <= SAFE_WEEKLY_GPU_HOURS * 3600
        ),
        "fits_sixteen_gib_spike_budget": (
            projected_spike_bytes <= SAFE_SPIKE_STORAGE_GIB * (1024**3)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Minimal full-v783 GeNN feasibility probe for Kaggle Free GPU"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("/kaggle/working/flybrain-feasibility"),
    )
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    cuda_path = configure_cuda_path()
    hardware = {
        "platform": platform.platform(),
        "python": sys.version,
        "cuda_path": str(cuda_path),
        "cuda_libraries": capture(
            [
                "bash",
                "-lc",
                (
                    "ldconfig -p | grep -E 'libcuda|libcudart' || true; "
                    "find /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu "
                    "-maxdepth 1 -name 'libcuda.so*' -o -name 'libcudart.so*' "
                    "2>/dev/null | sort"
                ),
            ]
        ),
        "nvidia_smi": capture(["nvidia-smi"]),
        "nvcc": capture(["nvcc", "--version"]),
        "gpp": capture(["g++", "--version"]),
    }
    print(json.dumps(hardware, indent=2), flush=True)
    if not args.skip_install:
        install_pygenn()
    repo = prepare_upstream(args.workdir)

    no_io_label = "kaggle_foundation_no_io"
    recorded_label = "kaggle_foundation_recorded"
    common = [
        sys.executable,
        "main.py",
        "--genn",
        "--n_run",
        "1",
        "--experiment",
        "sugar",
        "--rounds",
        "1",
        "--no_log_file",
    ]
    run(
        common
        + [
            "--t_run",
            "1",
            "10",
            "--run-label",
            no_io_label,
            "--disable-spike-io",
        ],
        cwd=repo,
    )
    run(
        common
        + ["--t_run", "10", "--run-label", recorded_label],
        cwd=repo,
    )

    no_io_rows = load_rows(repo, no_io_label)
    recorded_rows = load_rows(repo, recorded_label)
    if len(no_io_rows) != 2 or len(recorded_rows) != 1:
        raise RuntimeError(
            "unexpected benchmark results: "
            f"no_io={len(no_io_rows)}, recorded={len(recorded_rows)}"
        )
    recorded = recorded_rows[0]
    spike_file = find_spike_file(repo, recorded)
    projected = projection(recorded, spike_file)
    gates = {
        "compile_and_full_graph_load": True,
        "session_viable": projected["fits_safe_ten_hour_session"],
        "weekly_quota_viable": projected["fits_safe_twenty_four_hour_week"],
        "storage_viable": projected["fits_sixteen_gib_spike_budget"],
    }
    gates["proceed_to_exact_backend"] = all(gates.values())
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "purpose": (
            "Validate the published direct-GeNN premise on free Kaggle hardware "
            "before implementing the application backend."
        ),
        "upstream_repository": UPSTREAM_REPOSITORY,
        "upstream_commit": UPSTREAM_COMMIT,
        "pygenn_version": "5.4.0",
        "graph": {
            "neurons": NEURON_COUNT,
            "aggregated_edges": EDGE_COUNT,
            "represented_anatomical_contacts": ANATOMICAL_CONTACT_COUNT,
            "sha256": FILES,
        },
        "hardware": hardware,
        "no_spike_io_results": no_io_rows,
        "recorded_result": recorded,
        "projection": projected,
        "gates": gates,
        "published_rtx4070_reference": {
            "source": (
                "https://raw.githubusercontent.com/eonsystemspbc/fly-brain/"
                "refs/heads/main/data/benchmark-results.csv"
            ),
            "ten_second_no_io_realtime_ratio": 2.0395,
            "ten_second_recorded_realtime_ratio": 1.673,
        },
        "limitations": [
            "This is the upstream Euler kernel, used only for feasibility timing.",
            "It does not yet implement the application's exact Brian2 linear recurrence.",
            "It uses the upstream sugar stimulus, not the complete embodied sensory loop.",
            "Passing authorizes the exact-backend prototype; it does not qualify live mode.",
        ],
        "probe_wall_seconds": time.perf_counter() - started,
    }
    report_path = args.workdir / "full-graph-feasibility-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(
        repo / "data" / "benchmark-results.csv",
        args.workdir / "benchmark-results.csv",
    )
    shutil.copy2(spike_file, args.workdir / spike_file.name)
    print(json.dumps(report, indent=2), flush=True)
    print(f"\nSaved report: {report_path}", flush=True)
    return 0 if gates["proceed_to_exact_backend"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
