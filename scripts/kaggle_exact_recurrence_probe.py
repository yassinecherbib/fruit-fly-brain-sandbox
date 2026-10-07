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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


# These are deliberately duplicated from the application specification.  The
# test suite parses brain.py and checks this block, so a future model change
# cannot silently leave the Kaggle probe measuring a different recurrence.
DT_MS = 0.1
REST_MV = -52.0
RESET_MV = -52.0
THRESHOLD_MV = -45.0
TAU_M_MS = 20.0
TAU_S_MS = 5.0
SYNAPSE_WEIGHT_MV = 0.275
EXTERNAL_EVENT_MV = 68.75
BACKGROUND_RATE_HZ = 2.0
REFRACTORY_STEPS = 22
RECURRENT_DELAY_STEPS = 18
CONTROL_WINDOW_S = 0.05
CONTROL_WINDOW_STEPS = int(round(CONTROL_WINDOW_S * 1000.0 / DT_MS))
NEURON_COUNT = 138_639
EDGE_COUNT = 15_091_983
ANATOMICAL_CONTACT_COUNT = 54_492_922
SCIENTIFIC_SECONDS = 300.0
SCIENTIFIC_RUNS = 3
SAFE_SESSION_HOURS = 10.0
SAFE_WEEKLY_GPU_HOURS = 24.0
SAFE_STORAGE_GIB = 16.0
BASELINE_RATE_HZ = 2.0

EQUATION_CONSTANTS = {
    "dt_ms": DT_MS,
    "control_window_ms": CONTROL_WINDOW_S * 1000.0,
    "rest_mv": REST_MV,
    "reset_mv": RESET_MV,
    "threshold_mv": THRESHOLD_MV,
    "tau_m_ms": TAU_M_MS,
    "tau_s_ms": TAU_S_MS,
    "synapse_weight_mv_per_count": SYNAPSE_WEIGHT_MV,
    "external_event_mv": EXTERNAL_EVENT_MV,
    "background_rate_hz": BACKGROUND_RATE_HZ,
    "refractory_ms": REFRACTORY_STEPS * DT_MS,
    "refractory_steps": REFRACTORY_STEPS,
    "recurrent_delay_ms": RECURRENT_DELAY_STEPS * DT_MS,
    "recurrent_delay_steps": RECURRENT_DELAY_STEPS,
    "refractory_input_policy": "discard",
    "boundary_state_phase": "post_integration_pre_synaptic_delivery",
    "precision": "float64",
}


def exact_recurrence_hash() -> str:
    return hashlib.sha256(
        json.dumps(EQUATION_CONSTANTS, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

UPSTREAM_REPOSITORY = "https://github.com/eonsystemspbc/fly-brain.git"
UPSTREAM_COMMIT = "680b7b3d8d1134bf3cbd289b892cf5d37f097d34"
PYGENN_ARCHIVE = "https://github.com/genn-team/genn/archive/refs/tags/5.4.0.zip"
FILES = {
    "data/2025_Completeness_783.csv": (
        "52b0ac6094cd32c546f8d4c341e094376f48f4e791f8db9b166de5dff8199ea4"
    ),
    "data/2025_Connectivity_783.parquet": (
        "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"
    ),
}

# Counts and IDs are the verified, coupling-enabled entries in
# config/populations.json.  Keeping the IDs here makes the notebook
# self-contained on Kaggle, where the application checkout is not present.
SENSORY_IDS_BY_GROUP: dict[str, tuple[int, ...]] = {
    "LC4": (
        720575940605598892, 720575940610522009, 720575940611134833,
        720575940612518055, 720575940612580977, 720575940613256863,
        720575940613260959, 720575940614572742, 720575940614914107,
        720575940615053580, 720575940615127227, 720575940615462587,
        720575940615575007, 720575940616713355, 720575940617026260,
        720575940617176321, 720575940617266722, 720575940618002644,
        720575940618312606, 720575940618676440, 720575940618723749,
        720575940618807105, 720575940619397542, 720575940620795728,
        720575940620903551, 720575940622108001, 720575940622531767,
        720575940622939836, 720575940624017251, 720575940624111763,
        720575940625038090, 720575940625934973, 720575940625991043,
        720575940626605200, 720575940626626895, 720575940626916936,
        720575940627519107, 720575940628064260, 720575940628081541,
        720575940628454522, 720575940628462340, 720575940628699560,
        720575940629753807, 720575940630484495, 720575940630851036,
        720575940630998339, 720575940631338271, 720575940632769180,
        720575940633580384, 720575940634517856, 720575940638456227,
        720575940638496720, 720575940640612480, 720575940649229433,
        720575940603637438, 720575940612093351, 720575940612323025,
        720575940612380723, 720575940612498129, 720575940612968421,
        720575940613609484, 720575940613638041, 720575940614582946,
        720575940615232217, 720575940616066705, 720575940617348379,
        720575940618234704, 720575940618234715, 720575940618266459,
        720575940618267227, 720575940618275520, 720575940618709158,
        720575940620314221, 720575940620314612, 720575940620731380,
        720575940621145821, 720575940621522458, 720575940621753579,
        720575940622330582, 720575940624790781, 720575940624856762,
        720575940625841351, 720575940625845447, 720575940625906702,
        720575940625932421, 720575940626553596, 720575940628419527,
        720575940628518400, 720575940628599895, 720575940628606713,
        720575940628891863, 720575940629964591, 720575940630154660,
        720575940631032657, 720575940632475449, 720575940632715234,
        720575940633013355, 720575940633218863, 720575940635835967,
        720575940636957006, 720575940639817947, 720575940641213824,
        720575940645821316, 720575940652611745,
    ),
    "ORN": (
        720575940605328230, 720575940606001074, 720575940607927817,
        720575940614559163, 720575940619419757, 720575940620071872,
        720575940620574305, 720575940622276791, 720575940622281399,
        720575940622651389, 720575940623942119, 720575940624223888,
        720575940625821758, 720575940626779644, 720575940626868818,
        720575940627253865, 720575940627316303, 720575940627526735,
        720575940627996315, 720575940628621316, 720575940628800277,
        720575940629350782, 720575940629918762, 720575940630496975,
        720575940630664273, 720575940631240296, 720575940632224031,
        720575940635146926, 720575940635562096, 720575940636187054,
        720575940637472053, 720575940639427416, 720575940642284704,
        720575940643980910, 720575940645824035, 720575940610059726,
        720575940614102930, 720575940614522847, 720575940615723350,
        720575940616546333, 720575940617351990, 720575940617577797,
        720575940617825563, 720575940618539422, 720575940618696920,
        720575940619451233, 720575940619702337, 720575940619789248,
        720575940619844534, 720575940620028788, 720575940622262593,
        720575940622564621, 720575940622891923, 720575940624045155,
        720575940624689336, 720575940626976522, 720575940627163560,
        720575940628429056, 720575940628749111, 720575940629728732,
        720575940631217782, 720575940633471839, 720575940633509407,
        720575940635757936, 720575940636093541, 720575940639080526,
        720575940643977070, 720575940647088004,
    ),
    "VP2": (
        720575940615856345, 720575940638389437, 720575940646372228,
        720575940611720362, 720575940617041728, 720575940619930534,
        720575940636878254,
    ),
    "VP3": (
        720575940613191591, 720575940616999069, 720575940622972820,
        720575940625293514, 720575940621659563, 720575940621831804,
        720575940627135306, 720575940627677258, 720575940650751873,
    ),
    "DNp09": (720575940635872101, 720575940627652358),
    "DNa02": (720575940629327659, 720575940604737708),
}
SENSORY_GROUPS = ("LC4", "ORN", "VP2", "VP3")
OUTPUT_GROUPS = ("DNp09", "DNa02")
SENSORY_NEURON_COUNT = sum(len(SENSORY_IDS_BY_GROUP[k]) for k in SENSORY_GROUPS)
OUTPUT_NEURON_COUNT = sum(len(SENSORY_IDS_BY_GROUP[k]) for k in OUTPUT_GROUPS)


@dataclass
class Graph:
    neuron_ids: np.ndarray
    pre: np.ndarray
    post: np.ndarray
    weights: np.ndarray


def run(command: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"\n$ {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=cwd, check=check, text=True)


def capture(command: list[str]) -> str:
    try:
        return subprocess.run(command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.strip()
    except OSError as exc:
        return f"unavailable: {exc}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_cuda_linker() -> Path:
    driver: Path | None = None
    for candidate in (Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"), Path("/usr/lib64/nvidia/libcuda.so.1"), Path("/usr/local/nvidia/lib64/libcuda.so.1")):
        if candidate.exists():
            driver = candidate.resolve()
            break
    if driver is None:
        match = re.search(r"libcuda\.so\.1[^=]*=>\s*(\S+)", capture(["ldconfig", "-p"]))
        if match and Path(match.group(1)).exists():
            driver = Path(match.group(1)).resolve()
    if driver is None:
        raise RuntimeError("CUDA driver library libcuda.so.1 is unavailable")
    link_dir = Path("/kaggle/working/.cuda-link")
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / "libcuda.so"
    if link.exists() or link.is_symlink():
        if link.resolve() != driver:
            link.unlink()
    if not link.exists():
        link.symlink_to(driver)
    entries = [x for x in os.environ.get("LIBRARY_PATH", "").split(os.pathsep) if x]
    if str(link_dir) not in entries:
        os.environ["LIBRARY_PATH"] = os.pathsep.join([str(link_dir), *entries])
    return link


def configure_cuda_path() -> Path:
    configured = os.environ.get("CUDA_PATH")
    if configured and Path(configured).is_dir():
        path = Path(configured)
    else:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("nvcc is unavailable; a CUDA Kaggle runtime is required")
        path = Path(nvcc).resolve().parent.parent
        os.environ["CUDA_PATH"] = str(path)
    if not (path / "include").is_dir() or not (path / "lib64").is_dir():
        raise RuntimeError(f"CUDA_PATH does not contain a complete toolkit: {path}")
    configure_cuda_linker()
    print(f"Configured CUDA_PATH={path}", flush=True)
    return path


def install_pygenn() -> None:
    configure_cuda_path()
    try:
        from pygenn.genn_model import backend_modules
        if "cuda" in backend_modules:
            return
    except ImportError:
        pass
    run([sys.executable, "-m", "pip", "install", "--verbose", "--no-cache-dir", "--force-reinstall", "--no-deps", PYGENN_ARCHIVE])
    run([sys.executable, "-c", "from pygenn.genn_model import backend_modules; assert 'cuda' in backend_modules; print(tuple(backend_modules))"])


def prepare_upstream(workdir: Path) -> Path:
    repo = workdir / "upstream-fly-brain"
    if not repo.exists():
        run(["git", "clone", "--no-checkout", UPSTREAM_REPOSITORY, str(repo)])
    run(["git", "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], cwd=repo)
    run(["git", "checkout", "--detach", UPSTREAM_COMMIT], cwd=repo)
    actual = capture(["git", "-C", str(repo), "rev-parse", "HEAD"])
    if actual != UPSTREAM_COMMIT:
        raise RuntimeError(f"upstream commit mismatch: expected {UPSTREAM_COMMIT}, got {actual}")
    for relative, expected in FILES.items():
        destination = repo / relative
        if not destination.exists() or sha256(destination) != expected:
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/eonsystemspbc/fly-brain/{UPSTREAM_COMMIT}/{relative}"
            urllib.request.urlretrieve(url, destination)
        actual_hash = sha256(destination)
        if actual_hash != expected:
            raise RuntimeError(f"model artifact hash mismatch for {relative}: {actual_hash}")
    return repo


def load_graph(repo: Path) -> Graph:
    import pyarrow.parquet as pq

    completion = repo / "data" / "2025_Completeness_783.csv"
    with completion.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        field = next((x for x in ("root_id", "pt_root_id", "flywire_id") if x in rows.fieldnames), rows.fieldnames[0])
        neuron_ids = np.asarray([int(row[field]) for row in rows], dtype=np.int64)
    if len(neuron_ids) != NEURON_COUNT:
        raise RuntimeError(f"expected {NEURON_COUNT} neurons, found {len(neuron_ids)}")
    connectivity = repo / "data" / "2025_Connectivity_783.parquet"
    fields = set(pq.read_schema(connectivity).names)
    indexed_fields = {"Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"}
    if indexed_fields.issubset(fields):
        # Published v783 rows are already aggregated. Keep all edges, including
        # weak ones, and preserve the signed -1/0/+1 transmitter approximation.
        table = pq.read_table(connectivity, columns=sorted(indexed_fields))
        pre = np.asarray(table["Presynaptic_Index"], dtype=np.int32)
        post = np.asarray(table["Postsynaptic_Index"], dtype=np.int32)
        counts = np.asarray(table["Connectivity"], dtype=np.int64)
        signs = np.asarray(table["Excitatory"], dtype=np.int8)
        if len(pre) != EDGE_COUNT:
            raise RuntimeError(f"expected {EDGE_COUNT} aggregated edges, found {len(pre)}")
        if pre.min() < 0 or post.min() < 0 or pre.max() >= len(neuron_ids) or post.max() >= len(neuron_ids):
            raise RuntimeError("connectivity index outside completeness registry")
        if set(np.unique(signs)) - {-1, 0, 1}:
            raise RuntimeError("connectivity has unsupported signs")
        return Graph(neuron_ids, pre, post, counts.astype(np.float64) * signs * SYNAPSE_WEIGHT_MV)
    legacy_fields = {"pre_root_id", "post_root_id", "syn_count", "nt_type"}
    published_fields = {
        "Presynaptic_ID",
        "Postsynaptic_ID",
        "Connectivity",
        "Excitatory",
    }
    if legacy_fields.issubset(fields):
        table = pq.read_table(connectivity, columns=sorted(legacy_fields))
        pre_raw = np.asarray(table["pre_root_id"], dtype=np.int64)
        post_raw = np.asarray(table["post_root_id"], dtype=np.int64)
        counts = np.asarray(table["syn_count"], dtype=np.int64)
        raw_signs = np.asarray(
            [
                1
                if str(value).upper() in {"ACH", "DA", "OCT", "SER"}
                else -1
                if str(value).upper() in {"GABA", "GLUT"}
                else 0
                for value in np.asarray(table["nt_type"])
            ],
            dtype=np.int8,
        )
    elif published_fields.issubset(fields):
        table = pq.read_table(connectivity, columns=sorted(published_fields))
        pre_raw = np.asarray(table["Presynaptic_ID"], dtype=np.int64)
        post_raw = np.asarray(table["Postsynaptic_ID"], dtype=np.int64)
        counts = np.asarray(table["Connectivity"], dtype=np.int64)
        raw_signs = np.asarray(table["Excitatory"], dtype=np.int8)
    else:
        raise RuntimeError(
            "unsupported connectivity schema; expected either legacy root-ID "
            "columns or the published Presynaptic_ID/Postsynaptic_ID columns"
        )
    keep = counts > 0
    pre_raw, post_raw, counts, raw_signs = pre_raw[keep], post_raw[keep], counts[keep], raw_signs[keep]
    order = np.lexsort((post_raw, pre_raw))
    pre_raw, post_raw, counts, raw_signs = pre_raw[order], post_raw[order], counts[order], raw_signs[order]
    first = np.empty(len(pre_raw), dtype=bool)
    first[0] = True
    first[1:] = (pre_raw[1:] != pre_raw[:-1]) | (post_raw[1:] != post_raw[:-1])
    starts = np.flatnonzero(first)
    pre_ids, post_ids = pre_raw[starts], post_raw[starts]
    syn_counts = np.add.reduceat(counts, starts)
    signs = raw_signs[starts]
    index = {int(value): i for i, value in enumerate(neuron_ids)}
    if any(int(value) not in index for value in np.concatenate((pre_ids, post_ids))):
        raise RuntimeError("connectivity contains neuron IDs absent from completeness artifact")
    pre = np.asarray([index[int(value)] for value in pre_ids], dtype=np.int32)
    post = np.asarray([index[int(value)] for value in post_ids], dtype=np.int32)
    weights = syn_counts.astype(np.float64) * signs.astype(np.float64) * SYNAPSE_WEIGHT_MV
    if len(pre) != EDGE_COUNT:
        raise RuntimeError(f"expected {EDGE_COUNT} aggregated edges, found {len(pre)}")
    return Graph(neuron_ids, pre, post, weights)


def closed_form_step(v: float, g: float, *, incoming_v: float = 0.0, incoming_g: float = 0.0, refractory_steps: int = 0, dtype: Any = np.float64) -> tuple[float, float, int, bool]:
    """Reference scalar recurrence, useful for checking generated kernels."""
    if refractory_steps:
        return dtype(RESET_MV), dtype(0.0), refractory_steps - 1, False
    v = dtype(v + incoming_v)
    g = dtype(g + incoming_g)
    exp_m = dtype(np.exp(-DT_MS / TAU_M_MS))
    exp_s = dtype(np.exp(-DT_MS / TAU_S_MS))
    v = dtype(REST_MV + (v - REST_MV) * exp_m + g * (TAU_M_MS / (TAU_M_MS - TAU_S_MS)) * (exp_m - exp_s))
    g = dtype(g * exp_s)
    fired = bool(v > THRESHOLD_MV)
    if fired:
        return dtype(RESET_MV), dtype(0.0), REFRACTORY_STEPS, True
    return v, g, 0, False


def make_drive_windows(seed: int, rate_hz: float, duration_s: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    windows = int(round(duration_s / CONTROL_WINDOW_S))
    return rng.poisson(rate_hz * CONTROL_WINDOW_S, size=(windows, SENSORY_NEURON_COUNT)).astype(np.int16)


def projection(measurement: dict[str, Any], *, target_seconds: float = SCIENTIFIC_SECONDS, runs: int = SCIENTIFIC_RUNS, spike_bytes: int | None = None) -> dict[str, float | int | bool]:
    simulated_s = float(measurement["simulated_s"])
    ratio = float(measurement.get("realtime_ratio") or simulated_s / max(float(measurement["sim_s"]), 1e-12))
    setup_s, build_s, sim_s, total_s = (float(measurement[k]) for k in ("setup_s", "build_s", "sim_s", "total_s"))
    overhead_per_sim_s = max(0.0, total_s - setup_s - build_s - sim_s) / simulated_s
    projected_run_s = setup_s + build_s + target_seconds / ratio + overhead_per_sim_s * target_seconds
    result: dict[str, float | int | bool] = {
        "measured_simulated_s": simulated_s,
        "measured_realtime_ratio": ratio,
        "projected_run_s": projected_run_s,
        "projected_wall_hours_one_seed": projected_run_s / 3600.0,
        "projected_wall_hours_three_seeds": projected_run_s * runs / 3600.0,
        "fits_safe_ten_hour_session": projected_run_s <= SAFE_SESSION_HOURS * 3600.0,
        "fits_safe_twenty_four_hour_week": projected_run_s * runs <= SAFE_WEEKLY_GPU_HOURS * 3600.0,
    }
    if spike_bytes is not None:
        projected_bytes = int(round(spike_bytes / simulated_s * target_seconds))
        result.update({"measured_spike_bytes": spike_bytes, "projected_spike_gib": projected_bytes / 1024**3, "fits_sixteen_gib_spike_budget": projected_bytes <= SAFE_STORAGE_GIB * 1024**3})
    return result


def gate_results(stages: dict[str, dict[str, Any]], *, precision_viable: bool = True) -> dict[str, bool]:
    applicable = [value for value in stages.values() if value.get("status") != "blocked"]
    compile_ok = bool(applicable) and all(value.get("status") == "pass" for value in applicable)
    projections = [value.get("projection", {}) for value in applicable]
    session = compile_ok and all(bool(p.get("fits_safe_ten_hour_session")) for p in projections)
    weekly = compile_ok and all(bool(p.get("fits_safe_twenty_four_hour_week")) for p in projections)
    storage = compile_ok and all(bool(p.get("fits_sixteen_gib_spike_budget", True)) for p in projections)
    gates = {"compile_and_full_graph_load": compile_ok, "session_viable": session, "weekly_quota_viable": weekly, "storage_viable": storage, "double_precision_viable": bool(precision_viable)}
    gates["proceed_to_embodied_benchmark"] = all(gates.values())
    return gates


def _pygenn_models(precision: str) -> tuple[Any, Any, Any, Any]:
    from pygenn.genn_model import (create_custom_neuron_class, create_custom_postsynaptic_class, create_custom_weight_update_class)

    scalar = "double" if precision == "double" else "float"
    neuron = create_custom_neuron_class(
        "ExactBrianLinearLIF",
        param_names=["v0", "v_reset", "v_thresh", "tau_m", "tau_s", "dt", "refractory_steps"],
        derived_params=[("exp_m", "exp(-dt / tau_m)"), ("exp_s", "exp(-dt / tau_s)"), ("tau_ratio", "tau_m / (tau_m - tau_s)")],
        var_name_types=[("v", scalar), ("g", scalar), ("v_event", scalar), ("g_event", scalar), ("refrac", scalar), ("spike_count", "uint32_t")],
        sim_code="""
            if (refrac > 0.0) {
                refrac -= 1.0; v = v_reset; g = 0.0;
                v_event = 0.0; g_event = 0.0;
            } else {
                v += v_event; g += g_event; v_event = 0.0; g_event = 0.0;
                const scalar v_linear = v0 + (v - v0) * exp_m
                    + g * tau_ratio * (exp_m - exp_s);
                v = v_linear; g *= exp_s;
            }
        """,
        threshold_condition_code="v > v_thresh",
        reset_code="v = v_reset; g = 0.0; refrac = refractory_steps; spike_count += 1;",
    )
    pulse = create_custom_weight_update_class("ExactSignedPulse", param_names=[], var_name_types=[("w", scalar)], event_code="addToPost(w);")
    g_post = create_custom_postsynaptic_class("ExactGEvent", param_names=[], var_name_types=[("g_event", scalar)], sim_code="")
    v_post = create_custom_postsynaptic_class("ExactVEvent", param_names=[], var_name_types=[("v_event", scalar)], sim_code="")
    return neuron, pulse, g_post, v_post


def _sparse_initializer(pre: np.ndarray, post: np.ndarray, n_pre: int) -> Any:
    from pygenn import genn_model

    order = np.argsort(pre, kind="stable")
    row_length = np.bincount(pre[order], minlength=n_pre).astype(np.uint32)
    return genn_model.init_sparse_connectivity({"ind": post[order].astype(np.uint32), "rowLength": row_length})


def _spike_source(model: Any, name: str, schedules: list[np.ndarray]) -> Any:
    source = model.add_neuron_population(name, len(schedules), "SpikeSourceArray", {}, {})
    source.spike_times = [np.asarray(times, dtype=np.float64).tolist() for times in schedules]
    return source


def _add_synapses(model: Any, name: str, source: str, target: str, pre: np.ndarray, post: np.ndarray, weights: np.ndarray, delay: int, pulse: Any, postsyn: Any) -> Any:
    order = np.argsort(pre, kind="stable")
    return model.add_synapse_population(name, "SPARSE", delay, source, target, pulse, {}, {"w": weights[order].astype(np.float64)}, postsyn, {}, {}, _sparse_initializer(pre, post, int(pre.max()) + 1 if len(pre) else 0))


def _build_model(graph: Graph, windows: np.ndarray, *, precision: str, record: bool) -> tuple[Any, Any, Any]:
    from pygenn import genn_model

    neuron_model, pulse, g_post, v_post = _pygenn_models(precision)
    model = genn_model.GeNNModel("double" if precision == "double" else "float", "fafb_exact_recurrence")
    model.dT = DT_MS
    n = len(graph.neuron_ids)
    neurons = model.add_neuron_population("neurons", n, neuron_model, {"v0": REST_MV, "v_reset": RESET_MV, "v_thresh": THRESHOLD_MV, "tau_m": TAU_M_MS, "tau_s": TAU_S_MS, "dt": DT_MS, "refractory_steps": float(REFRACTORY_STEPS)}, {"v": REST_MV, "g": 0.0, "v_event": 0.0, "g_event": 0.0, "refrac": 0.0, "spike_count": np.zeros(n, dtype=np.uint32)})
    neurons.spike_recording_enabled = record
    _add_synapses(model, "recurrent", "neurons", "neurons", graph.pre, graph.post, graph.weights, RECURRENT_DELAY_STEPS, pulse, g_post)

    sensory_ids = np.asarray([value for group in SENSORY_GROUPS for value in SENSORY_IDS_BY_GROUP[group]], dtype=np.int64)
    index = {int(value): i for i, value in enumerate(graph.neuron_ids)}
    missing = [int(value) for value in sensory_ids if int(value) not in index]
    if missing:
        raise RuntimeError(f"sensory IDs absent from full graph: {missing[:3]}")
    schedules: list[np.ndarray] = []
    for col in range(SENSORY_NEURON_COUNT):
        locations = np.flatnonzero(windows[:, col])
        schedules.append(np.concatenate([np.linspace(row * CONTROL_WINDOW_S * 1000.0, (row + 1) * CONTROL_WINDOW_S * 1000.0, int(windows[row, col]), endpoint=False) + DT_MS for row in locations]))
    source = _spike_source(model, "sensory_sources", schedules)
    target = np.asarray([index[int(value)] for value in sensory_ids], dtype=np.int32)
    _add_synapses(model, "sensory_drive", "sensory_sources", "neurons", np.arange(SENSORY_NEURON_COUNT, dtype=np.int32), target, np.full(SENSORY_NEURON_COUNT, EXTERNAL_EVENT_MV), 0, pulse, v_post)

    background = model.add_neuron_population("background_sources", n, "PoissonNew", {"rate": BACKGROUND_RATE_HZ}, {})
    _add_synapses(model, "background_drive", "background_sources", "neurons", np.arange(n, dtype=np.int32), np.arange(n, dtype=np.int32), np.full(n, EXTERNAL_EVENT_MV), 0, pulse, v_post)
    return model, neurons, source


def _pull_spikes(model: Any, neurons: Any) -> tuple[np.ndarray, np.ndarray]:
    model.pull_recording_buffers_from_device()
    times, ids = neurons.spike_recording_data[0]
    return np.asarray(times, dtype=np.float64).copy() / 1000.0, np.asarray(ids, dtype=np.int64).copy()


def _spike_counter(neurons: Any) -> int:
    neurons.vars["spike_count"].pull_from_device()
    return int(np.sum(np.asarray(neurons.vars["spike_count"].values, dtype=np.uint32), dtype=np.uint64))


def _run_stage(name: str, graph: Graph, windows: np.ndarray, workdir: Path, *, precision: str = "double", record: bool = False, decode: bool = False, body: Any = None) -> dict[str, Any]:
    started = time.perf_counter()
    setup_started = started
    model, neurons, _ = _build_model(graph, windows, precision=precision, record=record or decode or body is not None)
    setup_s = time.perf_counter() - setup_started
    build_started = time.perf_counter()
    model.build()
    model.load(num_recording_timesteps=CONTROL_WINDOW_STEPS)
    build_s = time.perf_counter() - build_started
    sim_started = time.perf_counter()
    decoded: list[dict[str, float]] = []
    spike_times_parts: list[np.ndarray] = []
    spike_ids_parts: list[np.ndarray] = []
    last_counter = _spike_counter(neurons) if record or decode or body is not None else 0
    for window_index in range(len(windows)):
        for _ in range(CONTROL_WINDOW_STEPS):
            model.step_time()
        if record or decode or body is not None:
            times, ids = _pull_spikes(model, neurons)
            counter = _spike_counter(neurons)
            if len(ids) != counter - last_counter:
                raise RuntimeError(f"lossless recording failure in window {window_index}: {len(ids)} rows vs {counter - last_counter} counter increments")
            last_counter = counter
            if record:
                spike_times_parts.append(times)
                spike_ids_parts.append(ids)
            counts = np.bincount(ids, minlength=len(graph.neuron_ids))
        if decode or body is not None:
            output_ids = [int(value) for group in OUTPUT_GROUPS for value in SENSORY_IDS_BY_GROUP[group]]
            index = {int(value): i for i, value in enumerate(graph.neuron_ids)}
            forward = float(np.mean([counts[index[value]] for value in output_ids[:2]]) / CONTROL_WINDOW_S) if output_ids else 0.0
            steering = float((counts[index[output_ids[3]]] - counts[index[output_ids[2]]]) / CONTROL_WINDOW_S) if len(output_ids) >= 4 else 0.0
            decoded.append({"forward_hz": forward, "steering_hz": steering})
            if body is not None:
                body.step(decoded[-1])
    sim_s = time.perf_counter() - sim_started
    spike_times = np.concatenate(spike_times_parts) if spike_times_parts else np.asarray([], dtype=np.float64)
    spike_ids = np.concatenate(spike_ids_parts) if spike_ids_parts else np.asarray([], dtype=np.int64)
    model.unload()
    total_s = time.perf_counter() - started
    measurement: dict[str, Any] = {"status": "pass", "setup_s": setup_s, "build_s": build_s, "sim_s": sim_s, "total_s": total_s, "simulated_s": len(windows) * CONTROL_WINDOW_S, "realtime_ratio": len(windows) * CONTROL_WINDOW_S / max(sim_s, 1e-12), "precision": precision, "decoded_windows": len(decoded)}
    if record:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = workdir / "exact-recurrence-spikes.parquet"
        flywire_ids = [str(int(graph.neuron_ids[index])) for index in spike_ids]
        pq.write_table(pa.table({"time_s": spike_times, "neuron_index": spike_ids, "flywire_id": flywire_ids}), path, compression="zstd")
        measurement.update({"spikes": int(len(spike_ids)), "cumulative_spike_counter": int(last_counter), "active_neurons": int(len(np.unique(spike_ids))), "parquet_bytes": path.stat().st_size, "compressed_bytes_per_spike": path.stat().st_size / len(spike_ids) if len(spike_ids) else 0.0})
        measurement["spike_path"] = str(path)
    measurement["projection"] = projection(measurement, spike_bytes=measurement.get("parquet_bytes"))
    return measurement


def write_timing_csv(path: Path, stages: dict[str, dict[str, Any]]) -> None:
    fields = ["stage", "status", "setup_s", "build_s", "sim_s", "total_s", "realtime_ratio", "precision"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, value in stages.items():
            writer.writerow({"stage": name, **{field: value.get(field, "") for field in fields[1:]}})


def hardware(cuda_path: Path) -> dict[str, str]:
    return {"platform": platform.platform(), "python": sys.version, "cuda_path": str(cuda_path), "nvidia_smi": capture(["nvidia-smi"]), "nvcc": capture(["nvcc", "--version"]), "gpp": capture(["g++", "--version"])}


def main() -> int:
    parser = argparse.ArgumentParser(description="FAFB v783 PyGeNN exact Brian2 recurrence probe")
    parser.add_argument("--workdir", type=Path, default=Path("/kaggle/working/flybrain-exact-recurrence"))
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--duration-s", type=int, choices=(10, 60, 300), default=10)
    parser.add_argument("--seed", type=int, default=783)
    parser.add_argument("--request-manifest", type=Path)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    started_at_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    stages: dict[str, dict[str, Any]] = {}
    limitations = [
        "Drive trains are predetermined Poisson counts per 50 ms control window; they are not live Poisson camera/odor/temperature events.",
        "The exact recurrence is implemented in a self-contained PyGeNN kernel; this probe does not compare numerical spike-by-spike equivalence against Brian2.",
        "This is neural-only. Real FlyGym rendering, the actual MuJoCo fly, VNC proxy, decoder, and recorder belong exclusively to the later embodied gate.",
    ]
    try:
        cuda_path = configure_cuda_path()
        if not args.skip_install:
            install_pygenn()
        repo = prepare_upstream(args.workdir)
        graph = load_graph(repo)
        request_manifest: dict[str, Any] | None = None
        if args.request_manifest:
            request_manifest = json.loads(args.request_manifest.read_text(encoding="utf-8"))
            scientific = request_manifest.get("scientific", {})
            if int(scientific.get("duration_s", -1)) != args.duration_s or int(scientific.get("seed", -1)) != args.seed:
                raise RuntimeError("request manifest duration/seed do not match notebook arguments")
            if scientific.get("recurrence_hash") != exact_recurrence_hash():
                raise RuntimeError("request manifest recurrence hash does not match this probe")
        baseline = make_drive_windows(args.seed, BASELINE_RATE_HZ, args.duration_s)
        diagnostic_seconds = min(10.0, float(args.duration_s))
        diagnostic = make_drive_windows(args.seed, BASELINE_RATE_HZ, diagnostic_seconds)
        stress = make_drive_windows(args.seed + 150_000, 150.0, diagnostic_seconds)
        stages["exact_neural_predetermined"] = _run_stage("exact_neural_predetermined", graph, baseline, args.workdir)
        float32_comparison: dict[str, Any] = _run_stage("float32_comparison", graph, diagnostic, args.workdir, precision="float")
        stages["exact_neural_stress_150hz"] = _run_stage("exact_neural_stress_150hz", graph, stress, args.workdir)
        stages["recorded_lossless"] = _run_stage("recorded_lossless", graph, baseline, args.workdir, record=True)
        stages["embodied_senses_decode"] = _run_stage("embodied_senses_decode", graph, baseline, args.workdir, record=True, decode=True)
        precision_ratio = stages["exact_neural_predetermined"]["sim_s"] / max(float32_comparison["sim_s"], 1e-12)
        precision_viable = stages["exact_neural_predetermined"].get("status") == "pass"
        if precision_ratio > 2.0:
            limitations.append("Double precision was more than 2x slower than float32; double remains the scientific gate and both timings are reported.")
        gates = gate_results(stages, precision_viable=True)
        report: dict[str, Any] = {
            "schema_version": "2.0",
            "purpose": "Benchmark the application's exact Brian2 linear LIF recurrence in PyGeNN 5.4.0 on a free P100, staged toward the embodied loop.",
            "upstream_repository": UPSTREAM_REPOSITORY,
            "upstream_commit": UPSTREAM_COMMIT,
            "pygenn_version": "5.4.0",
            "float_precision": "double",
            "precision_comparison": {"double_stage": "exact_neural_predetermined", "float32": float32_comparison, "double_over_float32_sim_seconds": precision_ratio, "double_more_than_two_x_slower": precision_ratio > 2.0},
            "equation_constants": EQUATION_CONSTANTS,
            "exact_recurrence_hash": exact_recurrence_hash(),
            "graph": {"neurons": NEURON_COUNT, "aggregated_directed_edges": EDGE_COUNT, "represented_anatomical_contacts": ANATOMICAL_CONTACT_COUNT, "sha256": FILES},
            "sensory_populations": {"counts": {key: len(SENSORY_IDS_BY_GROUP[key]) for key in SENSORY_IDS_BY_GROUP}, "sensory_neuron_count": SENSORY_NEURON_COUNT, "output_neuron_count": OUTPUT_NEURON_COUNT},
            "hardware": hardware(cuda_path),
            "stages": stages,
            "gates": gates,
            "limitations": limitations,
            "probe_wall_seconds": time.perf_counter() - started,
            "requested_duration_s": args.duration_s,
            "seed": args.seed,
            "request_hash": request_manifest.get("request_hash") if request_manifest else None,
            "job_id": request_manifest.get("scientific", {}).get("job_id") if request_manifest else None,
            "nonce": request_manifest.get("scientific", {}).get("nonce") if request_manifest else None,
        }
    except Exception as exc:
        stages["probe"] = {"status": "blocked", "failure_reason": str(exc), "applicable": True}
        gates = gate_results(stages, precision_viable=False)
        report = {"schema_version": "2.0", "purpose": "FAFB v783 exact recurrence probe", "float_precision": "double", "equation_constants": EQUATION_CONSTANTS, "exact_recurrence_hash": exact_recurrence_hash(), "graph": {"neurons": NEURON_COUNT, "aggregated_directed_edges": EDGE_COUNT, "sha256": FILES}, "sensory_populations": {"sensory_neuron_count": SENSORY_NEURON_COUNT}, "stages": stages, "gates": gates, "limitations": [f"Probe blocked before all stages completed: {exc}"], "probe_wall_seconds": time.perf_counter() - started}
    report["result"] = (
        "pass"
        if report.get("gates", {}).get("proceed_to_embodied_benchmark") is True
        else "fail"
    )
    report["started_at_utc"] = started_at_utc
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    spike_path = args.workdir / "exact-recurrence-spikes.parquet"
    if spike_path.exists():
        report["artifacts"] = {
            "spikes_sha256": sha256(spike_path)
        }
    report_path = args.workdir / "exact-recurrence-report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    write_timing_csv(args.workdir / "exact-recurrence-timings.csv", stages)
    print(json.dumps(report, indent=2, default=str), flush=True)
    print(f"Saved report: {report_path}", flush=True)
    return 0 if report["gates"]["proceed_to_embodied_benchmark"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
