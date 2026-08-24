"""Authenticated Kaggle batch submission and result validation.

This module intentionally has no live-control interface.  It is imported only
by the spawned offline worker, uses Kaggle's normal credential location, and
never retries a submitted GPU kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping

import numpy as np
import pyarrow.parquet as pq

from .exact_recurrence import manifest_hash


KAGGLE_DURATIONS_S = frozenset({10, 60, 300})
KERNEL_SLUG = "flybrain-exact-recurrence"
MAX_STATUS_RETRIES = 3


class KaggleBackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class KaggleResult:
    result_dir: Path
    manifest: Mapping[str, Any]
    parquet_path: Path


def _api() -> Any:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise KaggleBackendError("Kaggle SDK is not installed") from exc
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        raise KaggleBackendError(f"Kaggle authentication failed: {exc}") from exc
    return api


def availability() -> Mapping[str, Any]:
    """Return an honest availability state without exposing credentials."""
    try:
        _api()
    except KaggleBackendError as exc:
        return {"available": False, "verified": False, "reason": str(exc)}
    return {
        "available": True,
        "verified": False,
        "reason": "authentication passed; a matching checked-in equivalence report is required",
    }


def _copy_submission_notebook(root: Path, stage: Path, job_id: str, nonce: str) -> None:
    source = root / "notebooks" / "kaggle_exact_recurrence.ipynb"
    if not source.exists():
        raise KaggleBackendError("generated exact-recurrence Kaggle notebook is missing")
    notebook = json.loads(source.read_text(encoding="utf-8"))
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "from pathlib import Path\n",
                f"Path('/kaggle/working/flybrain-exact-recurrence/job-result.json').write_text(json.dumps({{'job_id': {job_id!r}, 'nonce': {nonce!r}, 'exact_recurrence_hash': {manifest_hash()!r}}}, indent=2), encoding='utf-8')\n",
            ],
        }
    )
    (stage / source.name).write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    metadata = {
        "id": os.environ.get("FLYBRAIN_KAGGLE_KERNEL", KERNEL_SLUG),
        "title": "FAFB exact recurrence offline batch",
        "code_file": source.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _find_output(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidates = list(root.rglob(name))
        if candidates:
            return candidates[0]
    raise KaggleBackendError(f"Kaggle output is missing one of: {', '.join(names)}")


def validate_download(download_dir: Path, *, job_id: str, nonce: str) -> KaggleResult:
    """Validate identity, exact recurrence, timestamps, and recorded rows."""
    proof_path = _find_output(download_dir, ("job-result.json",))
    report_path = _find_output(download_dir, ("exact-recurrence-report.json",))
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if proof.get("job_id") != job_id or proof.get("nonce") != nonce:
        raise KaggleBackendError("stale or foreign Kaggle output was rejected")
    if proof.get("exact_recurrence_hash") != manifest_hash():
        raise KaggleBackendError("Kaggle output uses a different exact recurrence")
    if report.get("exact_recurrence_hash") != proof.get("exact_recurrence_hash"):
        raise KaggleBackendError("Kaggle report does not match the submitted exact recurrence")
    graph = report.get("graph", {})
    if int(graph.get("neurons", 0)) != 138_639 or int(graph.get("aggregated_directed_edges", 0)) != 15_091_983:
        raise KaggleBackendError("Kaggle report does not describe the required full graph")
    parquet_path = _find_output(download_dir, ("exact-recurrence-spikes.parquet", "spikes.parquet"))
    table = pq.read_table(parquet_path)
    names = set(table.column_names)
    if not {"time_s", "neuron_index"}.issubset(names):
        raise KaggleBackendError("spike Parquet schema is invalid")
    times = table.column("time_s").to_numpy(zero_copy_only=False)
    if not bool((times >= 0).all()) or not bool(np.isfinite(times).all()):
        raise KaggleBackendError("spike Parquet contains invalid timestamps")
    recording = report.get("stages", {}).get("recorded_lossless", {})
    reported_rows = recording.get("spikes")
    if reported_rows is not None and int(reported_rows) != table.num_rows:
        raise KaggleBackendError("spike Parquet row count does not match the recording report")
    if recording.get("cumulative_spike_counter") is None:
        raise KaggleBackendError("recording report is missing the cumulative spike counter")
    if int(recording["cumulative_spike_counter"]) != table.num_rows:
        raise KaggleBackendError("recorded rows do not equal the cumulative neuron spike counter")
    return KaggleResult(download_dir, {"proof": proof, "report": report}, parquet_path)


def run_batch(
    root: str | Path,
    result_dir: str | Path,
    *,
    job_id: str,
    nonce: str,
    duration_s: int,
    progress: Callable[[Mapping[str, Any]], None],
) -> KaggleResult:
    """Submit exactly once, poll, download once, and validate the result."""
    if int(duration_s) not in KAGGLE_DURATIONS_S:
        raise KaggleBackendError("Kaggle duration must be 10, 60, or 300 seconds")
    root, result_dir = Path(root), Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=False)
    stage = result_dir / "submission"
    stage.mkdir()
    _copy_submission_notebook(root, stage, job_id, nonce)
    api = _api()
    try:
        progress({"state": "submitting", "execution_stage": "submission"})
        api.kernels_push(str(stage))
        # A submission is never re-run automatically. Status/download retries
        # only handle transient transport failures for this same kernel run.
        for attempt in range(MAX_STATUS_RETRIES):
            try:
                status = api.kernels_status(KERNEL_SLUG)
                status_text = str(status).lower()
                progress({"state": "running", "execution_stage": "kaggle", "kernel_status": status_text, "progress": min(0.95, 0.1 + attempt * 0.2)})
                if any(token in status_text for token in ("complete", "succeeded")):
                    break
                if any(token in status_text for token in ("error", "failed", "cancel")):
                    raise KaggleBackendError(f"Kaggle kernel ended unsuccessfully: {status}")
                time.sleep(min(30, 2 ** (attempt + 2)))
            except KaggleBackendError:
                raise
            except Exception as exc:
                if attempt == MAX_STATUS_RETRIES - 1:
                    raise KaggleBackendError(f"Kaggle status polling failed: {exc}") from exc
                time.sleep(min(30, 2 ** (attempt + 2)))
        else:
            raise KaggleBackendError("Kaggle kernel did not complete before bounded polling ended")
        download = result_dir / "download"
        download.mkdir()
        for attempt in range(MAX_STATUS_RETRIES):
            try:
                api.kernels_output(KERNEL_SLUG, path=str(download), quiet=True)
                return validate_download(download, job_id=job_id, nonce=nonce)
            except KaggleBackendError:
                raise
            except Exception as exc:
                if attempt == MAX_STATUS_RETRIES - 1:
                    raise KaggleBackendError(f"Kaggle output download failed: {exc}") from exc
                time.sleep(min(30, 2 ** (attempt + 2)))
        raise AssertionError("unreachable")
    finally:
        # Staging contains a notebook and metadata only, but clearing it also
        # ensures no credentials could ever be retained with results.
        shutil.rmtree(stage, ignore_errors=True)
