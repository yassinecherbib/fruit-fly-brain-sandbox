"""Authenticated, resumable Kaggle batch submission and strict result validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping

import numpy as np
import pyarrow.parquet as pq

from .exact_recurrence import manifest_hash
from .job_contracts import canonical_hash, safe_error_message, write_json_atomic
from .recording import file_sha256
from .replay import build_neural_replay, validate_replay_table, write_replay


KAGGLE_DURATIONS_S = frozenset({10, 60, 300})
KERNEL_SLUG = "yassinepg1/fafb-v783-exact-recurrence"
MAX_TRANSPORT_RETRIES = 5
MAX_REMOTE_WALL_SECONDS = 4 * 60 * 60
MAX_DOWNLOAD_BYTES = 16 * 1024**3
POLL_MAX_SECONDS = 60.0


class KaggleBackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class KaggleResult:
    result_dir: Path
    manifest: Mapping[str, Any]
    spike_path: Path
    replay_path: Path

    @property
    def parquet_path(self) -> Path:
        """Compatibility alias for callers created before stable replay frames."""
        return self.replay_path


def _kernel_slug() -> str:
    return os.environ.get("FLYBRAIN_KAGGLE_KERNEL", KERNEL_SLUG)


def _api() -> Any:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise KaggleBackendError("Kaggle SDK is not installed") from exc
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        raise KaggleBackendError(f"Kaggle authentication failed: {safe_error_message(exc)}") from exc
    return api


def _matching_report(root: Path, name: str) -> bool:
    path = root / "config" / name
    if not path.exists():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return report.get("result") == "pass" and report.get("exact_recurrence_hash") == manifest_hash()


def availability(root: str | Path | None = None) -> Mapping[str, Any]:
    """Return availability separately from scientific verification."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    equivalence = _matching_report(root, "genn_equivalence_report.json")
    qualification = _qualified_gpu_report(root)
    verified = equivalence and qualification
    try:
        _api()
    except KaggleBackendError as exc:
        return {"available": False, "verified": verified, "reason": str(exc)}
    reason = "matching equivalence and complete-graph reports passed" if verified else "authentication passed; matching equivalence and complete-graph reports are still required"
    return {"available": True, "verified": verified, "reason": reason}


def _qualified_gpu_report(root: Path, report: Mapping[str, Any] | None = None, gpu: Mapping[str, Any] | None = None) -> bool:
    """Unlock only measured complete-graph results from the current CUDA engine."""
    try:
        if report is None:
            report = json.loads((root / 'config/kaggle_exact_qualification.json').read_text(encoding='utf-8'))
        if gpu is None:
            gpu = json.loads((root / 'config/kaggle_cuda_equivalence.json').read_text(encoding='utf-8'))
        gpu = dict(gpu)
        digest = gpu.pop('report_hash')
        engine_hash = file_sha256(root / 'src/flybrain/genn_brain.py')
        stages = ('exact_neural_predetermined', 'exact_neural_stress_150hz', 'recorded_lossless', 'embodied_senses_decode')
        required_cases = gpu.get('required_cases', [])
        return (
            report.get('result') == gpu.get('result') == 'pass'
            and report.get('exact_recurrence_hash') == gpu.get('exact_recurrence_hash') == manifest_hash()
            # The notebook embeds text and writes LF on Linux; compare the
            # same normalized source across Windows Git line-ending settings.
            and report.get('probe_source_sha256') == hashlib.sha256(
                (root / 'scripts/kaggle_exact_recurrence_probe.py').read_text(encoding='utf-8').encode('utf-8')).hexdigest()
            and report.get('genn_backend_code_sha256') == gpu.get('artifacts', {}).get('genn_backend_code_sha256') == engine_hash
            and canonical_hash(gpu) == digest
            and gpu.get('environment', {}).get('genn_backend') == 'cuda'
            and gpu.get('environment', {}).get('connectivity_layout') == 'compact_csr'
            and len(required_cases) == 8
            and {row['name'] for row in gpu['cases'] if row.get('status') == 'pass'} == set(required_cases)
            and report.get('graph', {}).get('neurons') == 138_639
            and report.get('graph', {}).get('aggregated_directed_edges') == 15_091_983
            and report.get('gates', {}).get('proceed_to_embodied_benchmark') is True
            and all(report.get('stages', {}).get(name, {}).get('status') == 'pass' for name in stages)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _copy_submission_notebook(root: Path, stage: Path, request: Mapping[str, Any]) -> None:
    from .kaggle_notebook import build_notebook
    source = root / "notebooks" / "kaggle_exact_recurrence.ipynb"
    scientific = request["scientific"]
    notebook = build_notebook(root)
    embedded_request = json.dumps(request, sort_keys=True)
    request_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import json\n",
            "from pathlib import Path\n",
            f"request = json.loads({embedded_request!r})\n",
            "Path('/kaggle/working/request-manifest.json').write_text(json.dumps(request, indent=2), encoding='utf-8')\n",
        ],
    }
    notebook["cells"].insert(2, request_cell)
    run_cell = next(
        cell
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and "%run /kaggle/working/kaggle_exact_recurrence_probe.py" in "".join(cell.get("source", []))
    )
    run_cell["source"] = [
        "%run /kaggle/working/kaggle_exact_recurrence_probe.py "
        f"--skip-install --workdir /kaggle/working/flybrain-exact-recurrence --duration-s {int(scientific['duration_s'])} "
        f"--seed {int(scientific['seed'])} --request-manifest /kaggle/working/request-manifest.json\n"
    ]
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "from pathlib import Path\n",
                "proof = {\n",
                f"  'job_id': {scientific['job_id']!r}, 'nonce': {scientific['nonce']!r},\n",
                f"  'request_hash': {request['request_hash']!r}, 'exact_recurrence_hash': {manifest_hash()!r}\n",
                "}\n",
                "Path('/kaggle/working/flybrain-exact-recurrence/job-result.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')\n",
            ],
        }
    )
    (stage / source.name).write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    metadata = {
        "id": _kernel_slug(),
        # Kaggle derives the published kernel slug from this title. Keep it
        # aligned with the configured ID so a submission can be polled and
        # recovered after an API restart.
        "title": "FAFB v783 exact recurrence",
        "code_file": source.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaP100",
    }
    write_json_atomic(stage / "kernel-metadata.json", metadata)


def _find_output(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidates = list(root.rglob(name))
        if candidates:
            return candidates[0]
    raise KaggleBackendError(f"Kaggle output is missing one of: {', '.join(names)}")


def _download_size(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
            if total > MAX_DOWNLOAD_BYTES:
                raise KaggleBackendError("Kaggle output exceeds the configured 16 GiB safety limit")
    return total


def validate_download(
    download_dir: Path,
    *,
    request: Mapping[str, Any],
    research_only: bool = False,
) -> KaggleResult:
    """Validate identity, hashes, timestamps, exact rows, and replay schema."""
    _download_size(download_dir)
    scientific = request["scientific"]
    proof_path = _find_output(download_dir, ("job-result.json",))
    report_path = _find_output(download_dir, ("exact-recurrence-report.json",))
    try:
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KaggleBackendError(f"Kaggle output JSON is malformed: {safe_error_message(exc)}") from exc
    if report.get("result") != "pass" and not (research_only and report.get("result") == "fail" and scientific.get("mode") == "embodied"):
        raise KaggleBackendError("Kaggle scientific report did not pass every applicable gate")
    try:
        request_created = datetime.fromisoformat(str(request["created_at_utc"]))
        started_at = datetime.fromisoformat(str(report["started_at_utc"]))
        completed_at = datetime.fromisoformat(str(report["completed_at_utc"]))
        if any(value.tzinfo is None for value in (request_created, started_at, completed_at)):
            raise ValueError("timezone is missing")
        now = datetime.now(timezone.utc)
        if started_at > completed_at or started_at < request_created.astimezone(timezone.utc) - timedelta(minutes=5):
            raise ValueError("report interval is stale or reversed")
        if completed_at > now + timedelta(minutes=5):
            raise ValueError("completion is in the future")
    except (KeyError, TypeError, ValueError) as exc:
        raise KaggleBackendError("Kaggle report timestamps are missing or invalid") from exc
    if proof.get("job_id") != scientific["job_id"] or proof.get("nonce") != scientific["nonce"]:
        raise KaggleBackendError("stale or foreign Kaggle output was rejected")
    if proof.get("request_hash") != request["request_hash"] or report.get("request_hash") != request["request_hash"]:
        raise KaggleBackendError("Kaggle output does not match the submitted request manifest")
    if canonical_hash(scientific) != request["request_hash"]:
        raise KaggleBackendError("local request manifest integrity check failed")
    if proof.get("exact_recurrence_hash") != manifest_hash() or report.get("exact_recurrence_hash") != manifest_hash():
        raise KaggleBackendError("Kaggle output uses a different exact recurrence")
    if report.get("job_id") != scientific["job_id"] or report.get("nonce") != scientific["nonce"]:
        raise KaggleBackendError("Kaggle report identity does not match the request")
    if int(report.get("requested_duration_s", -1)) != int(scientific["duration_s"]) or int(report.get("seed", -1)) != int(scientific["seed"]):
        raise KaggleBackendError("Kaggle report duration or seed does not match the request")
    graph = report.get("graph", {})
    if int(graph.get("neurons", 0)) != 138_639 or int(graph.get("aggregated_directed_edges", 0)) != 15_091_983:
        raise KaggleBackendError("Kaggle report does not describe the required full graph")
    expected_hashes = scientific.get("dataset_hashes", {})
    reported_hashes = graph.get("sha256", {})
    # The request records the application's artifact identifiers while the
    # self-contained Kaggle probe records the upstream artifact paths.  Match
    # their immutable digests, not those provider-specific labels.
    if expected_hashes:
        expected_values = {str(value) for value in expected_hashes.values()}
        if not isinstance(reported_hashes, Mapping) or not reported_hashes or not {
            str(value) for value in reported_hashes.values()
        }.issubset(expected_values):
            raise KaggleBackendError("Kaggle graph dataset hashes do not match the request")
    spike_path = _find_output(download_dir, ("exact-recurrence-spikes.parquet", "spikes.parquet"))
    try:
        table = pq.read_table(spike_path)
    except Exception as exc:
        raise KaggleBackendError(f"spike Parquet is malformed: {safe_error_message(exc)}") from exc
    if not {"time_s", "neuron_index", "flywire_id"}.issubset(table.column_names):
        raise KaggleBackendError("spike Parquet schema is invalid")
    times = np.asarray(table.column("time_s").to_numpy(zero_copy_only=False), dtype=np.float64)
    if len(times) and (not np.isfinite(times).all() or np.any(times < 0) or np.any(times >= float(scientific["duration_s"]))):
        raise KaggleBackendError("spike Parquet contains invalid timestamps")
    timesteps = np.rint(times / 0.0001).astype(np.int64)
    if len(times) and np.max(np.abs(times - timesteps * 0.0001)) > 1e-9:
        raise KaggleBackendError("spike Parquet timestamps are not aligned to integer timesteps")
    pairs = list(zip(timesteps.tolist(), table.column("flywire_id").to_pylist()))
    if len(pairs) != len(set(pairs)):
        raise KaggleBackendError("spike Parquet contains duplicate timestep/neuron rows")
    recording = report.get("stages", {}).get("recorded_lossless", {})
    if int(recording.get("spikes", -1)) != table.num_rows:
        raise KaggleBackendError("spike Parquet row count does not match the recording report")
    if int(recording.get("cumulative_spike_counter", -1)) != table.num_rows:
        raise KaggleBackendError("recorded rows do not equal the cumulative neuron spike counter")
    expected_spike_hash = report.get("artifacts", {}).get("spikes_sha256")
    if expected_spike_hash and expected_spike_hash != file_sha256(spike_path):
        raise KaggleBackendError("spike artifact hash does not match the scientific report")
    replay_path = download_dir / "replay-frames.parquet"
    if scientific.get("mode") == "embodied":
        validation = report.get("validation", {})
        required_gates = {
            "lossless_rows",
            "camera_valid",
            "physics_valid",
            "gait_valid",
            "motor_causality_valid",
            "disconnected_neutral_valid",
            "real_flygym_body",
            "host_memory_below_10_gb",
            "gpu_memory_below_14_gb",
        }
        if research_only:
            # An intact recorded failed experiment is useful evidence. This
            # path never qualifies the backend or changes the original report.
            required_gates = {"lossless_rows", "real_flygym_body", "motor_causality_valid", "disconnected_neutral_valid"}
        if any(validation.get(gate) is not True for gate in required_gates):
            raise KaggleBackendError("embodied output failed one or more production validation gates")
        if not replay_path.exists():
            raise KaggleBackendError("embodied output is missing control-window replay frames")
        replay = pq.read_table(replay_path)
        try:
            validate_replay_table(replay)
        except ValueError as exc:
            raise KaggleBackendError(f"embodied replay schema is invalid: {exc}") from exc
        expected_frames = int(round(float(scientific["duration_s"]) / 0.05))
        if replay.num_rows != expected_frames:
            raise KaggleBackendError("embodied replay does not contain every control window")
        if any(value != "embodied" for value in replay.column("mode").to_pylist()):
            raise KaggleBackendError("embodied replay contains a foreign mode")
        if any(value != request["request_hash"] for value in replay.column("manifest_id").to_pylist()):
            raise KaggleBackendError("embodied replay manifest identity is stale")
        replay_pairs: list[tuple[int, str]] = []
        for value in replay.column("brain_json").to_pylist():
            for spike in json.loads(value).get("spikes", []):
                replay_pairs.append((int(spike["timestep"]), str(spike["flywire_id"])))
        scientific_pairs = [(int(step), str(neuron_id)) for step, neuron_id in pairs]
        if sorted(replay_pairs) != sorted(scientific_pairs):
            raise KaggleBackendError("embodied replay spikes do not match the lossless spike artifact")
        for key, path in (
            ("replay_sha256", replay_path),
            ("camera_trace_sha256", download_dir / "camera-trace.parquet"),
        ):
            expected = report.get("artifacts", {}).get(key)
            if not expected or not path.exists() or file_sha256(path) != expected:
                raise KaggleBackendError(f"embodied {key} is missing or has a hash mismatch")
    else:
        required_stages = {
            "exact_neural_predetermined",
            "exact_neural_stress_150hz",
            "recorded_lossless",
            "embodied_senses_decode",
        }
        stages = report.get("stages", {})
        if any(stages.get(name, {}).get("status") != "pass" for name in required_stages):
            raise KaggleBackendError("Kaggle neural output failed a required measurement stage")
        replay = build_neural_replay(
            table,
            duration_s=float(scientific["duration_s"]),
            manifest_id=request["request_hash"],
            seed=int(scientific["seed"]),
        )
        write_replay(replay, replay_path)
    manifest = {"proof": proof, "report": report, "request": request, "download_bytes": _download_size(download_dir),
                "validation_scope": "research_integrity" if research_only else "production"}
    write_json_atomic(download_dir / "validated-result.json", manifest)
    return KaggleResult(download_dir, manifest, spike_path, replay_path)


def _status_text(status: object) -> str:
    if isinstance(status, Mapping):
        return str(status.get("status") or status.get("state") or status).lower()
    return str(getattr(status, 'status', None) or getattr(status, 'state', None) or status).lower()


def run_batch(
    root: str | Path,
    result_dir: str | Path,
    *,
    request: Mapping[str, Any],
    progress: Callable[[Mapping[str, Any]], None],
    resume: bool = False,
) -> KaggleResult:
    """Submit once or resume the identified submission, then validate its output."""
    scientific = request["scientific"]
    duration_s = int(scientific["duration_s"])
    if duration_s not in KAGGLE_DURATIONS_S:
        raise KaggleBackendError("Kaggle duration must be 10, 60, or 300 seconds")
    root, result_dir = Path(root), Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    api = _api()
    stage = result_dir / "submission"
    if not resume:
        if stage.exists():
            raise KaggleBackendError("submission staging already exists; refusing to submit twice")
        stage.mkdir()
        _copy_submission_notebook(root, stage, request)
        try:
            progress({"state": "submitting", "execution_stage": "submission", "progress": {"kind": "indeterminate", "simulated_s": 0.0, "target_s": duration_s}})
            submission = api.kernels_push(str(stage))
            progress({"state": "starting", "execution_stage": "remote-start", "kernel_slug": _kernel_slug(), "submission": safe_error_message(submission, 500)})
        except Exception as exc:
            raise KaggleBackendError(f"Kaggle submission failed: {safe_error_message(exc)}") from exc
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    else:
        progress({"state": "starting", "execution_stage": "resume", "kernel_slug": _kernel_slug(), "message": "Resuming the existing Kaggle submission; no new GPU run was created."})

    deadline = time.monotonic() + MAX_REMOTE_WALL_SECONDS
    transport_failures = 0
    poll_attempt = 0
    while time.monotonic() < deadline:
        try:
            status = api.kernels_status(_kernel_slug())
            status_text = _status_text(status)
            transport_failures = 0
            progress({"state": "running", "execution_stage": "remote", "kernel_status": status_text, "progress": {"kind": "indeterminate", "simulated_s": None, "target_s": duration_s}})
            if any(token in status_text for token in ("complete", "succeeded")):
                break
            if any(token in status_text for token in ("error", "failed", "cancel")):
                raise KaggleBackendError(f"Kaggle kernel ended unsuccessfully: {safe_error_message(status)}")
            poll_attempt += 1
            time.sleep(min(POLL_MAX_SECONDS, 5.0 * (1.45 ** min(poll_attempt, 8))))
        except KaggleBackendError:
            raise
        except Exception as exc:
            transport_failures += 1
            if transport_failures >= MAX_TRANSPORT_RETRIES:
                raise KaggleBackendError(f"Kaggle status polling failed: {safe_error_message(exc)}") from exc
            time.sleep(min(30.0, 2.0**transport_failures))
    else:
        raise KaggleBackendError("Kaggle kernel did not complete before the four-hour timeout")

    download = result_dir / "download"
    download.mkdir(exist_ok=True)
    progress({"state": "downloading", "execution_stage": "download", "progress": {"kind": "indeterminate", "simulated_s": duration_s, "target_s": duration_s}})
    for attempt in range(MAX_TRANSPORT_RETRIES):
        try:
            # Fetch scientific artifacts only; upstream clones and raw datasets
            # in /kaggle/working are not needed for validation or replay.
            try:
                api.kernels_output(_kernel_slug(), path=str(download), quiet=True, page_size=200,
                    file_pattern=r"(?:^|/)(?:exact-recurrence-(?:report\.json|spikes\.parquet|timings\.csv)|job-result\.json|cuda-equivalence\.json|request-manifest\.json)$")
            except UnicodeEncodeError:
                # Kaggle's SDK writes an optional text log using Windows'
                # legacy encoding after downloading the binary artifacts.
                # Mandatory files must still pass all scientific checks below.
                pass
            progress({"state": "validating", "execution_stage": "validation", "progress": {"kind": "determinate", "simulated_s": duration_s, "target_s": duration_s}})
            return validate_download(download, request=request)
        except KaggleBackendError:
            raise
        except Exception as exc:
            if attempt == MAX_TRANSPORT_RETRIES - 1:
                raise KaggleBackendError(f"Kaggle output download failed: {safe_error_message(exc)}") from exc
            time.sleep(min(30.0, 2.0 ** (attempt + 1)))
    raise AssertionError("unreachable")
