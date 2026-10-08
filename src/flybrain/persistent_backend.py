"""Provider-neutral client for an explicitly provisioned persistent GPU runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen
import zipfile

from .job_contracts import safe_error_message
from .exact_recurrence import manifest_hash
from .kaggle_backend import (
    KaggleBackendError,
    KaggleResult,
    MAX_DOWNLOAD_BYTES,
    MAX_REMOTE_WALL_SECONDS,
    validate_download,
)


class PersistentBackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class PersistentConfig:
    base_url: str
    token: str


def _config() -> PersistentConfig:
    base_url = os.environ.get("FLYBRAIN_PERSISTENT_RUNNER_URL", "").strip()
    token = os.environ.get("FLYBRAIN_PERSISTENT_RUNNER_TOKEN", "").strip()
    if not base_url:
        raise PersistentBackendError("persistent GPU runner URL is not configured")
    if not token:
        raise PersistentBackendError("persistent GPU runner token is not configured")
    if not base_url.lower().startswith("https://"):
        raise PersistentBackendError("persistent GPU runner must use HTTPS")
    return PersistentConfig(base_url.rstrip("/") + "/", token)


def _qualification_verified(root: Path) -> bool:
    path = root / "config" / "embodied_qualification_report.json"
    if not path.exists():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        from .qualification import embodied_model_identity
        current_identity = embodied_model_identity(root)
    except (OSError, ValueError):
        return False
    return bool(
        report.get("result") == "pass"
        and report.get("classification")
        in {"qualified_embodied_realtime", "qualified_embodied_batch_replay"}
        and report.get("exact_recurrence_hash") == manifest_hash()
        and report.get("graph")
        == {"neurons": 138_639, "aggregated_directed_edges": 15_091_983}
        and report.get("model_identity") == current_identity
    )


def availability(root: str | Path | None = None) -> Mapping[str, Any]:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    verified = _qualification_verified(root)
    try:
        _config()
    except PersistentBackendError as exc:
        return {"available": False, "verified": verified, "reason": str(exc)}
    return {
        "available": True,
        "verified": verified,
        "reason": (
            "runner configured and matching embodied qualification passed"
            if verified
            else "runner configured; matching embodied qualification remains required"
        ),
    }


def _request(
    config: PersistentConfig,
    method: str,
    path: str,
    *,
    body: Mapping[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[Mapping[str, Any], Mapping[str, str]]:
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        urljoin(config.base_url, path.lstrip("/")),
        data=payload,
        method=method,
        headers={
            "Authorization": f"Bearer {config.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data, dict(response.headers.items())
    except (HTTPError, URLError, OSError, ValueError) as exc:
        raise PersistentBackendError(f"persistent runner request failed: {safe_error_message(exc)}") from exc


def _download(config: PersistentConfig, url: str, destination: Path) -> None:
    request = Request(urljoin(config.base_url, url), headers={"Authorization": f"Bearer {config.token}"})
    total = 0
    try:
        with urlopen(request, timeout=120) as response, destination.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise PersistentBackendError("persistent runner output exceeds the 16 GiB safety limit")
                handle.write(chunk)
    except (HTTPError, URLError, OSError) as exc:
        raise PersistentBackendError(f"persistent runner download failed: {safe_error_message(exc)}") from exc


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        total_uncompressed = 0
        for item in bundle.infolist():
            target = (destination / item.filename).resolve()
            if destination not in target.parents and target != destination:
                raise PersistentBackendError("persistent runner archive contains an unsafe path")
            if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                raise PersistentBackendError("persistent runner archive contains a symbolic link")
            if item.file_size > MAX_DOWNLOAD_BYTES:
                raise PersistentBackendError("persistent runner archive entry exceeds the safety limit")
            total_uncompressed += item.file_size
            if total_uncompressed > MAX_DOWNLOAD_BYTES:
                raise PersistentBackendError("persistent runner archive exceeds the safety limit")
        bundle.extractall(destination)


def run_batch(
    result_dir: str | Path,
    *,
    request: Mapping[str, Any],
    progress: Callable[[Mapping[str, Any]], None],
    resume: bool = False,
) -> KaggleResult:
    config = _config()
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    scientific = request["scientific"]
    remote_id = str(scientific["job_id"])
    if not resume:
        progress({"state": "submitting", "execution_stage": "submission"})
        response, _ = _request(
            config,
            "POST",
            "/v1/jobs",
            body={"request": request, "idempotency_key": request["request_hash"]},
        )
        if str(response.get("job_id")) != remote_id:
            raise PersistentBackendError("persistent runner returned a different job identity")
    deadline = time.monotonic() + MAX_REMOTE_WALL_SECONDS
    failures = 0
    while time.monotonic() < deadline:
        try:
            response, _ = _request(config, "GET", f"/v1/jobs/{remote_id}")
            failures = 0
        except PersistentBackendError:
            failures += 1
            if failures >= 5:
                raise
            time.sleep(min(30.0, 2.0**failures))
            continue
        state = str(response.get("state", "error"))
        if state in {"error", "blocked"}:
            raise PersistentBackendError(str(response.get("message", f"persistent runner ended as {state}")))
        if state == "completed":
            result_url = response.get("result_url")
            if not result_url:
                raise PersistentBackendError("persistent runner completed without a result URL")
            break
        progress(
            {
                "state": "running" if state not in {"queued", "starting"} else state,
                "execution_stage": response.get("execution_stage", "remote"),
                "progress": response.get("progress", {"kind": "indeterminate"}),
            }
        )
        time.sleep(15.0)
    else:
        raise PersistentBackendError("persistent runner did not complete before the four-hour timeout")
    progress({"state": "downloading", "execution_stage": "download"})
    archive = result_dir / "persistent-result.zip"
    for attempt in range(5):
        try:
            _download(config, str(result_url), archive)
            break
        except PersistentBackendError as exc:
            if "download failed" not in str(exc) or attempt == 4:
                raise
            time.sleep(min(30.0, 2.0 ** (attempt + 1)))
    download = result_dir / "download"
    download.mkdir(exist_ok=True)
    _safe_extract(archive, download)
    progress({"state": "validating", "execution_stage": "validation"})
    try:
        return validate_download(download, request=request)
    except KaggleBackendError as exc:
        raise PersistentBackendError(str(exc)) from exc
