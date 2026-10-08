from __future__ import annotations

from hmac import compare_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping
import zipfile

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .exact_recurrence import manifest_hash
from .job_contracts import canonical_hash, safe_error_message, write_json_atomic


JOB_ID = re.compile(r"^offline-[A-Za-z0-9T_-]{8,80}$")
ROOT = Path(__file__).resolve().parents[2]
JOBS_ROOT = Path(os.environ.get("FLYBRAIN_RUNNER_JOBS", "/var/lib/flybrain/jobs"))
CIRCUIT_PATH = Path(os.environ.get("FLYBRAIN_COMPLETE_CIRCUIT", "/data/circuit_complete_v783.npz"))
TOKEN = os.environ.get("FLYBRAIN_RUNNER_TOKEN", "")


class Submission(BaseModel):
    request: dict[str, Any]
    idempotency_key: str


app = FastAPI(title="FAFB persistent embodied runner", version="1.0")
_processes: dict[str, subprocess.Popen[bytes]] = {}


def _auth(authorization: str | None = Header(default=None)) -> None:
    if not TOKEN:
        raise HTTPException(503, "runner token is not configured")
    supplied = authorization.removeprefix("Bearer ") if authorization else ""
    if not compare_digest(supplied, TOKEN):
        raise HTTPException(401, "invalid bearer token")


def _job_dir(job_id: str) -> Path:
    if not JOB_ID.fullmatch(job_id):
        raise HTTPException(400, "invalid job ID")
    return JOBS_ROOT / job_id


def _state_path(job_id: str) -> Path:
    return _job_dir(job_id) / "service-job.json"


def _read_state(job_id: str) -> dict[str, Any]:
    path = _state_path(job_id)
    if not path.exists():
        raise HTTPException(404, "job not found")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_state(job_id: str, update: Mapping[str, Any]) -> dict[str, Any]:
    path = _state_path(job_id)
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"job_id": job_id}
    current.update(dict(update))
    write_json_atomic(path, current)
    return current


def _refresh(job_id: str) -> dict[str, Any]:
    state = _read_state(job_id)
    process = _processes.get(job_id)
    output = _job_dir(job_id) / "output"
    if process is not None:
        returncode = process.poll()
        if returncode is None:
            progress_path = output / "runner-progress.json"
            progress = (
                json.loads(progress_path.read_text(encoding="utf-8"))
                if progress_path.exists()
                else {"simulated_s": 0.0, "target_s": state.get("duration_s")}
            )
            return _write_state(
                job_id,
                {
                    "state": "running",
                    "execution_stage": progress.get("execution_stage", "starting"),
                    "progress": {
                        "kind": "determinate",
                        "simulated_s": progress.get("simulated_s", 0.0),
                        "target_s": progress.get("target_s", state.get("duration_s")),
                    },
                },
            )
        _processes.pop(job_id, None)
        if returncode == 0 and (output / "job-result.json").exists():
            return _write_state(
                job_id,
                {
                    "state": "completed",
                    "execution_stage": "completed",
                    "progress": {
                        "kind": "determinate",
                        "simulated_s": state.get("duration_s"),
                        "target_s": state.get("duration_s"),
                    },
                    "result_url": f"/v1/jobs/{job_id}/result",
                },
            )
        log_path = _job_dir(job_id) / "runner.log"
        tail = ""
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        return _write_state(
            job_id,
            {"state": "error", "execution_stage": "failed", "message": safe_error_message(tail)},
        )
    if state.get("state") in {"starting", "running"}:
        if (output / "job-result.json").exists():
            return _write_state(
                job_id,
                {
                    "state": "completed",
                    "execution_stage": "completed",
                    "result_url": f"/v1/jobs/{job_id}/result",
                },
            )
        # A service restart cannot safely infer whether an orphaned GPU child
        # still owns the device. Never submit it again automatically.
        return _write_state(
            job_id,
            {
                "state": "blocked",
                "execution_stage": "restart-recovery",
                "message": "runner restarted with an unidentified active child; resubmission is forbidden",
            },
        )
    return state


@app.get("/healthz")
def health(_: None = Depends(_auth)) -> Mapping[str, Any]:
    return {
        "status": "ok",
        "recurrence_hash": manifest_hash(),
        "circuit_present": CIRCUIT_PATH.exists(),
        "active_jobs": len(_processes),
    }


@app.post("/v1/jobs")
def submit(payload: Submission, _: None = Depends(_auth)) -> Mapping[str, Any]:
    request = payload.request
    scientific = request.get("scientific", {})
    job_id = str(scientific.get("job_id", ""))
    job_dir = _job_dir(job_id)
    if payload.idempotency_key != request.get("request_hash") or canonical_hash(scientific) != request.get("request_hash"):
        raise HTTPException(422, "request or idempotency hash is invalid")
    if scientific.get("mode") != "embodied" or scientific.get("recurrence_hash") != manifest_hash():
        raise HTTPException(422, "worker accepts only matching complete embodied requests")
    existing_path = _state_path(job_id)
    if existing_path.exists():
        existing = _read_state(job_id)
        if existing.get("request_hash") != request["request_hash"]:
            raise HTTPException(409, "job ID already belongs to another request")
        return existing
    for path in (JOBS_ROOT.glob("offline-*/service-job.json") if JOBS_ROOT.exists() else ()):
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if candidate.get("state") in {"starting", "running"}:
            raise HTTPException(409, "another complete-brain worker is active")
    if not CIRCUIT_PATH.exists():
        raise HTTPException(503, "complete circuit artifact is not mounted")

    job_dir.mkdir(parents=True, exist_ok=False)
    request_path = job_dir / "request-manifest.json"
    write_json_atomic(request_path, request)
    output = job_dir / "output"
    output.mkdir()
    state = _write_state(
        job_id,
        {
            "state": "starting",
            "execution_stage": "process-start",
            "request_hash": request["request_hash"],
            "duration_s": scientific["duration_s"],
            "progress": {"kind": "determinate", "simulated_s": 0.0, "target_s": scientific["duration_s"]},
        },
    )
    log_handle = (job_dir / "runner.log").open("ab", buffering=0)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_embodied_batch.py"),
        "--request-manifest",
        str(request_path),
        "--circuit",
        str(CIRCUIT_PATH),
        "--output-dir",
        str(output),
        "--backend",
        "cuda",
        "--scientific-upgrade",
    ]
    try:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log_handle, stderr=subprocess.STDOUT)
    except Exception as exc:
        log_handle.close()
        _write_state(job_id, {"state": "error", "message": safe_error_message(exc)})
        raise HTTPException(500, "failed to start GPU worker") from exc
    log_handle.close()
    _processes[job_id] = process
    return state


@app.get("/v1/jobs/{job_id}")
def status(job_id: str, _: None = Depends(_auth)) -> Mapping[str, Any]:
    return _refresh(job_id)


@app.get("/v1/jobs/{job_id}/result")
def result(job_id: str, _: None = Depends(_auth)) -> FileResponse:
    state = _refresh(job_id)
    if state.get("state") != "completed":
        raise HTTPException(409, "job is not completed")
    job_dir = _job_dir(job_id)
    archive = job_dir / "result.zip"
    if not archive.exists():
        output = job_dir / "output"
        with zipfile.ZipFile(archive, "w", allowZip64=True) as bundle:
            for path in output.rglob("*"):
                if path.is_file():
                    bundle.write(path, path.relative_to(output), compress_type=zipfile.ZIP_STORED)
    return FileResponse(archive, media_type="application/zip", filename=f"{job_id}.zip")
