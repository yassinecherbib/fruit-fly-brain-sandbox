from __future__ import annotations

import asyncio
import json
import queue
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .capabilities import build_capability_report
from .contracts import jsonable
from .runtime import OfflineJobManager, RunManager
from . import research_replay


ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "flybrain" / "static"
LOCAL_CLIENTS = {"127.0.0.1", "::1", "testclient"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StimulusRequest(StrictModel):
    odor_type: str = "vinegar"
    odor_x_mm: float = 18.0
    odor_y_mm: float = 0.0
    odor_radius_mm: float = Field(12.0, ge=0.1, le=1000)
    odor_intensity: float = Field(0.7, ge=0, le=1)
    odor_diffusion: float = Field(0.8, ge=0.01, le=10)
    odor_decay: float = Field(0.01, ge=0, le=1)
    threat_size_deg: float = Field(12.0, ge=0.1, le=170)
    threat_speed_mm_s: float = Field(6.0, ge=0, le=1000)
    threat_trajectory: Literal["crossing", "approach", "orbit", "pursuit"] = "crossing"
    temperature_c: float = Field(25.0, ge=5, le=45)


class RunRequest(StrictModel):
    locomotion: Literal["walk", "flight"] = "walk"
    mode: Literal["live-reduced"] = "live-reduced"
    duration_s: float = Field(60.0, ge=0.05, le=86400)
    seed: int = Field(0, ge=0)
    circuit_version: str = "fafb-v783-500"
    backend: Literal["numpy", "cython"] = "cython"
    control_window_ms: float = Field(50.0, ge=1, le=1000)
    display_fps: float = Field(10.0, ge=1, le=20)
    recording_policy: Literal["required", "summary", "off"] = "required"
    stimulus: StimulusRequest = Field(default_factory=StimulusRequest)
    background_rate_hz: float = Field(2.0, ge=0, le=1000)
    lesions: list[str] = Field(default_factory=list)
    brain_output_connected: bool = True
    runtime_policy: Literal["interactive_realtime", "scientific_unbounded"] = "interactive_realtime"
    motor_timescale_s: float = Field(.15, ge=.001, le=10)
    background_policy: Literal["exclude_outputs", "legacy_uniform"] = "exclude_outputs"


class EnvironmentPatch(StrictModel):
    odor_type: str | None = None
    odor_x_mm: float | None = None
    odor_y_mm: float | None = None
    odor_radius_mm: float | None = Field(None, ge=0.1, le=1000)
    odor_intensity: float | None = Field(None, ge=0, le=1)
    odor_diffusion: float | None = Field(None, ge=0.01, le=10)
    odor_decay: float | None = Field(None, ge=0, le=1)
    threat_size_deg: float | None = Field(None, ge=0.1, le=170)
    threat_speed_mm_s: float | None = Field(None, ge=0, le=1000)
    threat_trajectory: Literal["crossing", "approach", "orbit", "pursuit"] | None = None
    temperature_c: float | None = Field(None, ge=5, le=45)


class OfflineRequest(StrictModel):
    backend: Literal["brian2_numpy", "kaggle_genn", "persistent_genn"] = "brian2_numpy"
    mode: Literal["neural", "embodied"] = "neural"
    duration_ms: Literal[5, 10, 25, 50] | None = None
    duration_s: Literal[10, 60, 300] | None = None
    seed: int = Field(0, ge=0)
    stimulus: StimulusRequest | None = None
    stimulus_events: list["StimulusEventRequest"] = Field(default_factory=list)


class StimulusEventRequest(StrictModel):
    time_s: float = Field(ge=0)
    patch: EnvironmentPatch


OfflineRequest.model_rebuild()


app = FastAPI(
    title="FAFB v783 walking sandbox",
    version="0.1.0",
    docs_url="/api/docs",
    redoc_url=None,
)


@app.get("/api/flight-model")
def flight_model():
    path = STATIC / "flight-model.json.gz"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="flight geometry unavailable")
    return FileResponse(path, media_type="application/json", headers={"Content-Encoding": "gzip"})
runs = RunManager(ROOT)
offline = OfflineJobManager(ROOT, runs)
runs.external_busy = offline.has_active_worker
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def local_only(request: Request, call_next):
    client = request.client.host if request.client else ""
    if client not in LOCAL_CLIENTS:
        return JSONResponse({"detail": "this scientific sandbox is local-only"}, status_code=403)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/capabilities")
def capabilities() -> Any:
    return jsonable(build_capability_report(ROOT))


@app.get("/api/neuropil-layout")
def neuropil_layout() -> Any:
    return json.loads((ROOT / "config" / "neuropil_layout.json").read_text(encoding="utf-8"))


@app.get("/api/research-recording")
def research_recording_status() -> Any:
    return research_replay.status(ROOT)


@app.get("/api/research-recording/frames")
def research_recording_frames(cursor: int = Query(0,ge=0), limit: int = Query(20,ge=1,le=20), seek_s: float | None = Query(None,ge=0)) -> Any:
    try:
        return research_replay.frames(ROOT,cursor,limit,seek_s)
    except (ValueError,OSError) as exc:
        raise HTTPException(status_code=409,detail=str(exc)) from exc


@app.post("/api/runs", status_code=202)
def create_run(request: RunRequest) -> Any:
    try:
        return runs.create(request.model_dump(exclude_none=True))
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.patch("/api/runs/{run_id}/environment")
def patch_environment(run_id: str, request: EnvironmentPatch) -> Any:
    try:
        values = request.model_dump(exclude_none=True)
        if not values:
            raise ValueError("environment patch is empty")
        return runs.send(run_id, {"type": "environment", "values": values})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="run not found") from exc
    except (queue.Full, ValueError) as exc:  # type: ignore[name-defined]
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _lifecycle(run_id: str, action: str) -> Any:
    try:
        return runs.send(run_id, {"type": action})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="run not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/pause")
def pause_run(run_id: str) -> Any:
    return _lifecycle(run_id, "pause")


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str) -> Any:
    return _lifecycle(run_id, "resume")


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> Any:
    return _lifecycle(run_id, "stop")


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> Any:
    try:
        return runs.poll(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="run not found") from exc


@app.get("/api/runs")
def list_runs() -> Any:
    return {"runs": [runs.poll(run_id) for run_id in reversed(list(runs.runs))]}


@app.post("/api/offline-jobs", status_code=202)
def create_offline_job(request: OfflineRequest) -> Any:
    try:
        # Omitted fields retain the historical 5 ms local Brian2 behavior.
        duration_ms = 5 if request.backend == "brian2_numpy" and request.duration_ms is None else request.duration_ms
        return offline.create(
            duration_ms,
            request.seed,
            backend=request.backend,
            mode=request.mode,
            duration_s=request.duration_s,
            stimulus=(request.stimulus or StimulusRequest()).model_dump(),
            stimulus_events=tuple(
                {
                    "time_s": event.time_s,
                    "patch": event.patch.model_dump(exclude_none=True),
                }
                for event in request.stimulus_events
            ),
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/offline-jobs/{job_id}")
def get_offline_job(job_id: str) -> Any:
    try:
        return offline.poll(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="offline job not found") from exc


@app.get("/api/offline-jobs")
def list_offline_jobs() -> Any:
    return offline.list()


@app.get("/api/offline-jobs/{job_id}/frames")
def get_offline_frames(
    job_id: str,
    cursor: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=500),
    seek_s: float | None = Query(None, ge=0),
) -> Any:
    try:
        return jsonable(offline.frames(job_id, cursor, limit, seek_s=seek_s))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="offline job not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.websocket("/ws/runs/{run_id}")
async def run_socket(websocket: WebSocket, run_id: str) -> None:
    client = websocket.client.host if websocket.client else ""
    if client not in LOCAL_CLIENTS:
        await websocket.close(code=1008, reason="local-only")
        return
    await websocket.accept()
    try:
        while True:
            try:
                snapshot = runs.poll(run_id)
            except KeyError:
                await websocket.send_json({"type": "error", "message": "run not found"})
                await websocket.close(code=1008)
                return
            await websocket.send_json(snapshot)
            if snapshot["state"] in {"completed", "stopped", "error"}:
                return
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        return
