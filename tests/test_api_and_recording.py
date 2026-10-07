from __future__ import annotations

import json
import threading
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from flybrain.api import app, offline
from flybrain.contracts import (
    BodyTelemetry,
    BrainStep,
    MotorCommand,
    SensoryFrame,
    SpikeEvent,
    TelemetryFrame,
)
from flybrain.recording import RecordingError, RunRecorder


def _sample_frame(time_s: float = 0.05) -> TelemetryFrame:
    return TelemetryFrame(
        run_id="test-run",
        state="running",
        time_s=time_s,
        sensory=SensoryFrame(time_s=time_s, looming_expansion=.2),
        brain=BrainStep(
            time_s=time_s,
            backend="test-backend",
            neuron_ids=(101,),
            spikes=(SpikeEvent(101, max(0.0, time_s - .01)),),
            rates_hz={101: 20},
            region_proxy_activity={"LO_L": 20},
            simulated_window_s=.05,
        ),
        motor=MotorCommand(forward=.2, gait="walk", contributing_neuron_ids=(101,)),
        body=BodyTelemetry(1, 2, .8, 0, 2),
        environment={"temperature_c": 25},
        simulation_speed=1,
        render_fps=10,
        memory_mb=100,
        writer_backlog=0,
        events=({"type": "parameter_change", "time_s": time_s},),
    )


def test_local_dashboard_and_capability_gate():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        report = client.get("/api/capabilities")
        assert report.status_code == 200
        assert report.json()["snapshot"] == "783"
        assert report.json()["benchmark_status"] == "no-qualified-circuit"
        assert "compound-eye RGB verified" in report.json()["mujoco"]["rendering"]
        response = client.post(
            "/api/runs",
            json={"duration_s": 5, "circuit_version": "fafb-v783-500"},
        )
        assert response.status_code == 409
        assert "five-minute" in response.json()["detail"]


def test_offline_api_preserves_legacy_defaults_and_validates_new_contract(monkeypatch):
    calls = []

    def fake_create(duration_ms, seed, **kwargs):
        if kwargs.get("backend") == "brian2_numpy" and kwargs.get("mode") == "embodied":
            raise ValueError("the historical Brian2 offline backend is neural-only")
        calls.append((duration_ms, seed, kwargs))
        return {"job_id": "offline-test", "state": "queued", **kwargs}

    monkeypatch.setattr(offline, "create", fake_create)
    with TestClient(app) as client:
        legacy = client.post("/api/offline-jobs", json={})
        assert legacy.status_code == 202
        assert calls[-1][0] == 5 and calls[-1][2]["backend"] == "brian2_numpy"

        embodied = client.post(
            "/api/offline-jobs",
            json={
                "backend": "persistent_genn",
                "mode": "embodied",
                "duration_s": 60,
                "seed": 7,
                "stimulus_events": [
                    {"time_s": 2.0, "patch": {"temperature_c": 28.0}}
                ],
            },
        )
        assert embodied.status_code == 202
        assert calls[-1][0] is None and calls[-1][2]["duration_s"] == 60
        assert calls[-1][2]["stimulus_events"][0]["time_s"] == 2.0

        assert client.post(
            "/api/offline-jobs",
            json={"backend": "kaggle_genn", "duration_s": 11},
        ).status_code == 422
        assert client.post(
            "/api/offline-jobs",
            json={"backend": "brian2_numpy", "mode": "embodied"},
        ).status_code == 409


def test_parquet_recording_and_manifest_are_complete(tmp_path: Path):
    recorder = RunRecorder(
        tmp_path / "run",
        run_id="test-run",
        config={"seed": 1},
        hashes={"data": "abc"},
        source_commits={"model": "def"},
        registry_version="test",
        citations=("https://example.test/evidence",),
        calibration={"decoder": "test"},
        seed=1,
    )
    recorder.record(_sample_frame())
    recorder.finish(
        "completed",
        performance={"simulated_seconds": .05, "lost_records": 0},
    )
    run = tmp_path / "run"
    assert pq.read_table(next(run.glob("spikes-*.parquet"))).num_rows == 1
    assert pq.read_table(next(run.glob("telemetry-*.parquet"))).num_rows == 1
    assert pq.read_table(next(run.glob("regions-*.parquet"))).num_rows == 1
    assert pq.read_table(next(run.glob("events-*.parquet"))).num_rows == 1
    manifest = json.loads((run / "run-manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["performance"]["lost_records"] == 0
    assert "capabilities" in manifest
    assert "run-manifest.json" in manifest["produced_files"]
    assert (run / "summary.csv").exists()
    assert recorder.backlog == 0


def test_async_writer_applies_bounded_blocking_backpressure(tmp_path: Path, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    original = RunRecorder._write_batch

    def slow_first_write(self, batch):
        started.set()
        if not release.wait(timeout=5):
            raise RuntimeError("test did not release writer")
        return original(self, batch)

    monkeypatch.setattr(RunRecorder, "_write_batch", slow_first_write)
    recorder = RunRecorder(
        tmp_path / "backpressure",
        run_id="test-run",
        config={},
        hashes={},
        source_commits={},
        registry_version="test",
        citations=(),
        calibration={},
        seed=1,
        batch_row_limit=1,
    )
    recorder.record(_sample_frame(.05))
    assert started.wait(timeout=2)
    recorder.record(_sample_frame(.10))
    producer = threading.Thread(target=recorder.record, args=(_sample_frame(.15),))
    producer.start()
    try:
        producer.join(timeout=.15)
        assert producer.is_alive(), "producer should block instead of dropping a full batch"
        assert recorder.backlog > 0
    finally:
        release.set()
    producer.join(timeout=5)
    assert not producer.is_alive()
    recorder.finish("completed", performance={"simulated_seconds": .15, "lost_records": 0})
    assert recorder.backlog == 0
    assert sum(pq.read_table(path).num_rows for path in (tmp_path / "backpressure").glob("telemetry-*.parquet")) == 3


def test_async_writer_failure_is_never_reported_as_success(tmp_path: Path, monkeypatch):
    def fail_write(*args, **kwargs):
        raise OSError("injected disk failure")

    monkeypatch.setattr("flybrain.recording.pq.write_table", fail_write)
    recorder = RunRecorder(
        tmp_path / "failure",
        run_id="test-run",
        config={},
        hashes={},
        source_commits={},
        registry_version="test",
        citations=(),
        calibration={},
        seed=1,
    )
    recorder.record(_sample_frame())
    with pytest.raises(RecordingError, match="injected disk failure"):
        recorder.finish(
            "completed", performance={"simulated_seconds": .05, "lost_records": 0}
        )
    manifest = json.loads((tmp_path / "failure" / "run-manifest.json").read_text())
    assert manifest["status"] == "error"
    assert any("injected disk failure" in warning for warning in manifest["warnings"])
