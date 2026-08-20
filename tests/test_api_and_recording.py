from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from flybrain.api import app
from flybrain.contracts import (
    BodyTelemetry,
    BrainStep,
    MotorCommand,
    SensoryFrame,
    SpikeEvent,
    TelemetryFrame,
)
from flybrain.recording import RunRecorder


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
    recorder.record(
        TelemetryFrame(
            run_id="test-run",
            state="running",
            time_s=0.05,
            sensory=SensoryFrame(time_s=0.05, looming_expansion=.2),
            brain=BrainStep(
                time_s=.05,
                backend="test-backend",
                neuron_ids=(101,),
                spikes=(SpikeEvent(101, .04),),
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
            events=({"type": "parameter_change", "time_s": .05},),
        )
    )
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
