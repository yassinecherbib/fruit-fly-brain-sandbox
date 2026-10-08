from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pyarrow as pa
import pytest
import numpy as np

from flybrain.adapters import DescendingDecoder, SensoryEncoder
from flybrain.contracts import BodyTelemetry, BrainStep, SpikeEvent, StimulusSettings
from flybrain.embodied import EmbodiedBatchRunner
from flybrain.exact_recurrence import manifest_hash
from flybrain.job_contracts import (
    build_request_manifest,
    canonical_hash,
    create_job_manifest,
    read_job_manifest,
    safe_error_message,
    update_job_manifest,
    write_json_atomic,
)
from flybrain.kaggle_backend import KaggleBackendError, validate_download
from flybrain import kaggle_backend
from flybrain.persistent_backend import PersistentBackendError, _safe_extract, availability as persistent_availability
from flybrain.qualification import classify_embodied_runs
from flybrain.replay import build_neural_replay, read_replay_page, write_replay
from flybrain.recording import RunRecorder, file_sha256


DATASET_HASHES = {
    "data/2025_Completeness_783.csv": "52b0ac6094cd32c546f8d4c341e094376f48f4e791f8db9b166de5dff8199ea4",
    "data/2025_Connectivity_783.parquet": "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347",
}


def request_manifest(*, duration_s: int = 10) -> dict:
    return build_request_manifest(
        job_id="offline-test",
        nonce="nonce-1",
        backend="kaggle_genn",
        mode="neural",
        duration_s=duration_s,
        seed=7,
        stimulus={"temperature_c": 25.0},
        stimulus_events=(
            {"time_s": 1.0, "patch": {"temperature_c": 28.0}},
            {"time_s": 2.0, "patch": {"odor_intensity": 0.3}},
        ),
        dataset_hashes=DATASET_HASHES,
        code_version="test-code",
    )


def test_request_manifest_is_canonical_and_schedule_is_ordered() -> None:
    first = request_manifest()
    second = request_manifest()
    assert first["request_hash"] == second["request_hash"]
    assert first["request_hash"] == canonical_hash(first["scientific"])
    assert first["scientific"]["recurrence_hash"] == manifest_hash()
    with pytest.raises(ValueError, match="ordered"):
        build_request_manifest(
            job_id="bad",
            nonce="bad",
            backend="kaggle_genn",
            mode="neural",
            duration_s=10,
            seed=1,
            stimulus={},
            stimulus_events=(
                {"time_s": 2.0, "patch": {"temperature_c": 28}},
                {"time_s": 1.0, "patch": {"temperature_c": 29}},
            ),
            dataset_hashes=DATASET_HASHES,
            code_version="test",
        )


def test_durable_job_manifest_records_state_transitions(tmp_path: Path) -> None:
    manifest = create_job_manifest(request_manifest())
    path = tmp_path / "job-manifest.json"
    write_json_atomic(path, manifest)
    updated = update_job_manifest(path, {"state": "running", "execution_stage": "remote"})
    completed = update_job_manifest(path, {"state": "completed", "execution_stage": "validated"})
    assert updated["state"] == "running"
    assert completed["state"] == "completed"
    assert [event["state"] for event in completed["events"]] == ["queued", "running", "completed"]
    assert read_job_manifest(path)["request"]["request_hash"] == request_manifest()["request_hash"]


def test_error_sanitization_removes_secrets_and_home() -> None:
    value = f"token=abc123 password:letmein {Path.home()}"
    safe = safe_error_message(value)
    assert "abc123" not in safe and "letmein" not in safe
    assert str(Path.home()) not in safe


def test_replay_frames_are_windowed_seekable_and_lossless(tmp_path: Path) -> None:
    spikes = pa.table(
        {
            "time_s": [0.0001, 0.0499, 0.0500, 0.1499],
            "flywire_id": ["720575940000000001", "720575940000000002", "720575940000000001", "720575940000000003"],
        }
    )
    table = build_neural_replay(spikes, duration_s=0.2, manifest_id="manifest", seed=3)
    path = write_replay(table, tmp_path / "replay.parquet")
    first = read_replay_page(path, cursor=0, limit=2)
    sought = read_replay_page(path, cursor=0, limit=1, seek_s=0.11)
    assert first["total_frames"] == 4
    assert [len(frame["brain"]["spikes"]) for frame in first["frames"]] == [2, 1]
    assert first["frames"][0]["brain"]["spikes"][0]["flywire_id"] == "720575940000000001"
    assert sought["cursor"] == 2 and sought["frames"][0]["frame_index"] == 2


def _write_valid_remote_output(root: Path, request: dict) -> None:
    scientific = request["scientific"]
    proof = {
        "job_id": scientific["job_id"],
        "nonce": scientific["nonce"],
        "request_hash": request["request_hash"],
        "exact_recurrence_hash": manifest_hash(),
    }
    report = {
        "result": "pass",
        "started_at_utc": request["created_at_utc"],
        "completed_at_utc": request["created_at_utc"],
        "job_id": scientific["job_id"],
        "nonce": scientific["nonce"],
        "request_hash": request["request_hash"],
        "exact_recurrence_hash": manifest_hash(),
        "requested_duration_s": scientific["duration_s"],
        "seed": scientific["seed"],
        "graph": {
            "neurons": 138_639,
            "aggregated_directed_edges": 15_091_983,
            "sha256": DATASET_HASHES,
        },
        "stages": {
            "exact_neural_predetermined": {"status": "pass"},
            "exact_neural_stress_150hz": {"status": "pass"},
            "recorded_lossless": {"status": "pass", "spikes": 2, "cumulative_spike_counter": 2},
            "embodied_senses_decode": {"status": "pass"},
        },
    }
    (root / "job-result.json").write_text(json.dumps(proof), encoding="utf-8")
    (root / "exact-recurrence-report.json").write_text(json.dumps(report), encoding="utf-8")
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table(
            {
                "time_s": [0.0001, 0.0501],
                "neuron_index": [0, 1],
                "flywire_id": ["720575940000000001", "720575940000000002"],
            }
        ),
        root / "exact-recurrence-spikes.parquet",
    )
    report["artifacts"] = {
        "spikes_sha256": file_sha256(root / "exact-recurrence-spikes.parquet")
    }
    (root / "exact-recurrence-report.json").write_text(json.dumps(report), encoding="utf-8")


def test_remote_validation_builds_replay_and_rejects_stale_identity(tmp_path: Path) -> None:
    request = request_manifest()
    _write_valid_remote_output(tmp_path, request)
    result = validate_download(tmp_path, request=request)
    assert result.replay_path.exists()
    assert read_replay_page(result.replay_path, cursor=0, limit=1)["frames"]
    proof_path = tmp_path / "job-result.json"
    proof = json.loads(proof_path.read_text())
    proof["nonce"] = "foreign"
    proof_path.write_text(json.dumps(proof))
    with pytest.raises(KaggleBackendError, match="stale or foreign"):
        validate_download(tmp_path, request=request)


def test_research_recording_keeps_failed_gait_unqualified_and_checks_integrity(tmp_path):
    import pyarrow.parquet as pq
    request = request_manifest()
    request["scientific"]["mode"] = "embodied"
    request["request_hash"] = canonical_hash(request["scientific"])
    _write_valid_remote_output(tmp_path, request)
    spikes = pq.read_table(tmp_path / "exact-recurrence-spikes.parquet")
    replay = build_neural_replay(spikes,duration_s=10,manifest_id=request["request_hash"],seed=7)
    replay = replay.set_column(replay.schema.get_field_index("mode"),"mode",pa.array(["embodied"]*200))
    write_replay(replay,tmp_path / "replay-frames.parquet")
    pq.write_table(pa.table({"frame_index": list(range(200))}),tmp_path / "camera-trace.parquet")
    report_path = tmp_path / "exact-recurrence-report.json"
    report = json.loads(report_path.read_text())
    report["result"] = "fail"
    report["validation"] = {key: True for key in ("lossless_rows","camera_valid","physics_valid","motor_causality_valid","disconnected_neutral_valid","real_flygym_body","host_memory_below_10_gb","gpu_memory_below_14_gb")}
    report["validation"]["gait_valid"] = False
    report["artifacts"].update({"replay_sha256":file_sha256(tmp_path / "replay-frames.parquet"),"camera_trace_sha256":file_sha256(tmp_path / "camera-trace.parquet")})
    report_path.write_text(json.dumps(report))
    with pytest.raises(KaggleBackendError,match="did not pass"):
        validate_download(tmp_path,request=request)
    result = validate_download(tmp_path,request=request,research_only=True)
    assert result.manifest["validation_scope"] == "research_integrity"
    assert result.manifest["report"]["result"] == "fail"
    report["artifacts"]["replay_sha256"] = "0"*64
    report_path.write_text(json.dumps(report))
    with pytest.raises(KaggleBackendError,match="hash mismatch"):
        validate_download(tmp_path,request=request,research_only=True)


def test_remote_validation_rejects_timestamp_hash_counter_schema_and_range(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    mutations = ("timestamp", "hash", "counter", "schema", "range")
    for mutation in mutations:
        root = tmp_path / mutation
        root.mkdir()
        request = request_manifest()
        _write_valid_remote_output(root, request)
        report_path = root / "exact-recurrence-report.json"
        report = json.loads(report_path.read_text())
        if mutation == "timestamp":
            report["completed_at_utc"] = "not-a-timestamp"
        elif mutation == "hash":
            report["artifacts"]["spikes_sha256"] = "0" * 64
        elif mutation == "counter":
            report["stages"]["recorded_lossless"]["cumulative_spike_counter"] = 1
        elif mutation == "schema":
            pq.write_table(pa.table({"time_s": [0.1]}), root / "exact-recurrence-spikes.parquet")
            report["artifacts"]["spikes_sha256"] = file_sha256(root / "exact-recurrence-spikes.parquet")
        elif mutation == "range":
            pq.write_table(
                pa.table(
                    {
                        "time_s": [10.0],
                        "neuron_index": [0],
                        "flywire_id": ["720575940000000001"],
                    }
                ),
                root / "exact-recurrence-spikes.parquet",
            )
            report["stages"]["recorded_lossless"].update(
                {"spikes": 1, "cumulative_spike_counter": 1}
            )
            report["artifacts"]["spikes_sha256"] = file_sha256(root / "exact-recurrence-spikes.parquet")
        report_path.write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(KaggleBackendError):
            validate_download(root, request=request)


def test_remote_validation_rejects_oversized_and_unsafe_archives(tmp_path: Path, monkeypatch) -> None:
    oversized = tmp_path / "oversized"
    oversized.mkdir()
    (oversized / "payload.bin").write_bytes(b"123456789")
    monkeypatch.setattr(kaggle_backend, "MAX_DOWNLOAD_BYTES", 8)
    with pytest.raises(KaggleBackendError, match="exceeds"):
        validate_download(oversized, request=request_manifest())

    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.txt", "unsafe")
    with pytest.raises(PersistentBackendError, match="unsafe path"):
        _safe_extract(archive, tmp_path / "extract")


def test_persistent_capability_requires_matching_checked_in_report(tmp_path: Path, monkeypatch) -> None:
    import shutil
    from flybrain.qualification import embodied_model_identity
    monkeypatch.setenv("FLYBRAIN_PERSISTENT_RUNNER_URL", "https://runner.example.test")
    monkeypatch.setenv("FLYBRAIN_PERSISTENT_RUNNER_TOKEN", "test-token")
    (tmp_path / "config").mkdir()
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "src", tmp_path / "src")
    (tmp_path / "scripts").mkdir()
    shutil.copy(root / "scripts/run_embodied_batch.py", tmp_path / "scripts/run_embodied_batch.py")
    shutil.copy(root / "config/populations.json", tmp_path / "config/populations.json")
    assert persistent_availability(tmp_path)["verified"] is False
    report = {
        "result": "pass",
        "classification": "qualified_embodied_batch_replay",
        "exact_recurrence_hash": manifest_hash(),
        "graph": {"neurons": 138_639, "aggregated_directed_edges": 15_091_983},
        "model_identity": embodied_model_identity(tmp_path),
    }
    (tmp_path / "config" / "embodied_qualification_report.json").write_text(json.dumps(report))
    available = persistent_availability(tmp_path)
    assert available["available"] is True and available["verified"] is True
    (tmp_path / "config/populations.json").write_text("changed registry")
    assert persistent_availability(tmp_path)["verified"] is False


def test_qualification_classifies_batch_replay_realtime_and_blocked() -> None:
    base = {
        "simulated_seconds": 300,
        "lost_records": 0,
        "duplicate_records": 0,
        "hashes_valid": True,
        "output_reproducible": True,
        "camera_valid": True,
        "physics_valid": True,
        "gait_valid": True,
        "motor_causality_valid": True,
        "disconnected_neutral_valid": True,
        "host_memory_gb": 8,
        "gpu_memory_gb": 12,
        "realtime_ratio": 0.8,
        "p95_control_window_ms": 62,
    }
    batch = classify_embodied_runs([{**base, "seed": seed} for seed in (1, 2, 3)])
    realtime = classify_embodied_runs([{**base, "seed": seed, "realtime_ratio": 1.2, "p95_control_window_ms": 42} for seed in (1, 2, 3)])
    blocked = classify_embodied_runs([{**base, "seed": seed, "lost_records": 1} for seed in (1, 2, 3)])
    assert batch["classification"] == "qualified_embodied_batch_replay"
    assert realtime["classification"] == "qualified_embodied_realtime" and realtime["live_enabled"]
    assert blocked["classification"] == "blocked" and blocked["failures"]


class _FakeBrain:
    initial_state = {"v_mV": -52.0, "g_mV": 0.0}

    def __init__(self) -> None:
        self.closed = False

    def step(self, time_s: float, drives_hz: dict[int, float], *, window_s: float) -> BrainStep:
        return BrainStep(
            time_s=time_s + window_s,
            backend="test-exact",
            neuron_ids=(101, 102),
            spikes=(SpikeEvent(101, time_s + 0.0001),),
            rates_hz={101: 20.0, 102: 4.0},
            region_proxy_activity={"GNG": 12.0},
            simulated_window_s=window_s,
            wall_time_s=0.001,
        )

    def close(self) -> None:
        self.closed = True


class _FakeBody:
    physics_timestep_s = 0.0001
    label = "test-real-contract-body"

    def __init__(self) -> None:
        self.x = 0.0
        self.closed = False

    def telemetry(self) -> BodyTelemetry:
        return BodyTelemetry(self.x, 0.0, 0.8, 0.0, 0.0, self.label)

    def capture_compound_eye(self, *_: float) -> np.ndarray:
        pixels = np.full((2, 24, 32, 3), 127, dtype=np.uint8)
        pixels[:, :, int(self.x) % 32, :] = 0
        return pixels

    def step(self, command: object, window_s: float) -> BodyTelemetry:
        self.x += float(getattr(command, "forward")) * window_s
        return BodyTelemetry(self.x, 0.0, 0.8, 0.0, self.x / max(window_s, 1e-9), self.label)

    def physics_diagnostics(self) -> dict:
        forces = np.zeros((6, 3), dtype=float)
        forces[int(self.x * 1000) % 2 :: 2, 2] = 1.0
        return {
            "finite": True,
            "minimum_contact_distance": -0.01,
            "ground_contact_forces": forces,
        }

    def close(self) -> None:
        self.closed = True


def test_embodied_batch_runner_records_every_control_window(tmp_path: Path) -> None:
    run_dir = tmp_path / "recording"
    recorder = RunRecorder(
        run_dir,
        run_id="embodied-test",
        config={"mode": "embodied", "duration_s": 10},
        hashes={"request": "abc"},
        source_commits={},
        registry_version="test",
        citations=(),
        calibration={},
        seed=4,
        flush_interval_s=1.0,
    )
    brain = _FakeBrain()
    body = _FakeBody()
    populations = {
        "visual_threat": (101,),
        "descending_forward": (101,),
        "descending_steering": (102,),
    }
    runner = EmbodiedBatchRunner(
        run_id="embodied-test",
        duration_s=10.0,
        seed=4,
        stimulus=StimulusSettings(),
        stimulus_events=({"time_s": 1.0, "patch": {"temperature_c": 28.0}},),
        brain=brain,
        encoder=SensoryEncoder(populations),
        decoder=DescendingDecoder(populations, {102: "left"}, forward_baseline_hz=0.0),
        recorder=recorder,
        manifest_id="manifest-test",
        output_dir=run_dir,
        body=body,
        camera_sample_stride=100,
    )
    performance = runner.run()
    page = read_replay_page(run_dir / "replay-frames.parquet", cursor=0, limit=500)
    manifest = json.loads((run_dir / "run-manifest.json").read_text())
    assert performance["frames_recorded"] == 200
    assert page["total_frames"] == 200 and page["frames"][0]["mode"] == "embodied"
    assert page["frames"][0]["brain"]["spikes"][0]["flywire_id"] == "101"
    assert manifest["status"] == "completed"
    assert brain.closed and body.closed
