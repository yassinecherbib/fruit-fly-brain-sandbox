from __future__ import annotations

from math import exp

import numpy as np
import pytest

from flybrain.adapters import SensoryEncoder
from flybrain.contracts import BodyTelemetry, BrainStep, SensoryFrame, StimulusSettings
from flybrain.sensors import CompoundEyeSensor, EnvironmentState


def test_equal_global_camera_mean_preserves_side_in_neural_input():
    environment = EnvironmentState(StimulusSettings())
    body = BodyTelemetry(0, 0, .8, 0, 0)
    left = np.full((2, 24, 32, 3), 255, dtype=np.uint8)
    left[0, 4:20, 4:20] = 0
    right = left[::-1].copy()
    encoder = SensoryEncoder({"visual_threat": [101, 102]}, {101: "left", 102: "right"})
    first = CompoundEyeSensor().observe_camera(environment, body, left)
    second = CompoundEyeSensor().observe_camera(environment, body, right)
    assert first.visual_luminance == second.visual_luminance
    a, b = encoder.encode(first), encoder.encode(second)
    assert a[101] > a[102]
    assert b[102] > b[101]


def test_blank_camera_clears_spatial_features_and_temporal_history():
    environment = EnvironmentState(StimulusSettings())
    body = BodyTelemetry(0, 0, .8, 0, 0)
    eye = CompoundEyeSensor()
    pixels = np.zeros((2, 24, 32, 3), dtype=np.uint8)
    eye.observe_camera(environment, body, pixels)
    blank = eye.observe_camera(environment, body, pixels, blank=True)
    assert blank.visual_fields
    assert all(field.change == field.looming == field.motion_x == field.motion_y == 0 for field in blank.visual_fields)
    assert all(field.luminance == 0 for field in blank.visual_fields)


def test_population_output_and_filtered_decoder_are_frame_idempotent():
    from flybrain.adapters import PopulationDecoder
    from flybrain.backends import population_output

    populations = {"descending_forward": [1, 2, 3], "descending_steering": [4, 5], "custom": [6]}
    decoder = PopulationDecoder(populations, {4: "left", 5: "right"}, timescale_s=.15)
    step = BrainStep(time_s=.05, rates_hz={1: 20, 2: 20, 3: 20, 5: 20, 6: 30}, simulated_window_s=.05)
    output = population_output(step, populations)
    assert output.named_populations["custom"] == 30
    command = decoder.decode(output)
    expected = max(0, (20 * (1 - exp(-.05/.15)) - 2) * .035)
    assert command.forward == pytest.approx(expected)
    assert decoder.decode(output) == command
    assert decoder.decode(output, silenced_ids=[1, 2, 3]).forward == 0
    assert decoder.decode(output, connected=False).forward == 0


def test_science_policy_requires_recording_and_accepts_unqualified_circuit():
    from flybrain.contracts import ExperimentConfig
    from flybrain.runtime import validate_run_policy

    config = ExperimentConfig(runtime_policy="scientific_unbounded")
    validate_run_policy(config, selected_circuit=None)
    with pytest.raises(ValueError, match="recording"):
        ExperimentConfig(runtime_policy="scientific_unbounded", recording_policy="off")
    with pytest.raises(RuntimeError, match="five-minute"):
        validate_run_policy(ExperimentConfig(), selected_circuit=None)


def test_background_excludes_output_but_explicit_stimulation_remains_possible():
    from flybrain.backends import stimulation_rates

    rates = stimulation_rates((1, 2, 3), {3: 100}, 2, background_excluded_ids=(3,), lesions=(2,))
    np.testing.assert_array_equal(rates, [2, 0, 100])
    with pytest.raises(ValueError):
        stimulation_rates((1,), {2: 10}, 2)


def test_shuffle_preserves_directed_degrees_and_source_edge_attributes():
    from flybrain.circuit import CircuitDefinition
    from flybrain.experiments import degree_preserving_shuffle

    circuit = CircuitDefinition("test", "783", (1, 2, 3, 4, 5, 6),
        (0, 1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 0),
        (5, 6, 7, 8, 9, 10), (1, -1, 1, -1, 1, -1),
        ("ACH", "GABA", "ACH", "GABA", "ACH", "GABA"), {}, {})
    shuffled = degree_preserving_shuffle(circuit, seed=23, swaps=8)
    np.testing.assert_array_equal(shuffled.pre_indices, circuit.pre_indices)
    np.testing.assert_array_equal(np.bincount(shuffled.post_indices), np.bincount(circuit.post_indices))
    assert shuffled.synapse_counts == circuit.synapse_counts
    assert shuffled.signs == circuit.signs
    assert shuffled.nt_types == circuit.nt_types
    assert tuple(shuffled.post_indices) != circuit.post_indices
    assert shuffled.metadata["shuffle"]["completed_swaps"] > 0
    assert len(set(zip(shuffled.pre_indices, shuffled.post_indices))) == len(circuit.pre_indices)


def test_brain_lifecycle_lesions_stop_recurrent_firing_and_reset_reproduces():
    from flybrain.backends import FAFBBrain
    from flybrain.circuit import CircuitDefinition

    circuit = CircuitDefinition("test", "783", (1, 2), (0,), (1,), (500,), (1,), ("ACH",), {}, {})
    brain = FAFBBrain(circuit, seed=23, backend="numpy", background_rate_hz=0)
    first = brain.step(0, {1: 150}, window_s=.05)
    assert brain.population_activity([2]) > 0
    brain.reset(23)
    assert brain.step(0, {1: 150}, window_s=.05).spikes == first.spikes
    brain.lesion([2])
    lesioned = brain.step(.05, {1: 150, 2: 1000}, window_s=.05)
    assert all(spike.neuron_id != 2 for spike in lesioned.spikes)
    brain.close()
    with pytest.raises(RuntimeError, match="closed"):
        brain.step(.1, {})


def test_replay_ignores_current_sensory_drive_and_exhaustion_fails():
    from flybrain.experiments import ReplayBrain

    step = BrainStep(.05, rates_hz={1: 20}, simulated_window_s=.05)
    brain = ReplayBrain([step])
    assert brain.step(0, {99: 1000}, window_s=.05).rates_hz == {1: 20}
    with pytest.raises(ValueError, match="exhausted"):
        brain.step(.05, {})


def test_trial_seed_sets_are_disjoint_and_summary_is_distributional():
    from flybrain.experiments import trial_seeds, summarize_trials

    calibration, test = trial_seeds(30, seed=20)
    assert len(test) == 30 and not set(calibration) & set(test)
    summary = summarize_trials([{"success": True, "distance_mm": 3}, {"success": False, "distance_mm": 1}])
    assert summary["trials"] == 2 and summary["success_fraction"] == .5
    assert summary["mean_distance_mm"] == 2
    assert summary["std_distance_mm"] == 1


def test_malecns_backend_is_distinct_and_verifies_local_artifacts(tmp_path):
    import json
    from scipy import sparse
    from flybrain.malecns import MaleCNSBrain
    from flybrain.recording import file_sha256

    np.savez(tmp_path / "brain.npz", ids=np.array([101, 102]), cell_type=np.array(["LC4", "DNa02"]),
        side=np.array(["L", "R"]), superclass=np.array(["visual_projection", "descending_neuron"]))
    sparse.save_npz(tmp_path / "weights.npz", sparse.csr_matrix([[0, 0], [1, 0]], dtype=np.float32))
    manifest = {"dataset": "MaleCNS", "version": "1.0", "source": "https://male-cns.janelia.org/",
        "license": "CC-BY-4.0", "sha256": {name: file_sha256(tmp_path / name) for name in ("brain.npz", "weights.npz")}}
    (tmp_path / "provenance.json").write_text(json.dumps(manifest))
    brain = MaleCNSBrain(tmp_path, seed=23, expected_neurons=2, expected_edges=1, noise_hz=0, tonic=0)
    assert "Shiu" not in brain.initial_state["model"]
    assert brain.cells(["descending_neuron"]) == (102,)
    step = brain.step(0, {101: 1000}, window_s=.05)
    assert step.spikes
    brain.lesion([102])
    assert all(spike.neuron_id != 102 for spike in brain.step(.05, {101: 1000, 102: 1000}).spikes)
    (tmp_path / "weights.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        MaleCNSBrain(tmp_path, seed=23, expected_neurons=2, expected_edges=1)


def test_unknown_transmitters_require_an_explicit_policy():
    from flybrain.transmitters import transmitter_effect

    assert transmitter_effect("histamine").sign == -1
    assert transmitter_effect("DA").category == "modulatory_uncertain"
    with pytest.raises(ValueError, match="unknown"):
        transmitter_effect("unidentified")
    assert transmitter_effect("unidentified", unknown_policy="legacy_zero").sign == 0


def test_spatial_neuron_assignments_distinguish_columns_within_one_eye():
    from flybrain.contracts import VisualField

    frame = SensoryFrame(0, visual_fields=(VisualField("left", 0, 0, -.75, .5, luminance=1),
        VisualField("left", 0, 1, -.25, .5, luminance=0, looming=1)))
    encoder = SensoryEncoder({"visual_threat": [1, 2]}, {1: "left", 2: "left"},
        retinotopy={1: ("left", 0, 0), 2: ("left", 0, 1)})
    drives = encoder.encode(frame)
    assert drives[1] == 0 and drives[2] > 0


def test_control_episode_records_spatial_features_and_replays_same_body_commands(tmp_path):
    import json
    from types import SimpleNamespace
    from flybrain.body import KinematicTestBody
    from flybrain.experiments import ReplayBrain, run_control_episode
    from flybrain.recording import RunRecorder
    import pyarrow.parquet as pq

    class TestCameraBody(KinematicTestBody):
        def capture_compound_eye(self, x, y, size):
            return np.zeros((2, 24, 32, 3), dtype=np.uint8)
        def close(self):
            pass

    registry = SimpleNamespace(population_ids={"visual_threat": (1,), "descending_forward": (2,)}, sides={1: "left", 2: "left"})
    source = [BrainStep(.05, rates_hz={2: 40}, simulated_window_s=.05), BrainStep(.1, rates_hz={2: 40}, simulated_window_s=.05)]
    results = []
    for condition in ("intact", "replay", "output_lesion", "trivial"):
        recorder = RunRecorder(tmp_path / condition, run_id=condition, config={}, hashes={}, source_commits={},
            registry_version="test", citations=(), calibration={}, seed=0)
        result, trace = run_control_episode(brain=ReplayBrain(source), body=TestCameraBody(), registry=registry,
            recorder=recorder, condition=condition, duration_s=.1, stimulus=StimulusSettings())
        results.append(result)
        assert recorder.frames_written == 2
        table = pq.read_table(next((tmp_path / condition).glob("telemetry-*.parquet")))
        assert len(json.loads(table["visual_fields_json"][0].as_py())) == 24
    assert results[0]["distance_mm"] == results[1]["distance_mm"]
    assert results[2]["distance_mm"] == 0
    assert results[3]["distance_mm"] > 0


def test_science_run_manager_preserves_one_worker_and_validates_circuit():
    from pathlib import Path
    from queue import Queue
    from types import SimpleNamespace
    from flybrain.runtime import RunManager

    class Process:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        def start(self):
            pass
        def is_alive(self):
            return True

    manager = RunManager(Path(__file__).resolve().parents[1])
    manager.context = SimpleNamespace(Queue=Queue, Process=Process)
    result = manager.create({"runtime_policy": "scientific_unbounded", "backend": "numpy", "duration_s": .1})
    assert result["state"] == "initializing"
    with pytest.raises(RuntimeError, match="another brain worker"):
        manager.create({"runtime_policy": "scientific_unbounded"})


def test_vnc_motor_backend_requires_motor_outputs_and_a_muscle_body_mapping():
    from flybrain.backends import VNCMotorBackend, population_output

    class MuscleBody:
        def apply_motor_activity(self, activity, dt):
            return activity

    step = BrainStep(.05, rates_hz={1: 30, 2: 20}, simulated_window_s=.05)
    output = population_output(step, {"motor_leg": [1], "descending_all": [2]})
    backend = VNCMotorBackend(MuscleBody(), motor_ids=[1])
    assert backend.step(output, .05) == {1: 30}
    with pytest.raises(ValueError, match="motor"):
        VNCMotorBackend(MuscleBody(), motor_ids=[2]).step(output, .05)


@pytest.mark.parametrize("backend", ["numpy", "cython"])
def test_window_bounded_monitor_preserves_spike_raster(backend):
    from flybrain.brain import PersistentBrian2Brain
    from flybrain.circuit import CircuitDefinition

    circuit = CircuitDefinition("test", "783", (1, 2), (0,), (1,), (500,), (1,), ("ACH",), {}, {})
    rasters = []
    for bounded in (False, True):
        brain = PersistentBrian2Brain(circuit, seed=23, backend=backend, background_rate_hz=0, bounded_monitor=bounded)
        initial_monitor = brain._monitor
        steps = [brain.step(index*.05, {1: 150}) for index in range(3)]
        rasters.append(tuple(spike for step in steps for spike in step.spikes))
        if bounded:
            assert brain._monitor.num_spikes == 0
            assert brain._monitor is initial_monitor
        brain.close()
    assert rasters[0] == rasters[1]


def test_control_failure_drains_recorder_and_preserves_original_error(tmp_path):
    import json
    from types import SimpleNamespace
    from flybrain.experiments import ReplayBrain, run_control_episode
    from flybrain.recording import RunRecorder

    class FailedBody:
        def telemetry(self):
            return BodyTelemetry(0, 0, .8, 0, 0)
        def capture_compound_eye(self, *args):
            raise RuntimeError("body failed")
        def close(self):
            self.closed = True

    registry = SimpleNamespace(population_ids={"descending_forward": (1,)}, sides={})
    brain, body = ReplayBrain([]), FailedBody()
    recorder = RunRecorder(tmp_path / "failed", run_id="failed", config={}, hashes={}, source_commits={},
        registry_version="test", citations=(), calibration={}, seed=0)
    try:
        with pytest.raises(RuntimeError, match="body failed"):
            run_control_episode(brain=brain, body=body, registry=registry, recorder=recorder,
                condition="intact", duration_s=.05, stimulus=StimulusSettings())
        assert body.closed and recorder._writer is None
        assert json.loads((tmp_path / "failed/run-manifest.json").read_text())["status"] == "error"
    finally:
        if not recorder._closed:
            recorder.finish("error", performance={})


def test_malecns_recorder_uses_body_ids_and_correct_snapshot(tmp_path):
    import json
    import pyarrow.parquet as pq
    from flybrain.recording import RunRecorder
    from flybrain.contracts import TelemetryFrame, MotorCommand, SpikeEvent

    recorder = RunRecorder(tmp_path / "male", run_id="male", config={}, hashes={}, source_commits={},
        registry_version="malecns-test", citations=(), calibration={}, seed=0,
        snapshot="MaleCNS-v1.0", neuron_id_column="body_id")
    step = BrainStep(.05, spikes=(SpikeEvent(101, .01),), simulated_window_s=.05)
    recorder.record(TelemetryFrame("male", "running", .05, SensoryFrame(.05), step, MotorCommand(),
        BodyTelemetry(0, 0, .8, 0, 0), {}, 1, 0, 1, 0))
    recorder.finish("completed", performance={})
    manifest = json.loads((tmp_path / "male/run-manifest.json").read_text())
    assert manifest["snapshot"] == "MaleCNS-v1.0"
    table = pq.read_table(next((tmp_path / "male").glob("spikes-*.parquet")))
    assert table["body_id"].to_pylist() == [101]
    assert "flywire_id" not in table.column_names


def test_disconnected_windows_clear_motor_filter_before_reconnection():
    from flybrain.adapters import PopulationDecoder

    decoder = PopulationDecoder({"descending_forward": [1]})
    assert decoder.decode(BrainStep(.05, rates_hz={1: 100}, simulated_window_s=.05)).forward > 0
    for index in range(2, 22):
        assert decoder.decode(BrainStep(index*.05, rates_hz={}, simulated_window_s=.05), connected=False).forward == 0
    assert decoder.decode(BrainStep(1.1, rates_hz={}, simulated_window_s=.05)).forward == 0


def test_complete_artifact_verifies_bytes_and_source_hashes(tmp_path):
    import json
    from flybrain.backends import verify_complete_artifact
    from flybrain.recording import file_sha256

    artifact = tmp_path / "full.npz"
    artifact.write_bytes(b"fixture")
    sidecar = {"sha256": file_sha256(artifact), "source_hashes": {"completeness": "abc", "connectivity": "def"}}
    artifact.with_suffix(".npz.manifest.json").write_text(json.dumps(sidecar))
    verify_complete_artifact(artifact, expected_source_hashes={"completeness": "abc", "connectivity": "def"})
    with pytest.raises(ValueError, match="source"):
        verify_complete_artifact(artifact, expected_source_hashes={"completeness": "bad", "connectivity": "def"})
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        verify_complete_artifact(artifact, expected_source_hashes={"completeness": "abc", "connectivity": "def"})


def test_upgrade_qualification_is_invalidated_by_background_and_registry(tmp_path):
    import json
    from pathlib import Path
    import shutil
    from flybrain.capabilities import upgrade_code_hashes, qualified_upgrade_circuit
    from flybrain.contracts import ExperimentConfig
    from flybrain.recording import file_sha256

    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "src", tmp_path / "src")
    (tmp_path / "config/circuits").mkdir(parents=True)
    shutil.copy(root / "config/circuits/circuit_500.json.gz", tmp_path / "config/circuits/circuit_500.json.gz")
    shutil.copy(root / "config/populations.json", tmp_path / "config/populations.json")
    from flybrain.adapters import SensoryEncoder
    row = {"circuit_version": "fafb-v783-500", "passed": True, "encoder_version": SensoryEncoder.version, "decoder_version": "population-ema-v2",
        "background_policy": "exclude_outputs", "background_rate_hz": 2, "backend": "cython", "motor_timescale_s": .15,
        "control_window_ms": 50, "duration_s": 300, "realtime_ratio": 1.1, "peak_memory_gb": 1, "lost_records": 0,
        "physics_valid": True, "camera_valid": True, "output_spikes": 1,
        "circuit_sha256": file_sha256(tmp_path / "config/circuits/circuit_500.json.gz"),
        "population_registry_sha256": file_sha256(tmp_path / "config/populations.json")}
    report = {"code_hashes": upgrade_code_hashes(tmp_path), "results": [row]}
    (tmp_path / "config/embodied_upgrade_qualification.json").write_text(json.dumps(report))
    assert qualified_upgrade_circuit(tmp_path, ExperimentConfig()) == "fafb-v783-500"
    row["encoder_version"] = "spatial-bilateral-v2"
    (tmp_path / "config/embodied_upgrade_qualification.json").write_text(json.dumps(report))
    assert qualified_upgrade_circuit(tmp_path, ExperimentConfig()) is None
    row["encoder_version"] = SensoryEncoder.version
    (tmp_path / "config/embodied_upgrade_qualification.json").write_text(json.dumps(report))
    assert qualified_upgrade_circuit(tmp_path, ExperimentConfig(background_rate_hz=1000)) is None
    (tmp_path / "config/populations.json").write_text("changed")
    assert qualified_upgrade_circuit(tmp_path, ExperimentConfig()) is None


def test_brain_worker_lease_excludes_competing_loads_and_releases(tmp_path):
    from flybrain.worker_lease import BrainWorkerLease, brain_worker_busy

    assert not brain_worker_busy(tmp_path)
    with BrainWorkerLease(tmp_path):
        assert brain_worker_busy(tmp_path)
        with pytest.raises(RuntimeError, match="another brain worker"):
            with BrainWorkerLease(tmp_path):
                pass
    assert not brain_worker_busy(tmp_path)


def test_compact_neural_output_is_json_serializable():
    import json
    from flybrain.contracts import jsonable, SpikeEvent

    step = BrainStep(.05, neuron_ids=np.array([101, 102], dtype=np.int64),
        spikes=(SpikeEvent(np.int64(101), .01),), rates_hz={np.int64(101): np.float64(20)}, simulated_window_s=.05)
    payload = json.loads(json.dumps(jsonable(step)))
    assert payload["neuron_ids"] == [101, 102]


def test_science_duration_requires_whole_control_windows():
    from flybrain.contracts import ExperimentConfig
    with pytest.raises(ValueError, match="control windows"):
        ExperimentConfig(runtime_policy="scientific_unbounded", duration_s=.075)


def test_worker_does_not_add_an_extra_window_from_float_roundoff(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from queue import Queue
    import shutil
    from flybrain import runtime
    from flybrain.body import KinematicTestBody

    class TestCameraBody(KinematicTestBody):
        def __init__(self, *, seed):
            super().__init__()
        def capture_compound_eye(self, *args):
            return np.zeros((2, 24, 32, 3), dtype=np.uint8)
        def close(self):
            pass

    original = Path(__file__).resolve().parents[1]
    shutil.copytree(original / "src", tmp_path / "src")
    (tmp_path / "config/circuits").mkdir(parents=True)
    shutil.copy(original / "config/circuits/circuit_500.json.gz", tmp_path / "config/circuits/circuit_500.json.gz")
    shutil.copy(original / "config/populations.json", tmp_path / "config/populations.json")
    dataset = json.loads((original / "config/dataset_manifest.json").read_text())
    dataset["data_root"] = str(tmp_path)
    dataset["paths"]["runs"] = "runs"
    (tmp_path / "config/dataset_manifest.json").write_text(json.dumps(dataset))
    monkeypatch.setattr(runtime, "FlyGymVNCProxy", TestCameraBody)
    monkeypatch.setattr(runtime, "build_capability_report", lambda root: {})
    output = Queue(maxsize=4)
    runtime.simulation_worker(str(tmp_path), "roundoff", {"runtime_policy": "scientific_unbounded", "duration_s": .5, "backend": "numpy"}, output, Queue())
    messages = list(output.queue)
    assert not any(message.get("type") == "error" for message in messages), messages
    manifest = json.loads((tmp_path / "runs/roundoff/run-manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["performance"]["simulated_seconds"] == pytest.approx(.5)
