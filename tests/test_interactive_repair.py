from pathlib import Path
import importlib.util

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flybrain.contracts import BodyTelemetry, StimulusSettings
from flybrain.sensors import EnvironmentState


def test_pursuit_has_persistent_world_position_and_reaches_contact():
    body = BodyTelemetry(0, 0, .8, 0, 0)
    environment = EnvironmentState(StimulusSettings(threat_trajectory="pursuit", threat_speed_mm_s=20))
    assert environment.threat_position(body) == (30, 0)
    moved = BodyTelemetry(0, 10, .8, 1.5, 0)
    assert environment.threat_position(moved) == (30, 0)
    for _ in range(40):
        environment.advance(.05)
        environment.threat_position(moved)
    assert environment.threat_caught
    position = environment.threat_position(moved)
    environment.advance(10)
    assert environment.threat_position(moved) == position
    assert environment.as_dict(moved)["threat_caught"]
    assert len(environment.take_events()) == 1
    assert not environment.take_events()


def test_approach_detects_contact_between_fast_windows():
    body = BodyTelemetry(0,0,.8,0,0)
    environment = EnvironmentState(StimulusSettings(threat_trajectory="approach",threat_speed_mm_s=1000))
    environment.threat_position(body)
    environment.advance(.05)
    environment.threat_position(body)
    assert environment.threat_caught


def test_compact_initializer_uses_genn_runtime_array_names():
    from types import SimpleNamespace
    from flybrain.genn_brain import _load_compact_connectivity_egps
    calls = []
    group = SimpleNamespace(
        connectivity_extra_global_params={"offsets": object(), "targets": object()},
        psm_vars="psm", pre_vars="pre", post_vars="post",
        _load_egp=lambda values, suffix: calls.append((tuple(values), suffix)),
        _load_var_init_egps=lambda *args: calls.append(args),
    )
    _load_compact_connectivity_egps(group)
    assert calls == [(("offsets", "targets"), "SparseConnect"), (), ("psm",), ("pre",), ("post",)]


def test_first_measured_camera_frame_is_a_temporal_baseline():
    from flybrain.sensors import CompoundEyeSensor
    camera = np.zeros((2,24,32,3),dtype=np.uint8)
    eye = CompoundEyeSensor(baseline_first_camera=True)
    frame = eye.observe_camera(EnvironmentState(StimulusSettings()),BodyTelemetry(0,0,.8,0,0),camera)
    assert frame.looming_expansion == frame.visual_motion == frame.threat_luminance == 0


def test_approach_no_longer_resets_before_stationary_fly():
    body = BodyTelemetry(0, 0, .8, 0, 0)
    environment = EnvironmentState(StimulusSettings(threat_trajectory="approach", threat_speed_mm_s=20))
    environment.threat_position(body)
    for _ in range(40):
        environment.advance(.05)
        environment.threat_position(body)
    assert environment.threat_caught
    assert environment.threat_position(body)[0] < 3


def test_pursuit_zero_speed_and_trajectory_reset():
    body = BodyTelemetry(0, 0, .8, 0, 0)
    environment = EnvironmentState(StimulusSettings(threat_trajectory="pursuit", threat_speed_mm_s=0))
    original = environment.threat_position(body)
    environment.advance(100)
    assert environment.threat_position(body) == original
    assert not environment.threat_caught
    environment.patch({"threat_trajectory": "approach"})
    assert environment.threat_position(BodyTelemetry(10, 0, .8, 0, 0)) == (40, 0)


def test_published_graph_keeps_weak_edges_and_inhibitory_signs(tmp_path, monkeypatch):
    import sys
    script = Path(__file__).resolve().parents[1] / "scripts/kaggle_exact_recurrence_probe.py"
    spec = importlib.util.spec_from_file_location("indexed_graph_probe", script)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "NEURON_COUNT", 2)
    monkeypatch.setattr(module, "EDGE_COUNT", 3)
    (tmp_path / "data").mkdir()
    ids = [720575940635872101, 720575940627652358]
    (tmp_path / "data/2025_Completeness_783.csv").write_text("Unnamed: 0\n"+"\n".join(map(str,ids)))
    pq.write_table(pa.table({"Presynaptic_Index": [0,1,0], "Postsynaptic_Index": [1,0,0],
        "Connectivity": [1,2,10], "Excitatory": [1,-1,0]}), tmp_path / "data/2025_Connectivity_783.parquet")
    graph = module.load_graph(tmp_path)
    assert graph.neuron_ids.tolist() == ids
    assert graph.weights.tolist() == pytest.approx([.275,-.550,0])


def test_research_preview_is_bounded_and_rejects_artifact_changes(tmp_path):
    import json
    from flybrain import research_replay
    from flybrain.replay import build_neural_replay, write_replay
    from flybrain.recording import file_sha256
    folder = tmp_path / "runs"
    folder.mkdir()
    path = folder / "preview.parquet"
    table = pa.table({"time_s":[.0001]*2000,"flywire_id":[str(i) for i in range(2000)]})
    write_replay(build_neural_replay(table,duration_s=.05,manifest_id="test",seed=7),path)
    original = path.read_bytes()
    (folder / "research-recording.json").write_text(json.dumps({"state":"ready","replay_relative_path":"runs/preview.parquet","replay_sha256":file_sha256(path)}))
    page = research_replay.frames(tmp_path,0,20)
    brain = page["frames"][0]["brain"]
    assert brain["recorded_spike_count"] == 2000
    assert len(brain["spikes"]) == 1000
    assert brain["preview_sampled"]
    assert path.read_bytes() == original
    path.write_bytes(b"changed")
    with pytest.raises(ValueError,match="changed"):
        research_replay.frames(tmp_path,0,20)
