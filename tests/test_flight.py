from pathlib import Path
import pytest

from flybrain.contracts import BrainStep, ExperimentConfig, MotorCommand
from flybrain.flight import FlightDecoder
from flybrain.flight import FlightSensoryEncoder, MODEL_ID, verify_flight_assets
from flybrain.contracts import SensoryFrame, VisualField

ROOT = Path(__file__).resolve().parents[1]


POPULATIONS = {"descending_flight_initiation": (1, 2), "descending_flight_power": (3, 4)}
SIDES = {1: "left", 2: "right", 3: "left", 4: "right"}


def step(time=.05, **rates):
    return BrainStep(time, rates_hz={int(k): v for k, v in rates.items()}, simulated_window_s=.05)


def test_flight_requires_recorded_science_and_flight_circuit():
    config = ExperimentConfig(locomotion="flight", circuit_version="fafb-v783-flight-500", runtime_policy="scientific_unbounded")
    assert config.locomotion == "flight"
    with pytest.raises(ValueError):
        ExperimentConfig(locomotion="flight")
    with pytest.raises(ValueError):
        ExperimentConfig(locomotion="walk", circuit_version="fafb-v783-flight-500")


def test_dng02_alone_does_not_initiate_flight():
    decoder = FlightDecoder(POPULATIONS, SIDES)
    command = decoder.decode(step(**{"3": 150, "4": 150}))
    assert command.gait == "stand" and command.flight_power == 0


def test_initiation_and_power_are_bounded_and_neural():
    decoder = FlightDecoder(POPULATIONS, SIDES)
    command = decoder.decode(step(**{"1": 100, "2": 100, "3": 150, "4": 10}))
    assert command.gait == "fly"
    assert 0 < command.flight_power <= 1
    assert -1 <= command.flight_asymmetry < 0
    assert set(command.contributing_neuron_ids) == {1, 2, 3, 4}


@pytest.mark.parametrize("disconnected", [True, False])
def test_disconnect_and_output_lesions_immediately_neutral(disconnected):
    decoder = FlightDecoder(POPULATIONS, SIDES)
    decoder.decode(step(**{"1": 100, "2": 100, "3": 150, "4": 150}))
    command = decoder.decode(step(.1), connected=not disconnected,
                             silenced_ids=() if disconnected else (1, 2, 3, 4))
    assert command.gait == "stand" and command.flight_power == 0


def test_disconnected_motor_contract_rejects_flight_power():
    with pytest.raises(ValueError):
        MotorCommand(brain_connected=False, flight_power=.5)


def test_motion_encoder_uses_pixels_by_official_side_and_blank_is_zero():
    encoder = FlightSensoryEncoder({"visual_flight_motion": (5, 6)}, {5: "left", 6: "right"})
    fields = (VisualField("left", 0, 0, 0, 0, motion_x=.1),)
    frame = SensoryFrame(0, visual_fields=fields)
    assert encoder.encode(frame) == {5: 150, 6: 0}
    assert encoder.encode(SensoryFrame(0, visual_fields=fields, visual_blank=True)) == {5: 0, 6: 0}


def test_flight_circuit_and_registry_preserve_all_identified_seeds():
    from flybrain.evidence import EvidenceRegistry
    from flybrain.circuit import CircuitDefinition, circuit_path
    registry = EvidenceRegistry.load(ROOT / "config/populations_flight.json")
    circuit = CircuitDefinition.load(circuit_path(ROOT, "fafb-v783-flight-500"))
    assert len(registry.ids("descending_flight_initiation")) == 2
    assert len(registry.ids("descending_flight_power")) == 25
    assert len(registry.ids("visual_flight_motion")) == 22
    assert set(registry.all_ids) <= set(circuit.neuron_ids)
    assert set(registry.ids("descending_flight_power")) <= set(map(int, circuit.metadata["output_ids"]))
    assert all(n >= 5 for n in circuit.synapse_counts)


def test_missing_and_changed_flight_assets_are_actionable(tmp_path):
    import hashlib
    import json
    (tmp_path / "config").mkdir()
    (tmp_path / "assets").mkdir()
    manifest = {"directory": "assets", "files": {"model.xml": hashlib.sha256(b"pinned").hexdigest()}}
    (tmp_path / "config/flight_body.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="bootstrap_flight"):
        verify_flight_assets(tmp_path)
    (tmp_path / "assets/model.xml").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="bootstrap_flight"):
        verify_flight_assets(tmp_path)
    (tmp_path / "assets/model.xml").write_bytes(b"pinned")
    assert verify_flight_assets(tmp_path)[0] == tmp_path / "assets"


def test_flight_api_validation_and_mesh_identity():
    from fastapi.testclient import TestClient
    from flybrain.api import app
    with TestClient(app) as client:
        assert client.post("/api/runs", json={"locomotion": "flight"}).status_code == 409
        assert client.post("/api/runs", json={"locomotion": "unsupported"}).status_code == 422
        response = client.get("/api/flight-model")
        assert response.status_code == 200 and response.headers["content-encoding"] == "gzip"
        assert response.json()["version"] == MODEL_ID


def test_flight_recording_retains_wing_commands_and_geometry_identity(tmp_path):
    from flybrain.recording import RunRecorder
    from flybrain.contracts import BodyTelemetry, TelemetryFrame
    import pyarrow.parquet as pq
    recorder = RunRecorder(tmp_path / "flight", run_id="flight", config={}, hashes={}, source_commits={},
                           registry_version="test", citations=(), calibration={}, seed=0)
    motor = MotorCommand(gait="fly", flight_power=.5, flight_asymmetry=-.2)
    frame = TelemetryFrame("flight", "running", .05, SensoryFrame(.05), step(), motor,
            BodyTelemetry(0, 0, 3, 0, 0, geometry_model=MODEL_ID), {}, 0, 0, 0, 0)
    recorder.record(frame)
    recorder.finish("completed", performance={"simulated_seconds": .05})
    row = pq.read_table(next((tmp_path / "flight").glob("telemetry-*.parquet"))).to_pylist()[0]
    assert row["flight_power"] == .5 and row["flight_asymmetry"] == -.2
    assert row["geometry_model"] == MODEL_ID


def test_decoder_expiry_time_validation_and_same_step_idempotence():
    decoder = FlightDecoder(POPULATIONS, SIDES)
    first = step(**{"1": 100})
    command = decoder.decode(first)
    assert decoder.decode(first) == command
    assert decoder.decode(step(.65)).gait == "stand"
    with pytest.raises(ValueError, match="backwards"):
        decoder.decode(step(.1))


def _fake_physics_body(step_function):
    from types import SimpleNamespace
    import numpy as np
    from flybrain.flight import FlyBodyFlightProxy
    body = FlyBodyFlightProxy.__new__(FlyBodyFlightProxy)
    body._mj = SimpleNamespace(mj_step=step_function, mj_forward=lambda model, data: None)
    body.model = object()
    body.data = SimpleNamespace(time=0., qpos=np.array([0., 0., .3]), qvel=np.zeros(6), ctrl=np.zeros(6),
                                warning=[SimpleNamespace(number=0)])
    body._rest = np.zeros(6)
    body._actuator_ids = body._dof_ids = np.arange(6)
    body._phase = np.pi - 2*np.pi*218*.0001
    body._max_height = 3.
    body._peak_wing_velocity = 0.
    body.powered_steps = 0
    body.telemetry = lambda elapsed: None
    return body


def test_right_dng02_activity_increases_contralateral_left_wing_stroke():
    def advance(model, data):
        data.time += .0001
    body = _fake_physics_body(advance)
    body.step(MotorCommand(gait="fly", flight_power=.5, flight_asymmetry=.8), .0001)
    assert body.data.ctrl[0] > body.data.ctrl[3]


@pytest.mark.parametrize("failure", ["warning", "reset"])
def test_physics_warning_and_auto_reset_fail_visibly(failure):
    def advance(model, data):
        data.time += .0001
        if failure == "warning":
            data.warning[0].number = 1
        else:
            data.time = 0.
    body = _fake_physics_body(advance)
    with pytest.raises(RuntimeError, match="flight physics"):
        body.step(MotorCommand(), .0001)


def test_viewer_rejects_late_flight_mesh_after_return_to_walking():
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable for viewer async regression")
    script = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
let complete;
const model={version:'flybody-d015e9b-flight-geometry-v1',meshes:{},geoms:[],initial_body:{}};
const context={fetch:()=>new Promise(resolve=>complete=()=>resolve({ok:true,json:async()=>model})),
  performance:{now:()=>0},document:{getElementById:()=>({disabled:false})},Float32Array,Uint16Array,Uint32Array};
vm.runInNewContext(fs.readFileSync('src/flybrain/static/arena3d.js','utf8')+';globalThis.Viewer=FlyArena3D',context);
(async()=>{
 const viewer=Object.create(context.Viewer.prototype);
 viewer.model={version:'flygym-2.1-mujoco-geometry-v1'};
 viewer.meshes={};viewer.gl={deleteBuffer:()=>{}};viewer.status={};viewer.animating=true;
 const pending=viewer.load('flybody-d015e9b-flight-geometry-v1');
 viewer.update({body:{geometry_model:'flygym-2.1-mujoco-geometry-v1'}});
 complete();await pending;
 assert.equal(viewer.model.version,'flygym-2.1-mujoco-geometry-v1');
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    result = subprocess.run([node, "-e", script], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
