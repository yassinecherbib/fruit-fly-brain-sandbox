from pathlib import Path
import json

import numpy as np

from flybrain.adapters import SensoryEncoder, LegacySensoryEncoder
from flybrain.circuit import CircuitDefinition
from flybrain.contracts import BodyTelemetry, StimulusSettings
from flybrain.evidence import EvidenceRegistry
from flybrain.sensors import CompoundEyeSensor, EnvironmentState

ROOT = Path(__file__).resolve().parents[1]


def test_walking_visual_population_and_reduced_circuits_keep_lc9_pathway():
    registry = EvidenceRegistry.load(ROOT / 'config/populations.json')
    assert len(registry.ids('visual_walking')) == 179
    assert {registry.sides[x] for x in registry.ids('visual_walking')} == {'left', 'right'}
    for size in (500, 1000, 2000, 5000):
        circuit = CircuitDefinition.load(ROOT / f'config/circuits/circuit_{size}.json.gz')
        assert set(registry.ids('visual_walking')) <= set(circuit.neuron_ids)
        index = circuit.index_by_id
        input_indices = {index[x] for x in registry.ids('visual_walking')}
        output_indices = {index[x] for x in registry.ids('descending_forward')}
        assert any(pre in input_indices and post in output_indices and sign == 1
                   for pre, post, sign in zip(circuit.pre_indices, circuit.post_indices, circuit.signs))


def test_measured_object_contrast_drives_lc9_and_blank_clears_it():
    environment = EnvironmentState(StimulusSettings())
    body = BodyTelemetry(0, 0, .8, 0, 0)
    eye = CompoundEyeSensor(baseline_first_camera=True)
    encoder = SensoryEncoder({'visual_walking': (101, 102), 'descending_forward': (201,)},
                             {101: 'left', 102: 'right'})
    raw = np.full((2, 24, 32, 3), 255, dtype=np.uint8)
    uniform = eye.observe_camera(environment, body, raw)
    drives = encoder.encode(uniform)
    assert drives.get(101) == 0
    raw[0, 2:6, 2:6] = 0
    object_frame = eye.observe_camera(environment, body, raw)
    drives = encoder.encode(object_frame)
    assert 0 < drives[101] <= 150
    assert drives[102] == 0
    assert 201 not in drives
    blank = eye.observe_camera(environment, body, raw, blank=True)
    assert encoder.encode(blank)[101] == 0
    dark = eye.observe_camera(environment, body, np.zeros_like(raw))
    assert encoder.encode(dark)[101] == 0
    assert 'visual_walking' not in LegacySensoryEncoder(encoder.populations).populations


def test_historical_full_brain_qualification_cannot_qualify_lc9_encoder(tmp_path, monkeypatch):
    from flybrain.persistent_backend import availability
    from flybrain.exact_recurrence import manifest_hash
    monkeypatch.setenv('FLYBRAIN_PERSISTENT_RUNNER_URL', 'https://runner.example.test')
    monkeypatch.setenv('FLYBRAIN_PERSISTENT_RUNNER_TOKEN', 'test-token')
    (tmp_path / 'config').mkdir()
    report = {'result': 'pass', 'classification': 'qualified_embodied_batch_replay',
              'exact_recurrence_hash': manifest_hash(),
              'graph': {'neurons': 138639, 'aggregated_directed_edges': 15091983}}
    (tmp_path / 'config/embodied_qualification_report.json').write_text(json.dumps(report))
    assert availability(tmp_path)['verified'] is False


def test_gpu_model_identity_survives_windows_linux_line_endings(tmp_path):
    import shutil
    from flybrain.qualification import embodied_model_identity
    (tmp_path / 'src/flybrain').mkdir(parents=True)
    (tmp_path / 'config').mkdir()
    (tmp_path / 'scripts').mkdir()
    for source in (ROOT / 'src/flybrain').glob('*.py'):
        shutil.copy(source, tmp_path / 'src/flybrain' / source.name)
    shutil.copy(ROOT / 'scripts/run_embodied_batch.py', tmp_path / 'scripts/run_embodied_batch.py')
    shutil.copy(ROOT / 'config/populations.json', tmp_path / 'config/populations.json')
    original = embodied_model_identity(tmp_path)
    registry = json.loads((tmp_path / 'config/populations.json').read_text())
    (tmp_path / 'config/populations.json').write_bytes(json.dumps(registry, sort_keys=True).encode())
    for path in list((tmp_path / 'src/flybrain').glob('*.py')) + [tmp_path / 'scripts/run_embodied_batch.py']:
        path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
    assert embodied_model_identity(tmp_path) == original
