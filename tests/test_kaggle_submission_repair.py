import ast
import hashlib
import base64
import io
import json
from pathlib import Path
import shutil
import zipfile
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from flybrain.contracts import BrainStep, SpikeEvent
from flybrain.kaggle_backend import _copy_submission_notebook
from flybrain import kaggle_backend
from flybrain.exact_recurrence import manifest_hash
from flybrain.job_contracts import canonical_hash
from flybrain.recording import file_sha256
from scripts import kaggle_exact_recurrence_probe as probe

ROOT = Path(__file__).resolve().parents[1]


def test_submission_packages_current_source_even_when_saved_notebook_is_stale(tmp_path):
    for folder in ('src/flybrain', 'scripts', 'config'):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path / 'notebooks').mkdir()
    (tmp_path / 'notebooks/kaggle_exact_recurrence.ipynb').write_text('{"cells": []}')
    stage = tmp_path / 'stage'
    stage.mkdir()
    request = {'scientific': {'duration_s': 10, 'seed': 7, 'job_id': 'test', 'nonce': 'nonce'}, 'request_hash': 'identity'}
    _copy_submission_notebook(tmp_path, stage, request)
    notebook = json.loads((stage / 'kaggle_exact_recurrence.ipynb').read_text())
    setup = ''.join(notebook['cells'][1]['source'])
    assignments = {node.targets[0].id: node.value for node in ast.parse(setup).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    embedded = ast.literal_eval(assignments['probe_source'])
    assert embedded == (tmp_path / 'scripts/kaggle_exact_recurrence_probe.py').read_text()
    archive = base64.b64decode(ast.literal_eval(assignments['source_archive']))
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert bundle.read('src/flybrain/genn_brain.py') == (tmp_path / 'src/flybrain/genn_brain.py').read_bytes()
        assert 'config/circuits/circuit_500.json.gz' in bundle.namelist()
        assert not any('runs/' in name or '.env' in name for name in bundle.namelist())
    assert '--layout' in setup and 'compact_csr' in setup


def test_probe_uses_production_engine_and_preserves_signed_weak_connections(tmp_path, monkeypatch):
    import flybrain.genn_brain
    ids = np.asarray([value for group in probe.SENSORY_GROUPS for value in probe.SENSORY_IDS_BY_GROUP[group]], dtype=np.int64)
    graph = probe.Graph(ids, np.array([0, 1, 0]), np.array([1, 0, 0]), np.array([.275, -.55, 0.0]))
    instances = []

    class Brain:
        def __init__(self, circuit, **kwargs):
            self.circuit, self.kwargs, self.closed = circuit, kwargs, False
            instances.append(self)

        def step(self, time_s, drives_hz, **kwargs):
            assert drives_hz[int(ids[0])] == 20.0
            return BrainStep(time_s=.05, spikes=(SpikeEvent(int(ids[0]), .0001),), rates_hz={int(ids[0]): 20.0})

        def close(self):
            self.closed = True

    monkeypatch.setattr(flybrain.genn_brain, 'PersistentGeNNBrain', Brain)
    windows = np.ones((1, len(ids)), dtype=np.int16)
    result = probe._run_stage('recorded_lossless', graph, windows, tmp_path, record=True, seed=7)
    brain = instances[0]
    assert brain.circuit.synapse_counts.tolist() == [1, 2, 0]
    assert brain.circuit.signs.tolist() == [1, -1, 0]
    assert brain.kwargs['connectivity_layout'] == 'compact_csr'
    assert brain.kwargs['seed'] == 7
    assert brain.closed
    assert result['spikes'] == result['cumulative_spike_counter'] == 1
    assert pq.read_table(tmp_path / 'exact-recurrence-spikes.parquet').num_rows == 1


def test_sdk_status_object_can_complete_polling():
    assert kaggle_backend._status_text(SimpleNamespace(status='KernelWorkerStatus.COMPLETE')) == 'kernelworkerstatus.complete'


def test_kaggle_unlock_requires_current_gpu_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_backend, '_api', lambda: object())
    for name in ('src/flybrain/genn_brain.py', 'scripts/kaggle_exact_recurrence_probe.py'):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    config = tmp_path / 'config'
    config.mkdir()
    basic = {'result': 'pass', 'exact_recurrence_hash': manifest_hash()}
    (config / 'genn_equivalence_report.json').write_text(json.dumps(basic))
    (config / 'kaggle_exact_qualification.json').write_text(json.dumps(basic))
    assert not kaggle_backend.availability(tmp_path)['verified']
    backend_hash = file_sha256(tmp_path / 'src/flybrain/genn_brain.py')
    # Notebook text is normalized to LF when written on Kaggle/Linux.
    probe_path = tmp_path / 'scripts/kaggle_exact_recurrence_probe.py'
    probe_path.write_bytes(probe_path.read_text().replace('\n', '\r\n').encode())
    qualification = {**basic, 'probe_source_sha256': hashlib.sha256(probe_path.read_text().encode()).hexdigest(),
        'genn_backend_code_sha256': backend_hash,
        'graph': {'neurons': 138639, 'aggregated_directed_edges': 15091983},
        'gates': {'proceed_to_embodied_benchmark': True},
        'stages': {name: {'status': 'pass'} for name in ('exact_neural_predetermined', 'exact_neural_stress_150hz', 'recorded_lossless', 'embodied_senses_decode')}}
    (config / 'kaggle_exact_qualification.json').write_text(json.dumps(qualification))
    equivalence = {**basic, 'artifacts': {'genn_backend_code_sha256': backend_hash},
        'environment': {'genn_backend': 'cuda', 'connectivity_layout': 'compact_csr'},
        'required_cases': ['case' + str(i) for i in range(8)],
        'cases': [{'name': 'case' + str(i), 'status': 'pass'} for i in range(8)]}
    equivalence['report_hash'] = canonical_hash(equivalence)
    (config / 'kaggle_cuda_equivalence.json').write_text(json.dumps(equivalence))
    assert kaggle_backend.availability(tmp_path)['verified']
    (tmp_path / 'src/flybrain/genn_brain.py').write_text('changed engine')
    assert not kaggle_backend.availability(tmp_path)['verified']


def test_sdk_optional_log_encoding_error_still_validates_scientific_files(tmp_path, monkeypatch):
    calls = []
    def output(kernel, path, **kwargs):
        calls.append(kernel)
        (Path(path) / 'downloaded-proof.json').write_text('{}')
        raise UnicodeEncodeError('charmap', '\u2192', 0, 1, 'optional SDK text log')
    api = SimpleNamespace(kernels_status=lambda kernel: {'status': 'complete'}, kernels_output=output)
    monkeypatch.setattr(kaggle_backend, '_api', lambda: api)
    monkeypatch.setattr(kaggle_backend.time, 'sleep', lambda seconds: None)
    def validate(path, **kwargs):
        assert (path / 'downloaded-proof.json').is_file()
        return 'validated-scientific-output'
    monkeypatch.setattr(kaggle_backend, 'validate_download', validate)
    result = kaggle_backend.run_batch(ROOT, tmp_path,
        request={'scientific': {'duration_s': 10}}, progress=lambda event: None, resume=True)
    assert result == 'validated-scientific-output'
    assert len(calls) == 1
