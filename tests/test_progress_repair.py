import json
import queue
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flybrain.runtime import RunHandle, RunManager
from flybrain.circuit import CompactRegionWeights
from flybrain.recording import file_sha256
from flybrain.replay import build_neural_replay, write_replay


def test_verified_msvc_environment_is_reused_by_distutils(monkeypatch):
    import os
    from flybrain import toolchain
    monkeypatch.delenv('DISTUTILS_USE_SDK', raising=False)
    monkeypatch.setenv('LIB', 'verified-sdk-libraries')
    monkeypatch.setattr(toolchain.shutil, 'which', lambda name: 'verified-cl.exe')
    monkeypatch.setattr(toolchain, '_has_io_header', lambda: True)
    monkeypatch.setattr(toolchain, '_canonicalise_windows_environment', lambda: None)
    toolchain.ensure_msvc_environment.cache_clear()
    try:
        assert toolchain.ensure_msvc_environment()['cython_compile_verified']
        sdk_mode = os.environ.get('DISTUTILS_USE_SDK')
        assert sdk_mode == '1'
    finally:
        toolchain.ensure_msvc_environment.cache_clear()


def test_initialization_stage_and_recording_progress_survive_poll(tmp_path):
    manager = RunManager(tmp_path)
    messages = queue.Queue()
    handle = RunHandle('test', SimpleNamespace(is_alive=lambda: True), messages, queue.Queue())
    manager.runs['test'] = handle
    messages.put({'type': 'status', 'state': 'initializing', 'stage': 'Compiling neural backend', 'run_dir': 'saved'})
    first = manager.poll('test')
    assert first['progress']['stage'] == 'Compiling neural backend'
    assert first['state'] == 'initializing'
    assert first['wall_elapsed_s'] >= 0
    messages.put({'type': 'telemetry', 'data': {'state': 'running', 'time_s': .05},
                  'progress': {'frames_captured': 1, 'spikes_captured': 330, 'stage': 'Simulating'}})
    result = manager.poll('test')
    assert result['progress']['spikes_captured'] == 330
    assert result['progress']['run_dir'] == 'saved'
    assert result['latest']['time_s'] == .05


def test_refresh_endpoint_recovers_actual_run_configuration(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from flybrain import api
    manager = RunManager(tmp_path)
    handle = RunHandle('recover', SimpleNamespace(is_alive=lambda: True), queue.Queue(), queue.Queue(),
        state='paused', config={'backend': 'numpy', 'duration_s': 5, 'seed': 7})
    handle.progress.update(stage='Paused', frames_captured=11, spikes_captured=3989)
    manager.runs['recover'] = handle
    monkeypatch.setattr(api, 'runs', manager)
    with TestClient(api.app) as client:
        response = client.get('/api/runs')
    assert response.status_code == 200
    recovered = response.json()['runs'][0]
    assert recovered['state'] == 'paused'
    assert recovered['config']['duration_s'] == 5
    assert recovered['progress']['spikes_captured'] == 3989


def test_derived_preview_preserves_counts_and_original_and_restores_regions(tmp_path):
    from flybrain.research_replay import build_preview, frames
    folder = tmp_path / 'runs'
    folder.mkdir()
    source = folder / 'original.parquet'
    preview = folder / 'browser.parquet'
    spikes = pa.table({'time_s': [.0001] * 2001 + [.0501], 'flywire_id': ['1'] * 2001 + ['2']})
    table = build_neural_replay(spikes, duration_s=1.05, manifest_id='test', seed=7)
    data = table.to_pydict()
    brain = json.loads(data['brain_json'][0])
    brain['rates_hz'] = {'1': 20, '2': 10}
    data['brain_json'][0] = json.dumps(brain)
    write_replay(pa.table(data), source)
    original_hash = file_sha256(source)
    weights = CompactRegionWeights(np.array([1, 2]), np.array([0, 2, 3]),
        np.array([0, 1, 0]), np.array([.25, .75, 1.]), ('A', 'B'))
    details = build_preview(source, preview, output_ids=['2'], region_weights=weights)
    assert file_sha256(source) == original_hash
    assert details['source_sha256'] == original_hash
    assert details['spikes_recorded'] == 2002
    assert pq.ParquetFile(preview).metadata.num_row_groups == 2
    info = {'state': 'ready', 'replay_relative_path': 'runs/original.parquet',
        'replay_sha256': original_hash, 'output_ids': ['2'],
        'preview_relative_path': 'runs/browser.parquet', 'preview_sha256': file_sha256(preview)}
    (folder / 'research-recording.json').write_text(json.dumps(info))
    page = frames(tmp_path, 0, 20)
    brain = page['frames'][0]['brain']
    assert brain['recorded_spike_count'] == 2001
    assert brain['cumulative_spike_count'] == 2001
    assert len(brain['spikes']) <= 1000
    assert brain['region_activity'] == pytest.approx({'A': 12, 'B': 20})
    assert brain['rates_hz'] == {'2': 10}
    preview.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        frames(tmp_path, 0, 20)
