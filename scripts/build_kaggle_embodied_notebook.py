"""Package an explicit source allowlist for a private, reproducible Kaggle run."""
from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build(stage: Path) -> Path:
    files = list((ROOT / "src" / "flybrain").glob("*.py"))
    files += [ROOT / "scripts" / name for name in (
        "run_embodied_batch.py", "run_genn_equivalence.py",
        "build_complete_circuit.py", "kaggle_exact_recurrence_probe.py",
    )]
    files += [ROOT / "config" / name for name in (
        "populations.json", "dataset_manifest.json", "circuits/circuit_500.json.gz",
    )]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            bundle.writestr(path.relative_to(ROOT).as_posix(), path.read_bytes())
    encoded = base64.b64encode(archive.getvalue()).decode("ascii")
    source_hash = sha256(archive.getvalue()).hexdigest()
    setup = f'''import base64, io, json, os, subprocess, sys, zipfile
from pathlib import Path
os.environ['MUJOCO_GL'] = 'egl'
project = Path('/kaggle/working/project')
project.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
    bundle.extractall(project)
sys.path.insert(0, str(project / 'src'))
sys.path.insert(0, str(project / 'scripts'))
def run(args):
    subprocess.run(args, check=True, cwd=project)
run([sys.executable, '-m', 'pip', 'install', 'numpy>=2,<3', 'pandas>=2.2,<3',
     'pyarrow>=19,<23', 'brian2==2.10.1', 'psutil>=6,<8', 'mujoco==3.9.0',
     'git+https://github.com/NeLy-EPFL/flygym.git@38c8ec61034cd59bc5ba0de20688d4a3c0000d60'])
from kaggle_exact_recurrence_probe import configure_cuda_path, install_pygenn
configure_cuda_path()
install_pygenn()
run([sys.executable, 'scripts/run_genn_equivalence.py', '--backend', 'cuda',
     '--layout', 'compact_csr',
     '--output', '/kaggle/working/cuda-equivalence.json'])
'''
    experiment = f'''from kaggle_exact_recurrence_probe import prepare_upstream
from flybrain.job_contracts import build_request_manifest, write_json_atomic
from flybrain.recording import file_sha256
import shutil
upstream = prepare_upstream(Path('/kaggle/working'))
data = Path('/kaggle/working/data')
model = data / 'flywire/FAFB_v783/model-ready'
model.mkdir(parents=True, exist_ok=True)
for src, dest in [('2025_Completeness_783.csv', 'Completeness_783.csv'),
                  ('2025_Connectivity_783.parquet', 'Connectivity_783.parquet')]:
    shutil.copyfile(upstream / 'data' / src, model / dest)
circuit = data / 'fafb-v783-complete.npz'
run([sys.executable, 'scripts/build_complete_circuit.py', '--data-root', str(data),
     '--output', str(circuit), '--skip-regions'])
request = build_request_manifest(
    job_id='kaggle-full-brain-20261006', nonce={source_hash[:24]!r},
    backend='kaggle_genn', mode='embodied', duration_s=10, seed=7,
    stimulus={{'odor_intensity': 1.0, 'threat_size_deg': 60.0,
              'threat_speed_mm_s': 20.0, 'threat_trajectory': 'pursuit'}},
    stimulus_events=[], dataset_hashes={{
        'completeness': file_sha256(model / 'Completeness_783.csv'),
        'connectivity': file_sha256(model / 'Connectivity_783.parquet')}},
    code_version={source_hash!r})
write_json_atomic('/kaggle/working/request-manifest.json', request)
output = Path('/kaggle/working/flybrain-embodied-result')
run([sys.executable, 'scripts/run_embodied_batch.py', '--backend', 'cuda',
     '--scientific-upgrade', '--request-manifest', '/kaggle/working/request-manifest.json',
     '--circuit', str(circuit), '--output-dir', str(output)])
print((output / 'exact-recurrence-report.json').read_text())
'''
    notebook = {"nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": [
            "# Complete FAFB v783 / FlyGym GPU experiment\n",
            "10 seconds of recorded simulation; native 0.1 ms neural and physics steps.\n",
            "GPU recurrence equivalence is checked before the full graph runs. No direct motor background drive.\n",
            "Neuropil annotations are omitted from this compact build; all neurons and weighted signed connections are retained.\n"]}]
        + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": code.splitlines(keepends=True)} for code in (setup, experiment)]}
    stage.mkdir(parents=True, exist_ok=True)
    path = stage / "fafb_embodied_gpu.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    metadata = {"id": "yassinepg1/fafb-v783-embodied-gpu", "title": "FAFB v783 embodied GPU",
        "code_file": path.name, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaP100", "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (stage / "source-manifest.json").write_text(json.dumps({"bundle_sha256": source_hash,
        "files": [p.relative_to(ROOT).as_posix() for p in sorted(files)]}, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.stage))
