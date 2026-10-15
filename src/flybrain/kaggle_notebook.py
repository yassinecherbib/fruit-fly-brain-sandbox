"""Build a private Kaggle notebook from an explicit current-source allowlist."""
import base64
import io
from pathlib import Path
import zipfile


def build_notebook(root: Path) -> dict:
    probe = (root / 'scripts/kaggle_exact_recurrence_probe.py').read_text(encoding='utf-8')
    files = list((root / 'src/flybrain').glob('*.py'))
    files += [root / 'scripts/run_genn_equivalence.py']
    files += [root / 'config' / name for name in ('dataset_manifest.json', 'circuits/circuit_500.json.gz')]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            info = zipfile.ZipInfo(path.relative_to(root).as_posix(), (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, path.read_bytes())
    setup = (
        'from pathlib import Path\n'
        f'probe_source = {probe!r}\n'
        f'source_archive = {base64.b64encode(archive.getvalue()).decode("ascii")!r}\n'
        'import base64, io, json, subprocess, sys, zipfile\n'
        "project = Path('/kaggle/working/project')\n"
        'project.mkdir(exist_ok=True)\n'
        'with zipfile.ZipFile(io.BytesIO(base64.b64decode(source_archive))) as bundle:\n'
        '    bundle.extractall(project)\n'
        "sys.path.insert(0, str(project / 'src'))\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy>=2,<3', 'pandas>=2.2,<3', 'pyarrow>=19,<23', 'brian2==2.10.1', 'psutil>=6,<8'], check=True)\n"
        "probe_path = Path('/kaggle/working/kaggle_exact_recurrence_probe.py')\n"
        "probe_path.write_text(probe_source, encoding='utf-8')\n"
        "sys.path.insert(0, '/kaggle/working')\n"
        'from kaggle_exact_recurrence_probe import configure_cuda_path, install_pygenn\n'
        'configure_cuda_path()\ninstall_pygenn()\n'
        "subprocess.run([sys.executable, str(project / 'scripts/run_genn_equivalence.py'), '--backend', 'cuda', '--layout', 'compact_csr', '--output', '/kaggle/working/cuda-equivalence.json'], check=True)\n"
        'print("CUDA recurrence equivalence passed; starting complete-graph measurements", flush=True)\n'
    )
    def cell(source):
        return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': source.splitlines(keepends=True)}
    return {'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'accelerator': 'GPU', 'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
        'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [
            '# FAFB v783 complete-graph neural GPU batch\n',
            'Private source bundle; pinned GeNN 5.4; CUDA/Brian2 equivalence precedes full-graph measurements.\n',
            'Neural simulation and recorded replay. The fly body and live sensory control are not part of this notebook.\n']},
            cell(setup), cell('%run /kaggle/working/kaggle_exact_recurrence_probe.py --skip-install --workdir /kaggle/working/flybrain-exact-recurrence\n')]}
