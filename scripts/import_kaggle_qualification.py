"""Validate a requested Kaggle run before promoting its qualification metadata."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from flybrain.job_contracts import write_json_atomic
from flybrain.kaggle_backend import _qualified_gpu_report, validate_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-dir', type=Path, required=True)
    parser.add_argument('--request-manifest', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request_manifest.read_text(encoding='utf-8'))
    reports = list(args.download_dir.rglob('exact-recurrence-report.json'))
    equivalence = list(args.download_dir.rglob('cuda-equivalence.json'))
    if len(reports) != 1 or len(equivalence) != 1:
        raise ValueError('exactly one complete-graph report and one CUDA equivalence report are required')
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    gpu = json.loads(equivalence[0].read_text(encoding='utf-8'))
    if not _qualified_gpu_report(ROOT, report, gpu):
        raise ValueError('GPU qualification does not match the current source and complete graph')
    result = validate_download(args.download_dir, request=request)
    write_json_atomic(ROOT / 'config/kaggle_cuda_equivalence.json', gpu)
    write_json_atomic(ROOT / 'config/kaggle_exact_qualification.json', report)
    print(json.dumps({'result': 'pass', 'job_id': request['scientific']['job_id'],
        'graph': report['graph'], 'replay': str(result.replay_path)}, indent=2))


if __name__ == '__main__':
    main()
