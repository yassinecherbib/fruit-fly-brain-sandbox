"""Verify the GPU experiment before making its recorded 3D preview available."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.evidence import EvidenceRegistry
from flybrain.exact_recurrence import manifest_hash
from flybrain.job_contracts import canonical_hash, write_json_atomic
from flybrain.kaggle_backend import validate_download


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--download-dir",type=Path,required=True)
    parser.add_argument("--source-manifest",type=Path,required=True)
    args=parser.parse_args()
    directory=args.download_dir.resolve()
    if not directory.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("download folder must be inside this project's run folder")
    request=json.loads((directory / "request-manifest.json").read_text(encoding="utf-8"))
    scientific=request["scientific"]
    source=json.loads(args.source_manifest.read_text(encoding="utf-8"))
    if source["bundle_sha256"] != request["scientific"]["code_version"]:
        raise ValueError("Kaggle output is not from the submitted source bundle")
    equivalence=json.loads((directory / "cuda-equivalence.json").read_text(encoding="utf-8"))
    digest=equivalence.pop("report_hash")
    if canonical_hash(equivalence)!=digest or equivalence.get("result")!="pass" or equivalence.get("exact_recurrence_hash")!=manifest_hash():
        raise ValueError("fresh GPU recurrence equivalence failed")
    if equivalence["environment"].get("genn_backend")!="cuda" or equivalence["environment"].get("connectivity_layout")!="compact_csr":
        raise ValueError("GPU check used the wrong connectivity layout")
    reports=list(directory.rglob("exact-recurrence-report.json"))
    if len(reports)!=1:
        raise ValueError("expected exactly one full-brain experiment report")
    result=validate_download(reports[0].parent,request=request,research_only=True)
    registry=EvidenceRegistry.load(ROOT / "config/populations.json")
    report=result.manifest["report"]
    performance=report["stages"]["production_closed_loop"]
    info={"state":"ready","validation_scope":"research_integrity",
        "notebook_url":"https://www.kaggle.com/code/yassinepg1/fafb-v783-embodied-gpu",
        "message":"Full brain · verified recording · walking validation failed" if not report["validation"].get("gait_valid") else "Full brain · verified research recording",
        "replay_relative_path":result.replay_path.relative_to(ROOT).as_posix(),
        "replay_sha256":report["artifacts"]["replay_sha256"],
        "request":request,"validation":report["validation"],"performance":performance,
        "output_ids":[str(v) for key in ("descending_forward","descending_steering") for v in registry.ids(key)]}
    info["message"] += f" · {scientific['duration_s']:g} s · seed {scientific['seed']}"
    write_json_atomic(ROOT / "runs/research-recording.json",info)
    print(json.dumps({k:v for k,v in info.items() if k not in {"request","output_ids"}},indent=2))


if __name__=="__main__":
    main()
