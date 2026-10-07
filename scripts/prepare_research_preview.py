"""Build a fast annotated browser derivative of an already verified GPU run."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.circuit import CompactRegionWeights
from flybrain.job_contracts import write_json_atomic
from flybrain.recording import file_sha256
from flybrain.research_replay import build_preview


def main():
    manifest = ROOT / "runs/research-recording.json"
    info = json.loads(manifest.read_text(encoding="utf-8"))
    source = (ROOT / info["replay_relative_path"]).resolve()
    if not source.is_relative_to((ROOT / "runs").resolve()) or file_sha256(source) != info["replay_sha256"]:
        raise ValueError("verified scientific recording identity does not match")
    dataset = json.loads((ROOT / "config/dataset_manifest.json").read_text())
    graph = Path(dataset["data_root"]) / dataset["paths"]["model_ready"] / "circuit_complete_v783.npz"
    with np.load(graph, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        for key, expected in info["request"]["scientific"]["dataset_hashes"].items():
            if metadata["source_hashes"].get(key) != expected:
                raise ValueError("annotation graph differs from the recorded neural graph")
        weights = CompactRegionWeights(data["region_neuron_ids"], data["region_offsets"],
            data["region_codes"], data["region_weights"], tuple(data["region_names"].tolist()))
    destination = source.with_name("browser-preview.parquet")
    provenance = build_preview(source, destination, output_ids=info["output_ids"], region_weights=weights)
    if provenance["source_sha256"] != info["replay_sha256"]:
        raise ValueError("scientific recording changed during preview preparation")
    provenance["annotation_graph_sha256"] = file_sha256(graph)
    provenance["annotation_source_hashes"] = metadata["source_hashes"]
    info.update(preview_relative_path=destination.relative_to(ROOT).as_posix(),
                preview_sha256=provenance["preview_sha256"], preview_provenance=provenance)
    write_json_atomic(manifest, info)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
