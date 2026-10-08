from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET_MANIFEST = ROOT / "config" / "dataset_manifest.json"
OUTPUT = ROOT / "config" / "populations.json"


POPULATIONS = {
    "visual_walking": {
        "selection_query": "cell_type == LC9",
        "role": "bilateral camera-derived object-contrast proxy input to DNp09 walking pathway",
        "confidence": "anatomical and activation evidence; pixel-to-rate transfer is an uncalibrated proxy",
        "predicate": lambda df: df["cell_type"].eq("LC9"),
        "expected_count": 179,
        "citations": [
            "https://doi.org/10.1016/j.neuron.2020.07.032",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
    "visual_threat": {
        "selection_query": "cell_type == LC4",
        "role": "camera-derived looming angular expansion velocity input",
        "confidence": "high",
        "predicate": lambda df: df["cell_type"].eq("LC4"),
        "expected_count": 104,
        "citations": [
            "https://doi.org/10.1016/j.neuron.2017.05.036",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
    "attractive_odor": {
        "selection_query": "cell_type == ORN_DM1",
        "role": "bilateral vinegar-attraction olfactory receptor input",
        "confidence": "high for low-concentration vinegar; concentration-dependent",
        "predicate": lambda df: df["cell_type"].eq("ORN_DM1"),
        "expected_count": None,
        "citations": [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC2702439/",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
    "temperature_warm": {
        "selection_query": "cell_type == TRN_VP2",
        "role": "warming-responsive aristal thermosensory input",
        "confidence": "high",
        "predicate": lambda df: df["cell_type"].eq("TRN_VP2"),
        "expected_count": None,
        "citations": [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC7443704/",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
    "temperature_cool": {
        "selection_query": "cell_type starts_with TRN_VP3",
        "role": "cooling-responsive aristal thermosensory input",
        "confidence": "high",
        "predicate": lambda df: df["cell_type"].fillna("").str.startswith("TRN_VP3"),
        "expected_count": None,
        "citations": [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC7443704/",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
    "descending_forward": {
        "selection_query": "cell_type == DNp09",
        "role": "bilateral forward-walking initiation readout",
        "confidence": "high",
        "predicate": lambda df: df["cell_type"].eq("DNp09"),
        "expected_count": 2,
        "citations": [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC9435592/",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
    "descending_steering": {
        "selection_query": "cell_type == DNa02",
        "role": "right-minus-left high-gain steering readout",
        "confidence": "high",
        "predicate": lambda df: df["cell_type"].eq("DNa02"),
        "expected_count": 2,
        "citations": [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC12279373/",
            "https://github.com/flyconnectome/flywire_annotations",
        ],
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    dataset = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    if str(dataset["snapshot"]) != "783":
        raise RuntimeError("only the pinned FAFB v783 snapshot is accepted")
    artifact = next(
        item for item in dataset["artifacts"] if item["id"] == "fafb783_neuron_annotations"
    )
    path = Path(dataset["data_root"]) / Path(artifact["relative_path"])
    actual_hash = sha256(path)
    if actual_hash != artifact["sha256"]:
        raise RuntimeError(f"annotation hash mismatch: {actual_hash}")
    table = pd.read_csv(path, sep="\t", low_memory=False)

    populations = {}
    for name, spec in POPULATIONS.items():
        selected = table.loc[
            spec["predicate"](table), ["root_id", "side", "cell_type"]
        ].drop_duplicates("root_id")
        selected = selected.sort_values(["side", "root_id"], kind="stable")
        expected = spec["expected_count"]
        if expected is not None and len(selected) != expected:
            raise RuntimeError(f"{name}: expected {expected}, found {len(selected)}")
        if selected["side"].isna().any():
            raise RuntimeError(f"{name}: official side is missing")
        populations[name] = {
            "role": spec["role"],
            "coupling_enabled": True,
            "disabled_reason": None,
            "confidence": spec["confidence"],
            "selection_query": spec["selection_query"],
            "source_snapshot": "783",
            "source_file": path.name,
            "source_sha256": actual_hash,
            "evidence_citations": spec["citations"],
            "neurons": [
                {
                    "flywire_id": int(row.root_id),
                    "side": str(row.side),
                    "type": str(row.cell_type),
                }
                for row in selected.itertuples(index=False)
            ],
        }

    output = {
        "schema_version": "2.0",
        "registry_version": "fafb-v783-evidence-2026-10-08-lc9",
        "dataset": "FAFB",
        "snapshot": "783",
        "side_policy": (
            "Official soma side from flyconnectome annotations, in the fly's perspective; "
            "never inferred from row order or root ID."
        ),
        "populations": populations,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {name: len(value["neurons"]) for name, value in populations.items()},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
