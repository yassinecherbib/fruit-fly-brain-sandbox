from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.evidence import EvidenceRegistry  # noqa: E402


NEURON_COUNT = 138_639
EDGE_COUNT = 15_091_983


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _region_arrays(path: Path, valid_ids: set[int]) -> dict[str, np.ndarray]:
    totals: defaultdict[tuple[int, str], int] = defaultdict(int)
    for chunk in pd.read_csv(
        path,
        compression="gzip",
        usecols=["pre_root_id", "neuropil", "syn_count"],
        chunksize=750_000,
    ):
        chunk = chunk[chunk["pre_root_id"].isin(valid_ids)]
        grouped = chunk.groupby(["pre_root_id", "neuropil"], sort=False)["syn_count"].sum()
        for (neuron_id, region), count in grouped.items():
            totals[(int(neuron_id), str(region))] += int(count)
    items = sorted((neuron_id, region, count) for (neuron_id, region), count in totals.items())
    region_names = sorted({region for _, region, _ in items})
    region_code = {name: index for index, name in enumerate(region_names)}
    unique_ids = np.asarray(sorted({neuron_id for neuron_id, _, _ in items}), dtype=np.int64)
    id_position = {int(value): index for index, value in enumerate(unique_ids)}
    counts_by_id = np.zeros(len(unique_ids), dtype=np.int64)
    totals_by_id = np.zeros(len(unique_ids), dtype=np.float64)
    for neuron_id, _, count in items:
        position = id_position[neuron_id]
        counts_by_id[position] += 1
        totals_by_id[position] += count
    offsets = np.concatenate(([0], np.cumsum(counts_by_id))).astype(np.int64)
    codes = np.asarray([region_code[region] for _, region, _ in items], dtype=np.int16)
    weights = np.asarray(
        [count / totals_by_id[id_position[neuron_id]] for neuron_id, _, count in items],
        dtype=np.float32,
    )
    return {
        "region_neuron_ids": unique_ids,
        "region_offsets": offsets,
        "region_codes": codes,
        "region_weights": weights,
        "region_names": np.asarray(region_names, dtype="U32"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the compact complete FAFB v783 circuit")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\fruit-fly-data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-regions", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        raise ValueError("--output must end in .npz")
    model = args.data_root / "flywire" / "FAFB_v783" / "model-ready"
    annotations = args.data_root / "flywire" / "FAFB_v783" / "codex-annotations"
    completeness = model / "Completeness_783.csv"
    connectivity = model / "Connectivity_783.parquet"
    region_source = annotations / "connections_princeton.csv.gz"
    for path in (completeness, connectivity):
        if not path.exists():
            raise FileNotFoundError(path)

    neurons = pd.read_csv(completeness, usecols=["Unnamed: 0"])["Unnamed: 0"].to_numpy(np.int64)
    if len(neurons) != NEURON_COUNT or len(np.unique(neurons)) != NEURON_COUNT:
        raise RuntimeError(f"expected {NEURON_COUNT} unique completion IDs")
    table = pq.read_table(
        connectivity,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
    )
    if table.num_rows != EDGE_COUNT:
        raise RuntimeError(f"expected {EDGE_COUNT} aggregated directed edges")
    pre = np.asarray(table["Presynaptic_Index"], dtype=np.int32)
    post = np.asarray(table["Postsynaptic_Index"], dtype=np.int32)
    syn_count = np.asarray(table["Connectivity"], dtype=np.int32)
    sign = np.asarray(table["Excitatory"], dtype=np.int8)
    if pre.min() < 0 or post.min() < 0 or pre.max() >= len(neurons) or post.max() >= len(neurons):
        raise RuntimeError("connectivity index is outside the completion registry")
    if set(np.unique(sign).tolist()) - {-1, 0, 1}:
        raise RuntimeError("connectivity sign column contains unsupported values")
    registry = EvidenceRegistry.load(ROOT / "config" / "populations.json")
    if set(registry.all_ids) - set(int(value) for value in neurons):
        raise RuntimeError("complete graph omits production evidence IDs")

    metadata = {
        "circuit_version": "fafb-v783-complete",
        "snapshot": "783",
        "seed_ids": [str(value) for value in registry.all_ids],
        "neurons": NEURON_COUNT,
        "aggregated_directed_edges": EDGE_COUNT,
        "source_hashes": {
            "completeness": _sha256(completeness),
            "connectivity": _sha256(connectivity),
            "region_connections": _sha256(region_source) if region_source.exists() else None,
        },
    }
    payload: dict[str, np.ndarray] = {
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
        "neuron_ids": neurons,
        "pre": pre,
        "post": post,
        "syn_count": syn_count,
        "sign": sign,
    }
    if not args.skip_regions:
        if not region_source.exists():
            raise FileNotFoundError(region_source)
        payload.update(_region_arrays(region_source, set(int(value) for value in neurons)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **payload)
    result = {
        "output": str(args.output),
        "sha256": _sha256(args.output),
        "bytes": args.output.stat().st_size,
        **metadata,
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
