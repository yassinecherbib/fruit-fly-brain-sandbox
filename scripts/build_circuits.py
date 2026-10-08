from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.transmitters import transmitter_effect
SIZES = (500, 1000, 2000, 5000)
SIGN_BY_NT = {
    "ACH": 1,
    "DA": 1,
    "OCT": 1,
    "SER": 1,
    "GABA": -1,
    "GLUT": -1,
}


def bfs_distances(
    edges: pd.DataFrame,
    seeds: set[int],
    *,
    reverse: bool,
    max_hops: int,
) -> dict[int, int]:
    source = "post_root_id" if reverse else "pre_root_id"
    target = "pre_root_id" if reverse else "post_root_id"
    distances = {value: 0 for value in seeds}
    frontier = set(seeds)
    for depth in range(1, max_hops + 1):
        if not frontier:
            break
        values = edges.loc[edges[source].isin(frontier), target].unique()
        new = {int(value) for value in values if int(value) not in distances}
        for value in new:
            distances[value] = depth
        frontier = new
    return distances


def node_strength(edges: pd.DataFrame) -> dict[int, int]:
    totals: defaultdict[int, int] = defaultdict(int)
    for series in (
        edges.groupby("pre_root_id", sort=False)["syn_count"].sum(),
        edges.groupby("post_root_id", sort=False)["syn_count"].sum(),
    ):
        for neuron_id, value in series.items():
            totals[int(neuron_id)] += int(value)
    return totals


def select_ranked_nodes(
    edges: pd.DataFrame,
    input_ids: set[int],
    output_ids: set[int],
    seed_order: list[int],
    max_size: int,
) -> tuple[list[int], dict[str, int]]:
    reverse_distance = bfs_distances(
        edges, output_ids, reverse=True, max_hops=4
    )
    forward_distance = {value: 0 for value in input_ids}
    frontier = set(input_ids)
    for depth in range(1, 5):
        if not frontier:
            break
        candidates = edges.loc[
            edges["pre_root_id"].isin(frontier), "post_root_id"
        ].unique()
        new = {
            int(value)
            for value in candidates
            if int(value) not in forward_distance
            and reverse_distance.get(int(value), 99) + depth <= 4
        }
        for value in new:
            forward_distance[value] = depth
        frontier = new
    path_nodes = {
        value
        for value, fdepth in forward_distance.items()
        if fdepth + reverse_distance.get(value, 99) <= 4
    }
    path_nodes.update(input_ids)
    path_nodes.update(output_ids)
    strength = node_strength(edges)
    anchor = set(path_nodes) | set(seed_order)
    touches = edges[
        edges["pre_root_id"].isin(anchor) | edges["post_root_id"].isin(anchor)
    ]
    boundary: defaultdict[int, int] = defaultdict(int)
    for row in touches.itertuples(index=False):
        pre = int(row.pre_root_id)
        post = int(row.post_root_id)
        weight = int(row.syn_count)
        if pre in anchor and post not in anchor:
            boundary[post] += weight
        if post in anchor and pre not in anchor:
            boundary[pre] += weight

    seeds = list(dict.fromkeys(seed_order))
    ranked_paths = sorted(
        path_nodes - set(seeds),
        key=lambda value: (-boundary[value], -strength.get(value, 0), value),
    )
    ranked_boundary = sorted(
        set(boundary) - path_nodes - set(seeds),
        key=lambda value: (-boundary[value], -strength.get(value, 0), value),
    )
    ranked_global = sorted(
        set(strength) - path_nodes - set(seeds) - set(ranked_boundary),
        key=lambda value: (-strength.get(value, 0), value),
    )
    ranked = (seeds + ranked_paths + ranked_boundary + ranked_global)[:max_size]
    return ranked, {
        "path_nodes_found": len(path_nodes),
        "reverse_reachable_within_4": len(reverse_distance),
        "forward_path_reachable_within_4": len(forward_distance),
    }


def region_weights(raw: pd.DataFrame, selected: set[int]) -> dict[str, dict[str, float]]:
    outgoing = raw[raw["pre_root_id"].isin(selected)][
        ["pre_root_id", "neuropil", "syn_count"]
    ].rename(columns={"pre_root_id": "neuron_id"})
    incoming = raw[raw["post_root_id"].isin(selected)][
        ["post_root_id", "neuropil", "syn_count"]
    ].rename(columns={"post_root_id": "neuron_id"})
    combined = pd.concat([outgoing, incoming], ignore_index=True)
    grouped = combined.groupby(
        ["neuron_id", "neuropil"], observed=True, sort=False
    )["syn_count"].sum()
    totals = grouped.groupby(level=0).sum()
    result: dict[str, dict[str, float]] = {}
    for (neuron_id, neuropil), count in grouped.items():
        result.setdefault(str(int(neuron_id)), {})[str(neuropil)] = round(
            float(count / totals.loc[neuron_id]), 8
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--registry", type=Path, default=ROOT / "config/populations.json")
    parser.add_argument("--variant", choices=("walking", "flight"), default="walking")
    parser.add_argument("--unknown-nt-policy", choices=("error", "legacy_zero", "excitatory", "inhibitory"), default="error")
    args = parser.parse_args()
    sizes = tuple(sorted(set(args.sizes)))
    if not sizes or sizes[-1] > 5000 or sizes[0] < 1:
        raise ValueError("sizes must be between 1 and 5000")

    dataset = json.loads((ROOT / "config" / "dataset_manifest.json").read_text())
    registry = json.loads(args.registry.read_text())
    if str(dataset["snapshot"]) != "783" or str(registry["snapshot"]) != "783":
        raise RuntimeError("mixed FAFB snapshots are forbidden")
    data_root = Path(dataset["data_root"])
    connection_path = data_root / dataset["paths"]["codex_annotations"] / "connections_princeton.csv.gz"
    completeness_path = data_root / dataset["paths"]["model_ready"] / "Completeness_783.csv"
    raw = pd.read_csv(
        connection_path,
        compression="gzip",
        dtype={
            "pre_root_id": "int64",
            "post_root_id": "int64",
            "neuropil": "category",
            "syn_count": "int32",
            "nt_type": "category",
        },
    )
    raw = raw[raw["syn_count"] >= 5]
    valid_ids = set(
        pd.read_csv(completeness_path, index_col=0).index.astype("int64").tolist()
    )
    population_order = (
        "visual_walking",
        "visual_threat",
        "attractive_odor",
        "temperature_warm",
        "temperature_cool",
        "descending_forward",
        "descending_steering",
    )
    if args.variant == "flight":
        population_order += ("visual_flight_motion", "descending_flight_initiation", "descending_flight_power")
    ids_by_population = {
        key: [int(row["flywire_id"]) for row in registry["populations"][key]["neurons"]]
        for key in population_order
        if registry["populations"][key]["coupling_enabled"]
    }
    seed_order = [value for key in population_order for value in ids_by_population[key]]
    unknown = set(seed_order) - valid_ids
    if unknown:
        raise RuntimeError(f"registry has unknown v783 IDs: {sorted(unknown)}")
    input_ids = set(
        value
        for key in (
            "visual_walking",
            "visual_threat",
            "attractive_odor",
            "temperature_warm",
            "temperature_cool",
        )
        for value in ids_by_population[key]
    )
    output_ids = set(ids_by_population["descending_forward"]) | set(
        ids_by_population["descending_steering"]
    )
    if args.variant == "flight":
        output_ids = set(ids_by_population["descending_flight_initiation"]) | set(ids_by_population["descending_flight_power"])
        input_ids.update(ids_by_population["visual_flight_motion"])

    transmitter = (
        raw[["pre_root_id", "nt_type"]]
        .drop_duplicates("pre_root_id")
        .set_index("pre_root_id")["nt_type"]
        .astype(str)
        .to_dict()
    )
    edges = (
        raw.groupby(["pre_root_id", "post_root_id"], observed=True, sort=False)["syn_count"]
        .sum()
        .reset_index()
    )
    ranked, selection_stats = select_ranked_nodes(
        edges, input_ids, output_ids, seed_order, sizes[-1]
    )
    if len(ranked) < sizes[-1]:
        raise RuntimeError(f"only {len(ranked)} eligible nodes found")
    output_dir = ROOT / "config" / "circuits"
    output_dir.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        neuron_ids = ranked[:size]
        selected = set(neuron_ids)
        index = {value: idx for idx, value in enumerate(neuron_ids)}
        subset = edges[
            edges["pre_root_id"].isin(selected)
            & edges["post_root_id"].isin(selected)
        ].sort_values(["pre_root_id", "post_root_id"], kind="stable")
        nt_types = [transmitter.get(int(value), "UNKNOWN") for value in subset["pre_root_id"]]
        effects = [transmitter_effect(value, unknown_policy=args.unknown_nt_policy) for value in nt_types]
        payload = {
            "schema_version": "1.0",
            "circuit_version": f"fafb-v783-{'flight-' if args.variant == 'flight' else ''}{size}",
            "snapshot": "783",
            "neuron_ids": [str(value) for value in neuron_ids],
            "edges": {
                "pre": [index[int(value)] for value in subset["pre_root_id"]],
                "post": [index[int(value)] for value in subset["post_root_id"]],
                "syn_count": [int(value) for value in subset["syn_count"]],
                "sign": [value.sign for value in effects],
                "nt_type": nt_types,
            },
            "region_weights": region_weights(raw, selected),
            "metadata": {
                "selection_algorithm": "fafb-strong-path-v1",
                "selection_description": (
                    "All evidence-registry seeds; strongest directed paths of at most four "
                    "5+-synapse hops from sensory inputs to DNp09/DNa02; strongest connected "
                    "boundary neurons; deterministic weighted-degree tie-break by root ID."
                ),
                "seed_ids": [str(value) for value in seed_order],
                "input_ids": [str(value) for value in sorted(input_ids)],
                "output_ids": [str(value) for value in sorted(output_ids)],
                "minimum_synapses": 5,
                "neuron_count": size,
                "edge_count": len(subset),
                "transmitter_policy": {"unknown": args.unknown_nt_policy, "receptor_specific": False,
                    "modulatory": "legacy excitatory approximation; modulation is not simulated",
                    "category_edge_counts": {category: sum(value.category == category for value in effects)
                        for category in ("excitatory", "inhibitory", "modulatory_uncertain", "unknown")}},
                **selection_stats,
            },
        }
        path = output_dir / f"circuit_{'flight_' if args.variant == 'flight' else ''}{size}.json.gz"
        if args.variant == "flight":
            payload["metadata"]["selection_description"] = "Evidence seeds and strongest directed sensory-to-DNp01/DNg02 paths, at most four 5+-synapse hops; same deterministic ranking and transmitter policy as walking."
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as handle:
            json.dump(payload, handle, separators=(",", ":"))
        print(f"{path}: {size} neurons, {len(subset)} edges")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
