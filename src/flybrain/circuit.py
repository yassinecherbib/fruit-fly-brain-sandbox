from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contracts import FAFB_SNAPSHOT


class CircuitError(ValueError):
    pass


@dataclass(frozen=True)
class CircuitDefinition:
    version: str
    snapshot: str
    neuron_ids: tuple[int, ...]
    pre_indices: tuple[int, ...]
    post_indices: tuple[int, ...]
    synapse_counts: tuple[int, ...]
    signs: tuple[int, ...]
    nt_types: tuple[str, ...]
    region_weights: Mapping[int, Mapping[str, float]]
    metadata: Mapping[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "CircuitDefinition":
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        if str(data.get("snapshot")) != FAFB_SNAPSHOT:
            raise CircuitError("mixed or unsupported FAFB snapshot")
        neuron_ids = tuple(int(value) for value in data["neuron_ids"])
        if len(neuron_ids) != len(set(neuron_ids)):
            raise CircuitError("circuit contains duplicate neuron IDs")
        id_set = set(neuron_ids)
        seeds = {int(value) for value in data["metadata"].get("seed_ids", [])}
        if not seeds.issubset(id_set):
            raise CircuitError("circuit omitted evidence-registry seeds")
        edges = data["edges"]
        fields = ("pre", "post", "syn_count", "sign", "nt_type")
        lengths = {len(edges[field]) for field in fields}
        if len(lengths) != 1:
            raise CircuitError("circuit edge columns have different lengths")
        n = len(neuron_ids)
        pre = tuple(int(value) for value in edges["pre"])
        post = tuple(int(value) for value in edges["post"])
        if any(index < 0 or index >= n for index in (*pre, *post)):
            raise CircuitError("circuit edge index is out of range")
        return cls(
            version=str(data["circuit_version"]),
            snapshot=str(data["snapshot"]),
            neuron_ids=neuron_ids,
            pre_indices=pre,
            post_indices=post,
            synapse_counts=tuple(int(value) for value in edges["syn_count"]),
            signs=tuple(int(value) for value in edges["sign"]),
            nt_types=tuple(str(value) for value in edges["nt_type"]),
            region_weights={
                int(neuron_id): {str(k): float(v) for k, v in weights.items()}
                for neuron_id, weights in data.get("region_weights", {}).items()
            },
            metadata=data["metadata"],
        )

    @property
    def index_by_id(self) -> dict[int, int]:
        return {neuron_id: index for index, neuron_id in enumerate(self.neuron_ids)}


def circuit_path(root: str | Path, version: str) -> Path:
    safe = version.removeprefix("fafb-v783-")
    return Path(root) / "config" / "circuits" / f"circuit_{safe}.json.gz"

