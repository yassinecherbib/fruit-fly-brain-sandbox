from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import FAFB_SNAPSHOT


class CircuitError(ValueError):
    pass


@dataclass(frozen=True)
class CompactRegionWeights:
    """Array-backed neuropil weights for a complete graph."""

    neuron_ids: np.ndarray
    offsets: np.ndarray
    region_codes: np.ndarray
    weights: np.ndarray
    region_names: tuple[str, ...]

    def entries(self, neuron_id: int) -> tuple[np.ndarray, np.ndarray]:
        position = int(np.searchsorted(self.neuron_ids, int(neuron_id)))
        if position >= len(self.neuron_ids) or int(self.neuron_ids[position]) != int(neuron_id):
            return np.asarray([], dtype=np.int32), np.asarray([], dtype=np.float64)
        start, stop = int(self.offsets[position]), int(self.offsets[position + 1])
        return self.region_codes[start:stop], self.weights[start:stop]


@dataclass(frozen=True)
class CircuitDefinition:
    version: str
    snapshot: str
    neuron_ids: Sequence[int]
    pre_indices: Sequence[int]
    post_indices: Sequence[int]
    synapse_counts: Sequence[int]
    signs: Sequence[int]
    nt_types: Sequence[str]
    region_weights: Mapping[int, Mapping[str, float]] | CompactRegionWeights
    metadata: Mapping[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "CircuitDefinition":
        path = Path(path)
        if path.suffix == ".npz":
            return cls._load_compact(path)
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

    @classmethod
    def _load_compact(cls, path: Path) -> "CircuitDefinition":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            if str(metadata.get("snapshot")) != FAFB_SNAPSHOT:
                raise CircuitError("mixed or unsupported FAFB snapshot")
            neuron_ids = np.asarray(data["neuron_ids"], dtype=np.int64).copy()
            pre = np.asarray(data["pre"], dtype=np.int32).copy()
            post = np.asarray(data["post"], dtype=np.int32).copy()
            counts = np.asarray(data["syn_count"], dtype=np.int32).copy()
            signs = np.asarray(data["sign"], dtype=np.int8).copy()
            if not (len(pre) == len(post) == len(counts) == len(signs)):
                raise CircuitError("compact circuit edge columns have different lengths")
            if len(np.unique(neuron_ids)) != len(neuron_ids):
                raise CircuitError("compact circuit contains duplicate neuron IDs")
            if len(pre) and (pre.min() < 0 or post.min() < 0 or pre.max() >= len(neuron_ids) or post.max() >= len(neuron_ids)):
                raise CircuitError("compact circuit edge index is out of range")
            region_weights: Mapping[int, Mapping[str, float]] | CompactRegionWeights
            if "region_neuron_ids" in data.files:
                region_weights = CompactRegionWeights(
                    neuron_ids=np.asarray(data["region_neuron_ids"], dtype=np.int64).copy(),
                    offsets=np.asarray(data["region_offsets"], dtype=np.int64).copy(),
                    region_codes=np.asarray(data["region_codes"], dtype=np.int32).copy(),
                    weights=np.asarray(data["region_weights"], dtype=np.float64).copy(),
                    region_names=tuple(str(value) for value in data["region_names"].tolist()),
                )
            else:
                region_weights = {}
        seeds = {int(value) for value in metadata.get("seed_ids", [])}
        if not seeds.issubset(set(int(value) for value in neuron_ids)):
            raise CircuitError("compact circuit omitted evidence-registry seeds")
        return cls(
            version=str(metadata["circuit_version"]),
            snapshot=str(metadata["snapshot"]),
            neuron_ids=neuron_ids,
            pre_indices=pre,
            post_indices=post,
            synapse_counts=counts,
            signs=signs,
            nt_types=(),
            region_weights=region_weights,
            metadata=metadata,
        )

    @property
    def index_by_id(self) -> dict[int, int]:
        return {int(neuron_id): index for index, neuron_id in enumerate(self.neuron_ids)}


def circuit_path(root: str | Path, version: str) -> Path:
    safe = version.removeprefix("fafb-v783-")
    if safe.startswith("flight-"):
        safe = safe.replace("flight-", "flight_", 1)
    return Path(root) / "config" / "circuits" / f"circuit_{safe}.json.gz"
