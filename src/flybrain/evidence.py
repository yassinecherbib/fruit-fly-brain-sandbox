from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contracts import FAFB_SNAPSHOT


class EvidenceError(ValueError):
    pass


@dataclass(frozen=True)
class EvidenceRegistry:
    version: str
    snapshot: str
    populations: Mapping[str, Mapping[str, Any]]

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if str(data.get("snapshot")) != FAFB_SNAPSHOT:
            raise EvidenceError(
                f"registry snapshot {data.get('snapshot')} is not FAFB v{FAFB_SNAPSHOT}"
            )
        registry = cls(
            version=str(data["registry_version"]),
            snapshot=str(data["snapshot"]),
            populations=data["populations"],
        )
        registry.validate()
        return registry

    def validate(self) -> None:
        seen: dict[int, str] = {}
        for key, population in self.populations.items():
            enabled = bool(population.get("coupling_enabled", False))
            neurons = population.get("neurons", [])
            if enabled and not neurons:
                raise EvidenceError(f"enabled population {key} has no neurons")
            for neuron in neurons:
                neuron_id = int(neuron["flywire_id"])
                if neuron_id <= 0:
                    raise EvidenceError(f"invalid neuron ID in {key}")
                if neuron.get("side") not in {"left", "right", "midline", "unknown"}:
                    raise EvidenceError(f"invalid side for {neuron_id}")
                previous = seen.get(neuron_id)
                if previous and previous != key:
                    raise EvidenceError(
                        f"neuron {neuron_id} appears in both {previous} and {key}"
                    )
                seen[neuron_id] = key

        required_counts = {
            "visual_threat": 104,
            "descending_forward": 2,
            "descending_steering": 2,
        }
        if "visual_walking" in self.populations:
            required_counts["visual_walking"] = 179
        if "descending_flight_initiation" in self.populations:
            required_counts["visual_flight_motion"] = 22
            required_counts["descending_flight_initiation"] = 2
            required_counts["descending_flight_power"] = 25
        for key, count in required_counts.items():
            actual = len(self.populations.get(key, {}).get("neurons", []))
            if actual != count:
                raise EvidenceError(f"{key} must contain {count} neurons, found {actual}")

    def ids(self, key: str, *, enabled_only: bool = True) -> tuple[int, ...]:
        population = self.populations.get(key, {})
        if enabled_only and not population.get("coupling_enabled", False):
            return ()
        return tuple(int(row["flywire_id"]) for row in population.get("neurons", []))

    @property
    def population_ids(self) -> dict[str, tuple[int, ...]]:
        return {key: self.ids(key) for key in self.populations}

    @property
    def sides(self) -> dict[int, str]:
        return {
            int(row["flywire_id"]): str(row["side"])
            for population in self.populations.values()
            for row in population.get("neurons", [])
        }

    @property
    def citations(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                citation
                for population in self.populations.values()
                for citation in population.get("evidence_citations", [])
            )
        )

    @property
    def all_ids(self) -> tuple[int, ...]:
        return tuple(
            dict.fromkeys(
                neuron_id
                for key in self.populations
                for neuron_id in self.ids(key)
            )
        )

