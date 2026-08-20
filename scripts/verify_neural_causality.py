from __future__ import annotations

import collections
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.brain import PersistentBrian2Brain  # noqa: E402
from flybrain.circuit import CircuitDefinition  # noqa: E402
from flybrain.evidence import EvidenceRegistry  # noqa: E402


CONDITIONS = {
    "baseline": None,
    "visual_threat": "visual_threat",
    "attractive_odor": "attractive_odor",
    "temperature_warm": "temperature_warm",
    "temperature_cool": "temperature_cool",
}


def structural_reachability(
    circuit: CircuitDefinition, sources: set[int], outputs: set[int]
) -> dict[str, int | None]:
    adjacency: dict[int, set[int]] = collections.defaultdict(set)
    for pre, post in zip(circuit.pre_indices, circuit.post_indices):
        adjacency[circuit.neuron_ids[pre]].add(circuit.neuron_ids[post])
    result = {str(value): None for value in outputs}
    frontier = set(sources)
    seen = set(frontier)
    for depth in range(1, 5):
        frontier = {post for pre in frontier for post in adjacency[pre]} - seen
        seen.update(frontier)
        for output in outputs & frontier:
            if result[str(output)] is None:
                result[str(output)] = depth
    return result


def simulate(
    circuit: CircuitDefinition,
    registry: EvidenceRegistry,
    population: str | None,
    *,
    seed: int,
) -> dict[str, int]:
    output_ids = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
    brain = PersistentBrian2Brain(
        circuit,
        seed=seed,
        background_rate_hz=2.0,
        selected_rate_ids=output_ids,
    )
    drives = {} if population is None else {value: 150.0 for value in registry.ids(population)}
    counts: collections.Counter[int] = collections.Counter()
    for index in range(20):
        step = brain.step(index * 0.05, drives, window_s=0.05)
        counts.update(
            spike.neuron_id for spike in step.spikes if spike.neuron_id in output_ids
        )
    result = {str(value): counts[value] for value in output_ids}
    del brain
    gc.collect()
    return result


def main() -> int:
    registry = EvidenceRegistry.load(ROOT / "config" / "populations.json")
    circuit = CircuitDefinition.load(ROOT / "config" / "circuits" / "circuit_500.json.gz")
    outputs = set((*registry.ids("descending_forward"), *registry.ids("descending_steering")))
    conditions = {
        name: simulate(circuit, registry, population, seed=11)
        for name, population in CONDITIONS.items()
    }
    baseline = conditions["baseline"]
    changed_outputs = {
        name: [value for value in outputs if counts[str(value)] != baseline[str(value)]]
        for name, counts in conditions.items()
        if name != "baseline"
    }
    reachability = {
        name: structural_reachability(circuit, set(registry.ids(name)), outputs)
        for name in CONDITIONS
        if name != "baseline"
    }
    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "circuit_version": circuit.version,
        "seed": 11,
        "duration_per_condition_s": 1.0,
        "background_rate_hz": 2.0,
        "sensory_drive_hz": 150.0,
        "descending_spike_counts": conditions,
        "outputs_changed_from_paired_baseline": {
            name: [str(value) for value in values]
            for name, values in changed_outputs.items()
        },
        "shortest_retained_path_hops": reachability,
        "passed": all(changed_outputs.values())
        and all(
            any(depth is not None for depth in by_output.values())
            for by_output in reachability.values()
        ),
        "interpretation": (
            "Paired deterministic runs show that verified sensory population drive changes "
            "descending spike counts through retained v783 edges. This is a model result, "
            "not a behavioral claim or measured physiology."
        ),
    }
    (ROOT / "config" / "causality_report.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
