from __future__ import annotations

from collections import defaultdict
from typing import Dict, Mapping

from .contracts import BrainStep


class RegionActivityAggregator:
    """Compute a synapse-weighted neuropil activity proxy.

    A neuron's rate is distributed across the neuropils in which its outgoing
    synapses were observed. Values are a visualization proxy, not calcium data.
    """

    def __init__(
        self,
        neuron_to_region: Mapping[int, str] | None = None,
        neuron_region_weights: Mapping[int, Mapping[str, float]] | None = None,
    ) -> None:
        self.weights: dict[int, dict[str, float]] = {}
        if neuron_to_region:
            self.weights.update(
                {int(key): {str(value): 1.0} for key, value in neuron_to_region.items()}
            )
        if neuron_region_weights:
            for key, values in neuron_region_weights.items():
                positive = {str(region): max(0.0, float(weight)) for region, weight in values.items()}
                total = sum(positive.values())
                if total:
                    self.weights[int(key)] = {
                        region: weight / total for region, weight in positive.items()
                    }

    def rates_by_region(self, step: BrainStep) -> Dict[str, float]:
        sums: defaultdict[str, float] = defaultdict(float)
        weight_sums: defaultdict[str, float] = defaultdict(float)
        for neuron_id, rate in step.rates_hz.items():
            for region, weight in self.weights.get(int(neuron_id), {}).items():
                sums[region] += float(rate) * weight
                weight_sums[region] += weight
        return {
            region: sums[region] / weight_sums[region]
            for region in sums
            if weight_sums[region] > 0
        }
