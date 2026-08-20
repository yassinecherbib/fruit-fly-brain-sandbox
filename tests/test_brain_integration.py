from __future__ import annotations

import gc

from flybrain.brain import PersistentBrian2Brain
from flybrain.circuit import CircuitDefinition


def tiny_circuit() -> CircuitDefinition:
    return CircuitDefinition(
        version="test-v783",
        snapshot="783",
        neuron_ids=(101, 102, 103),
        pre_indices=(0, 1),
        post_indices=(1, 2),
        synapse_counts=(200, 200),
        signs=(1, 1),
        nt_types=("ACH", "ACH"),
        region_weights={101: {"LO_L": 1}, 102: {"SMP_L": 1}, 103: {"GNG": 1}},
        metadata={"seed_ids": [101, 103]},
    )


def run_pair():
    brain = PersistentBrian2Brain(
        tiny_circuit(), seed=23, background_rate_hz=0, selected_rate_ids=(103,)
    )
    first = brain.step(0, {101: 150}, window_s=.05)
    second = brain.step(.05, {101: 150}, window_s=.05)
    result = (
        tuple((spike.neuron_id, round(spike.time_s, 7)) for spike in first.spikes),
        tuple((spike.neuron_id, round(spike.time_s, 7)) for spike in second.spikes),
    )
    del brain
    gc.collect()
    return result


def test_persistent_brian2_network_is_deterministic_and_propagates():
    first = run_pair()
    second = run_pair()
    assert first == second
    assert any(neuron_id == 103 for window in first for neuron_id, _ in window)
    assert all(neuron_id in {101, 102, 103} for window in first for neuron_id, _ in window)
