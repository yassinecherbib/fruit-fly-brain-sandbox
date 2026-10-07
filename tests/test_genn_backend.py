from __future__ import annotations

"""Equivalence gates for the PyGeNN backend.

The scientific claim under test: ``PersistentGeNNBrain`` reproduces the
application's exact Brian2 recurrence (Brian2 ``method="linear"`` closed-form
update, timed refractory discarding incoming increments, delayed signed
synapses).  Both backends receive IDENTICAL predetermined impulse trains and
their spike rasters must agree to within 1e-6 s.
"""

import gc
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygenn")
brian2 = pytest.importorskip("brian2")

from flybrain.circuit import CircuitDefinition  # noqa: E402
from flybrain.genn_brain import PersistentGeNNBrain  # noqa: E402
from flybrain.toolchain import configure_brian2_cache, ensure_msvc_environment  # noqa: E402

DT_MS = 0.1
WINDOW_S = 0.05
ROOT = Path(__file__).resolve().parents[1]


def tiny_circuit() -> CircuitDefinition:
    return CircuitDefinition(
        version="test-v783",
        snapshot="783",
        neuron_ids=(101, 102, 103),
        pre_indices=(0, 1),
        post_indices=(1, 2),
        synapse_counts=(200, 200),
        signs=(1, -1),
        nt_types=("ACH", "GABA"),
        region_weights={101: {"LO_L": 1}, 102: {"SMP_L": 1}, 103: {"GNG": 1}},
        metadata={"seed_ids": [101, 103]},
    )


def make_schedule(
    n: int, events: list[tuple[int, int]]
) -> tuple[list[tuple[int, int]], object]:
    """Build a predetermined single-impulse schedule (step_index, neuron_index)."""

    per_step: dict[int, list[int]] = {}
    for step, index in sorted(events):
        per_step.setdefault(step, []).append(index)

    def schedule(step_index: int, rates: np.ndarray) -> np.ndarray:
        counts = np.zeros(n, dtype=np.float64)
        for index in per_step.get(step_index, ()):
            counts[index] = 1.0
        return counts

    return sorted(events), schedule


def reference_brian2_raster(
    circuit: CircuitDefinition, events: list[tuple[int, int]], total_steps: int
) -> dict[int, list[float]]:
    """Run the exact Brian2 recurrence fed the same predetermined train."""

    from brian2 import (
        Network,
        NeuronGroup,
        SpikeGeneratorGroup,
        SpikeMonitor,
        Synapses,
        defaultclock,
        mV,
        ms,
        start_scope,
        prefs,
    )

    ensure_msvc_environment()
    configure_brian2_cache(prefs)
    start_scope()
    defaultclock.dt = DT_MS * ms
    n = len(circuit.neuron_ids)
    namespace = {
        "v_0": -52 * mV,
        "v_rst": -52 * mV,
        "v_th": -45 * mV,
        "t_mbr": 20 * ms,
        "tau": 5 * ms,
    }
    neurons = NeuronGroup(
        n,
        """
        dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
        dg/dt = -g / tau : volt (unless refractory)
        """,
        threshold="v > v_th",
        reset="v = v_rst; g = 0*mV",
        refractory=2.2 * ms,
        method="linear",
        namespace=namespace,
    )
    neurons.v = -52 * mV
    neurons.g = 0 * mV

    # Drive parity: one 68.75 mV impulse applied at the START of timestep k in
    # the GeNN backend equals a source spike scheduled at exactly t = k*dt.
    order = np.argsort([step for step, _ in events], kind="stable")
    sorted_events = [events[i] for i in order]
    drive = SpikeGeneratorGroup(
        n,
        np.asarray([index for _, index in sorted_events], dtype=int),
        np.asarray([step * DT_MS for step, _ in sorted_events]) * ms,
    )
    drive_syn = Synapses(
        drive, neurons, on_pre="v_post += 68.75*mV * int(not_refractory_post)"
    )
    drive_syn.connect(j="i")

    recurrent = None
    if circuit.pre_indices:
        weights = (
            np.asarray(circuit.synapse_counts, dtype=np.float64)
            * np.asarray(circuit.signs, dtype=np.float64)
            * 0.275
        )
        recurrent = Synapses(
            neurons,
            neurons,
            model="w : volt",
            on_pre="g_post += w * int(not_refractory_post)",
            delay=1.8 * ms,
        )
        recurrent.connect(i=circuit.pre_indices, j=circuit.post_indices)
        recurrent.w = weights * mV

    monitor = SpikeMonitor(neurons)
    parts = [neurons, drive, drive_syn, monitor]
    if recurrent is not None:
        parts.insert(2, recurrent)
    network = Network(*parts)
    network.run(total_steps * DT_MS * ms)

    raster: dict[int, list[float]] = {index: [] for index in range(n)}
    times = np.asarray(monitor.t / ms, dtype=np.float64) / 1000.0
    ids = np.asarray(monitor.i, dtype=np.int64)
    for neuron_index, spike_time in zip(ids, times):
        raster[int(neuron_index)].append(float(spike_time))
    return {k: v for k, v in raster.items() if v}


def genn_raster(
    circuit: CircuitDefinition,
    schedule: object,
    total_steps: int,
    *,
    seed: int = 23,
    lesions: tuple[int, ...] = (),
) -> dict[int, list[float]]:
    """Run PersistentGeNNBrain over ``total_steps`` with the given schedule."""

    brain = PersistentGeNNBrain(
        circuit,
        seed=seed,
        backend="single_threaded_cpu",
        background_rate_hz=0.0,
        selected_rate_ids=(),
        lesions=lesions,
    )
    brain.impulse_schedule = schedule
    window_steps = int(round(WINDOW_S / (DT_MS / 1000.0)))
    spikes: dict[int, list[float]] = {}
    try:
        done = 0
        while done < total_steps:
            step = brain.step(done * DT_MS / 1000.0, {}, window_s=WINDOW_S)
            for event in step.spikes:
                index = circuit.index_by_id[event.neuron_id]
                spikes.setdefault(index, []).append(float(event.time_s))
            done += window_steps
    finally:
        del brain
        gc.collect()
    return spikes


def assert_rasters_match(got: dict[int, list[float]], expected: dict[int, list[float]]) -> None:
    for index in sorted(set(got) | set(expected)):
        g = got.get(index, [])
        e = expected.get(index, [])
        assert len(g) == len(e), (
            f"neuron index {index}: spike count {len(g)} != reference {len(e)}"
        )
        for a, b in zip(g, e):
            assert abs(a - b) < 1e-6, f"neuron index {index}: spike time {a} != reference {b}"


def test_genn_matches_brian2_reference_on_tiny_circuit():
    circuit = tiny_circuit()
    # Drive neuron 0 every 25 steps (~4 Hz burst pattern) across two windows;
    # signed synapses propagate into neurons 1 and 2 (excitatory, inhibitory).
    events = [(step, 0) for step in range(3, 1000, 25)]
    events.append((120, 1))  # direct impulse on the postsynaptic side too
    total_steps = 1000
    sorted_events, schedule = make_schedule(len(circuit.neuron_ids), events)
    expected = reference_brian2_raster(circuit, sorted_events, total_steps)
    got = genn_raster(circuit, schedule, total_steps)
    assert expected, "reference run produced no spikes; test harness is broken"
    assert_rasters_match(got, expected)


def test_genn_matches_brian2_reference_on_circuit_500():
    circuit = CircuitDefinition.load(ROOT / "config" / "circuits" / "circuit_500.json.gz")
    rng = np.random.default_rng(7)
    n = len(circuit.neuron_ids)
    total_steps = 1000
    # ~150 Hz-cap sparse predetermined trains across many neurons.
    events = [
        (int(step), int(index))
        for step, index in zip(
            *np.nonzero(rng.random((total_steps, n)) < 150 * (DT_MS / 1000.0))
        )
    ]
    sorted_events, schedule = make_schedule(n, events)
    expected = reference_brian2_raster(circuit, sorted_events, total_steps)
    got = genn_raster(circuit, schedule, total_steps)
    assert sum(len(v) for v in expected.values()) > 50, "reference produced too few spikes"
    assert_rasters_match(got, expected)


def test_genn_rejects_a_window_that_does_not_match_its_recording_allocation():
    brain = PersistentGeNNBrain(
        tiny_circuit(), seed=1, backend="single_threaded_cpu", background_rate_hz=0.0
    )
    try:
        with pytest.raises(ValueError, match="exactly one 50 ms control window"):
            brain.step(0.0, {}, window_s=0.025)
    finally:
        brain.close()


def test_genn_is_deterministic_across_instances():
    circuit = tiny_circuit()
    events = [(step, 0) for step in range(0, 400, 20)]
    _, schedule = make_schedule(len(circuit.neuron_ids), events)
    first = genn_raster(circuit, schedule, 400, seed=5)
    second = genn_raster(circuit, schedule, 400, seed=5)
    assert first == second


def test_initial_state_contract():
    brain = PersistentGeNNBrain(
        tiny_circuit(), seed=1, backend="single_threaded_cpu", background_rate_hz=0.0
    )
    state = brain.initial_state
    assert set(state) == {
        "v_mV",
        "g_mV",
        "background_rate_hz",
        "seed",
        "backend",
        "lesions",
    }
    assert state["v_mV"] == -52.0 and state["g_mV"] == 0.0
    brain.close()


def test_lesioned_neurons_stay_silent():
    circuit = tiny_circuit()
    events = [(step, 0) for step in range(0, 500, 10)]
    _, schedule = make_schedule(len(circuit.neuron_ids), events)
    raster = genn_raster(circuit, schedule, 500, lesions=(101,))
    # Neuron 101 (index 0) is lesioned: no drive reaches it and its outgoing
    # synapses are zeroed, so it must never appear in the raster.
    flat = [circuit.neuron_ids[i] for i, times in raster.items() for _ in times]
    assert 101 not in flat
