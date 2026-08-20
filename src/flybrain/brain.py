from __future__ import annotations

from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from .activity import RegionActivityAggregator
from .circuit import CircuitDefinition
from .contracts import BrainStep, SpikeEvent
from .toolchain import ensure_msvc_environment


class PersistentBrian2Brain:
    """A persistent Shiu-style LIF network advanced in control windows."""

    def __init__(
        self,
        circuit: CircuitDefinition,
        *,
        seed: int,
        backend: str = "cython",
        background_rate_hz: float = 2.0,
        selected_rate_ids: Sequence[int] = (),
        lesions: Sequence[int] = (),
        timestep_ms: float = 0.1,
    ) -> None:
        try:
            from brian2 import (
                Hz,
                Network,
                NeuronGroup,
                PoissonGroup,
                PoissonInput,
                SpikeMonitor,
                Synapses,
                defaultclock,
                mV,
                ms,
                prefs,
                seed as brian_seed,
            )
        except ImportError as exc:
            raise RuntimeError("Brian2 is required for live scientific mode") from exc

        if backend not in {"numpy", "cython"}:
            raise ValueError("backend must be numpy or cython")
        if backend == "cython":
            compiler = ensure_msvc_environment()
            if not compiler["cython_compile_verified"]:
                raise RuntimeError(
                    "Brian2 Cython requires the MSVC compiler and Windows SDK; "
                    "select the NumPy fallback or install the native build tools"
                )
        self.circuit = circuit
        self.backend = backend
        self.seed = int(seed)
        self.background_rate_hz = float(background_rate_hz)
        self.selected_rate_ids = tuple(int(value) for value in selected_rate_ids)
        self.lesions = frozenset(int(value) for value in lesions)
        unknown_lesions = self.lesions - set(circuit.neuron_ids)
        if unknown_lesions:
            raise ValueError(f"lesion IDs are outside the circuit: {sorted(unknown_lesions)}")

        prefs.codegen.target = backend
        defaultclock.dt = float(timestep_ms) * ms
        brian_seed(self.seed)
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
            name="fafb_reduced_neurons",
        )
        neurons.v = namespace["v_0"]
        neurons.g = 0 * mV

        synapses = Synapses(
            neurons,
            neurons,
            model="w : volt",
            on_pre="g_post += w",
            delay=1.8 * ms,
            name="fafb_reduced_synapses",
        )
        pre = np.asarray(circuit.pre_indices, dtype=np.int32)
        post = np.asarray(circuit.post_indices, dtype=np.int32)
        synapses.connect(i=pre, j=post)
        weights = (
            np.asarray(circuit.synapse_counts, dtype=float)
            * np.asarray(circuit.signs, dtype=float)
            * 0.275
        )
        if self.lesions:
            lesioned_indices = {
                circuit.index_by_id[neuron_id] for neuron_id in self.lesions
            }
            weights[
                np.fromiter(
                    (value in lesioned_indices for value in pre),
                    dtype=bool,
                    count=len(pre),
                )
            ] = 0.0
        synapses.w = weights * mV

        external = PoissonGroup(
            n, rates=np.zeros(n) * Hz, name="sensory_poisson_sources"
        )
        external_synapses = Synapses(
            external,
            neurons,
            model="w_ext : volt",
            on_pre="v_post += w_ext",
            name="sensory_poisson_synapses",
        )
        external_synapses.connect(j="i")
        external_synapses.w_ext = 68.75 * mV
        background = PoissonInput(
            neurons,
            "v",
            N=1,
            rate=self.background_rate_hz * Hz,
            # Same suprathreshold impulse scale as the Shiu stimulation input,
            # but at the separately recorded low background rate.
            weight=68.75 * mV,
        )
        monitor = SpikeMonitor(neurons, name="reduced_spike_monitor")
        self._network = Network(
            neurons,
            synapses,
            external,
            external_synapses,
            background,
            monitor,
        )
        self._neurons = neurons
        self._external = external
        self._monitor = monitor
        self._last_spike_count = 0
        self._time_s = 0.0
        self._regions = RegionActivityAggregator(
            neuron_region_weights=circuit.region_weights
        )

    @property
    def initial_state(self) -> Mapping[str, object]:
        return {
            "v_mV": -52.0,
            "g_mV": 0.0,
            "background_rate_hz": self.background_rate_hz,
            "seed": self.seed,
            "backend": self.backend,
            "lesions": tuple(sorted(self.lesions)),
        }

    def step(
        self,
        time_s: float,
        drives_hz: Mapping[int, float],
        *,
        window_s: float = 0.05,
    ) -> BrainStep:
        from brian2 import Hz, second

        rates = np.zeros(len(self.circuit.neuron_ids), dtype=float)
        index = self.circuit.index_by_id
        for neuron_id, rate in drives_hz.items():
            if int(neuron_id) not in index:
                raise ValueError(f"sensory drive targets unknown circuit ID {neuron_id}")
            rates[index[int(neuron_id)]] = max(0.0, float(rate))
        for neuron_id in self.lesions:
            rates[index[neuron_id]] = 0.0
        self._external.rates = rates * Hz

        started = perf_counter()
        self._network.run(float(window_s) * second, report=None, namespace={})
        wall = perf_counter() - started
        end = int(self._monitor.num_spikes)
        indices = np.asarray(self._monitor.i[self._last_spike_count : end], dtype=int)
        times = np.asarray(
            self._monitor.t[self._last_spike_count : end] / second, dtype=float
        )
        self._last_spike_count = end
        counts = np.bincount(indices, minlength=len(self.circuit.neuron_ids))
        active = set(np.flatnonzero(counts))
        active.update(
            index[neuron_id]
            for neuron_id in self.selected_rate_ids
            if neuron_id in index
        )
        window_rates = {
            self.circuit.neuron_ids[idx]: float(counts[idx] / window_s)
            for idx in sorted(active)
        }
        spikes = tuple(
            SpikeEvent(self.circuit.neuron_ids[idx], float(spike_time))
            for idx, spike_time in zip(indices, times)
        )
        self._time_s += float(window_s)
        provisional = BrainStep(
            time_s=self._time_s,
            backend=f"Brian2 {self.backend}",
            neuron_ids=self.circuit.neuron_ids,
            spikes=spikes,
            rates_hz=window_rates,
            simulated_window_s=float(window_s),
            wall_time_s=wall,
        )
        return BrainStep(
            time_s=provisional.time_s,
            backend=provisional.backend,
            neuron_ids=provisional.neuron_ids,
            spikes=provisional.spikes,
            rates_hz=provisional.rates_hz,
            region_proxy_activity=self._regions.rates_by_region(provisional),
            simulated_window_s=provisional.simulated_window_s,
            wall_time_s=provisional.wall_time_s,
        )
