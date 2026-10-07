from __future__ import annotations

from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from .activity import RegionActivityAggregator
from .circuit import CircuitDefinition
from .contracts import BrainStep, SpikeEvent
from .toolchain import configure_brian2_cache, ensure_msvc_environment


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
        background_excluded_ids: Sequence[int] = (),
        strict_lesions: bool = False,
        bounded_monitor: bool = False,
    ) -> None:
        try:
            from brian2 import (
                Hz,
                Network,
                NeuronGroup,
                PoissonGroup,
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
        self.background_excluded_ids = tuple(int(value) for value in background_excluded_ids)
        self.strict_lesions = bool(strict_lesions)
        self.bounded_monitor = bool(bounded_monitor)
        unknown_lesions = self.lesions - set(circuit.neuron_ids)
        if unknown_lesions:
            raise ValueError(f"lesion IDs are outside the circuit: {sorted(unknown_lesions)}")

        configure_brian2_cache(prefs)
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
            enabled : boolean
            """,
            threshold="v > v_th and enabled",
            reset="v = v_rst; g = 0*mV",
            refractory=2.2 * ms,
            method="linear",
            namespace=namespace,
            name="fafb_reduced_neurons",
        )
        neurons.v = namespace["v_0"]
        neurons.g = 0 * mV
        neurons.enabled = True

        synapses = Synapses(
            neurons,
            neurons,
            model="w : volt",
            on_pre="g_post += w * int(not_refractory_post)",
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
            on_pre="v_post += w_ext * int(not_refractory_post)",
            name="sensory_poisson_synapses",
        )
        external_synapses.connect(j="i")
        external_synapses.w_ext = 68.75 * mV
        monitor = SpikeMonitor(neurons, name="reduced_spike_monitor")
        self._network = Network(
            neurons,
            synapses,
            external,
            external_synapses,
            monitor,
        )
        self._neurons = neurons
        self._synapses = synapses
        self._pre = pre
        self._post = post
        self._base_weights = np.asarray(circuit.synapse_counts, dtype=float) * np.asarray(circuit.signs, dtype=float) * 0.275
        self.lesion(self.lesions)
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
            "background_excluded_ids": self.background_excluded_ids,
            "background_semantics": "suprathreshold experimental Poisson events; not physiological endogenous activity",
            "lesion_policy": "silence_and_disconnect" if self.strict_lesions else "legacy_outgoing_and_external",
            "spike_monitor_policy": "one_window" if self.bounded_monitor else "legacy_cumulative",
        }

    def step(
        self,
        time_s: float,
        drives_hz: Mapping[int, float],
        *,
        window_s: float = 0.05,
    ) -> BrainStep:
        from brian2 import Hz, second

        from .backends import stimulation_rates
        if not np.isfinite(window_s) or window_s <= 0:
            raise ValueError("window_s must be positive and finite")
        rates = stimulation_rates(self.circuit.neuron_ids, drives_hz, self.background_rate_hz,
                                  background_excluded_ids=self.background_excluded_ids, lesions=self.lesions)
        index = self.circuit.index_by_id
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
        if self.bounded_monitor:
            # Clear only the recording arrays. Replacing the monitor forces
            # Brian2 to prepare/compile a new code object each control window.
            # Keeping it also leaves recurrent state and delay queues intact.
            self._monitor.resize(0)
            self._monitor.variables["N"].set_value(0)
            self._monitor.variables["count"].get_value()[:] = 0
            self._last_spike_count = 0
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

    def lesion(self, ids: Sequence[int]) -> None:
        from brian2 import mV
        lesions = self.lesions | frozenset(int(value) for value in ids)
        index = self.circuit.index_by_id
        if lesions - set(index):
            raise ValueError("lesion IDs are outside the circuit")
        disabled = np.zeros(len(index), dtype=bool)
        for value in lesions:
            disabled[index[value]] = True
        self._neurons.enabled = ~disabled if self.strict_lesions else True
        if self.strict_lesions:
            self._neurons.v[disabled] = -52 * mV
            self._neurons.g[disabled] = 0 * mV
        weights = self._base_weights.copy()
        mask = disabled[self._pre]
        if self.strict_lesions:
            mask = mask | disabled[self._post]
        weights[mask] = 0
        self._synapses.w = weights * mV
        self.lesions = lesions

    def close(self) -> None:
        # Release the persistent network before another worker/model is loaded.
        self._network = None
        self._monitor = None
        self._neurons = None
        self._external = None
        self._synapses = None
