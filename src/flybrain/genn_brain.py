from __future__ import annotations

"""The CPU GeNN implementation of the reduced fly-brain recurrence.

The state variables in this module are expressed in mV (rather than Brian2's
unit objects).  This is intentional: it makes the generated GeNN code and the
reference Brian2 equations numerically identical.
"""

from pathlib import Path
from time import perf_counter
from typing import Callable, Mapping, Sequence
import itertools
import os
import shutil
import tempfile

import numpy as np

from .activity import RegionActivityAggregator
from .circuit import CircuitDefinition
from .contracts import BrainStep, SpikeEvent
from .exact_recurrence import (
    BACKGROUND_RATE_HZ,
    CONTROL_WINDOW_MS,
    DT_MS,
    EXTERNAL_EVENT_MV,
    RECURRENT_DELAY_STEPS,
    REFRACTORY_STEPS,
    REST_MV,
    SYNAPSE_WEIGHT_MV,
    TAU_M_MS,
    TAU_S_MS,
    THRESHOLD_MV,
    coefficients,
)


_MODEL_IDS = itertools.count()
class PersistentGeNNBrain:
    """Persistent single-threaded-CPU GeNN equivalent of PersistentBrian2Brain."""

    def __init__(
        self,
        circuit: CircuitDefinition,
        *,
        seed: int,
        backend: str = "single_threaded_cpu",
        background_rate_hz: float = BACKGROUND_RATE_HZ,
        selected_rate_ids: Sequence[int] = (),
        lesions: Sequence[int] = (),
        timestep_ms: float = DT_MS,
        synaptic_delay_ms: float = RECURRENT_DELAY_STEPS * DT_MS,
    ) -> None:
        if backend != "single_threaded_cpu":
            raise ValueError("PersistentGeNNBrain currently supports single_threaded_cpu only")
        if timestep_ms <= 0:
            raise ValueError("timestep_ms must be positive")
        try:
            from pygenn.genn_model import (
                GeNNModel,
                SynapseMatrixType,
                create_neuron_model,
                init_postsynaptic,
                init_weight_update,
            )
            from pygenn import VarAccess
        except ImportError as exc:  # lazy import: normal Brian2 paths remain usable
            raise RuntimeError("PyGeNN is required for the GeNN backend") from exc

        self.circuit = circuit
        self.backend = backend
        self.seed = int(seed)
        self.background_rate_hz = float(background_rate_hz)
        self.selected_rate_ids = tuple(int(value) for value in selected_rate_ids)
        self.lesions = frozenset(int(value) for value in lesions)
        unknown = self.lesions - set(circuit.neuron_ids)
        if unknown:
            raise ValueError(f"lesion IDs are outside the circuit: {sorted(unknown)}")
        self._index = circuit.index_by_id
        self._lesion_indices = frozenset(self._index[n] for n in self.lesions)
        self._dt_ms = float(timestep_ms)
        self._dt_s = self._dt_ms / 1000.0
        self._exp_m, self._exp_s, self._g_to_v = coefficients(self._dt_ms)
        self._refractory_steps = int(round(REFRACTORY_STEPS * DT_MS / self._dt_ms))
        # Convention shift (verified empirically against Brian2 2.10): Brian2
        # logs a spike at the END of the crossing timestep and applies the
        # synaptic delay to that stamp, so a presynaptic spike detected in
        # step k influences postsynaptic integration from step k+1+delay_steps
        # onward.  GeNN buffers a spike detected in step k for delivery before
        # step k+delay, so the equivalent GeNN delay is the Brian2 step count
        # plus one.
        self._delay_steps = int(round(float(synaptic_delay_ms) / self._dt_ms)) + 0
        self._control_window_steps = int(round(CONTROL_WINDOW_MS / self._dt_ms))
        self._control_window_s = CONTROL_WINDOW_MS / 1000.0
        self._rng = np.random.default_rng(self.seed)
        # Test hook: when set, a callable (step_index, rates) -> per-neuron
        # impulse counts replaces the seeded Poisson source so identical
        # predetermined trains can be fed to two backends for equivalence.
        self.impulse_schedule: Callable[[int, np.ndarray], np.ndarray] | None = None
        self._step_index = 0
        self._time_s = 0.0
        self._last_spike_count = 0
        self._model_dir = Path(tempfile.mkdtemp(prefix="flybrain_genn_"))

        # GeNN derived parameters are used for the exponentials.  Thus the
        # generated code contains the exact closed-form update, not Euler.
        def derived(parameters: Mapping[str, float], dt: float) -> tuple[float, float, float]:
            return coefficients(dt)

        def d_m(parameters: Mapping[str, float], dt: float) -> float:
            return derived(parameters, dt)[0]

        def d_s(parameters: Mapping[str, float], dt: float) -> float:
            return derived(parameters, dt)[1]

        def d_c(parameters: Mapping[str, float], dt: float) -> float:
            return derived(parameters, dt)[2]

        neuron_model = create_neuron_model(
            "FlyBrainExactLinearRefractory",
            params=["v0", "v_th", "tau_m", "tau_s"],
            vars=[
                ("V", "scalar", VarAccess.READ_WRITE),
                ("g", "scalar", VarAccess.READ_WRITE),
                ("refrac", "scalar", VarAccess.READ_WRITE),
                ("spike_count", "uint32_t", VarAccess.READ_WRITE),
            ],
            derived_params=[
                ("exp_m", d_m, "scalar"),
                ("exp_s", d_s, "scalar"),
                ("g_to_v", d_c, "scalar"),
            ],
            additional_input_vars=[("g_input", "scalar", 0.0)],
            # DeltaCurr synapses add to g_input before this code executes.
            # During refractoriness the pulse is dropped without touching the
            # state: this is Brian2's ``(unless refractory)`` discard
            # semantics.  GeNN treats additional input vars as per-step
            # summed inputs and zeroes them automatically after each update,
            # so a delivered pulse is consumed exactly once.
            sim_code="""
                if (refrac > 0.0) {
                    refrac -= 1.0;
                } else {
                    const scalar g_before = g + g_input;
                    V = v0 + exp_m * (V - v0) + g_to_v * g_before;
                    g = exp_s * g_before;
                }
            """,
            threshold_condition_code="(refrac <= 0.0) && (V > v_th)",
            reset_code=(
                f"V = v0; g = 0.0; refrac = {float(self._refractory_steps)}; "
                "spike_count += 1;"
            ),
            auto_refractory_required=False,
        )

        model_name = f"flybrain_exact_{os.getpid()}_{next(_MODEL_IDS)}"
        model = GeNNModel("double", model_name, backend=backend, time_precision="double")
        model.dt = self._dt_ms
        neurons = model.add_neuron_population(
            "neurons",
            len(circuit.neuron_ids),
            neuron_model,
            {"v0": REST_MV, "v_th": THRESHOLD_MV, "tau_m": TAU_M_MS, "tau_s": TAU_S_MS},
            {
                "V": np.full(len(circuit.neuron_ids), REST_MV, dtype=np.float64),
                "g": np.zeros(len(circuit.neuron_ids), dtype=np.float64),
                "refrac": np.zeros(len(circuit.neuron_ids), dtype=np.float64),
                "spike_count": np.zeros(len(circuit.neuron_ids), dtype=np.uint32),
            },
        )
        neurons.spike_recording_enabled = True

        self._synapses = None
        if circuit.pre_indices:
            weights = (
                np.asarray(circuit.synapse_counts, dtype=np.float64)
                * np.asarray(circuit.signs, dtype=np.float64)
                * SYNAPSE_WEIGHT_MV
            )
            # Brian2 disables outgoing synapses from a lesioned presynaptic
            # neuron; it does not silently remove incoming synapses.
            if self._lesion_indices:
                weights = weights.copy()
                weights[
                    np.fromiter(
                        (pre in self._lesion_indices for pre in circuit.pre_indices),
                        dtype=bool,
                        count=len(circuit.pre_indices),
                    )
                ] = 0.0
            synapses = model.add_synapse_population(
                "recurrent",
                SynapseMatrixType.SPARSE,
                neurons,
                neurons,
                init_weight_update("StaticPulse", {}, {"g": weights}),
                init_postsynaptic("DeltaCurr", {}),
            )
            synapses.set_sparse_connections(
                np.asarray(circuit.pre_indices, dtype=np.int32),
                np.asarray(circuit.post_indices, dtype=np.int32),
            )
            synapses.axonal_delay_steps = self._delay_steps
            # ``post_target_var`` names a neuron model input, not a state
            # variable.  The DeltaCurr snippet therefore writes the summed
            # pulse into the additional input which is consumed by sim_code.
            synapses.post_target_var = "g_input"
            self._synapses = synapses

        model.build(path_to_model=str(self._model_dir), always_rebuild=True)
        # GeNN exposes recording data when its allocation is full. It is fixed
        # to exactly one control window; changing windows means a new model.
        model.load(num_recording_timesteps=self._control_window_steps)
        self._model = model
        self._neurons = neurons
        self._regions = RegionActivityAggregator(neuron_region_weights=circuit.region_weights)

    @property
    def initial_state(self) -> Mapping[str, object]:
        return {
            "v_mV": REST_MV,
            "g_mV": 0.0,
            "background_rate_hz": self.background_rate_hz,
            "seed": self.seed,
            "backend": self.backend,
            "lesions": tuple(sorted(self.lesions)),
        }

    def state_snapshot(self) -> Mapping[str, np.ndarray]:
        """Copy exact boundary state for deterministic Brian2 comparisons."""
        result: dict[str, np.ndarray] = {}
        for name, dtype in (("V", np.float64), ("g", np.float64), ("spike_count", np.uint32)):
            variable = self._neurons.vars[name]
            variable.pull_from_device()
            result[name] = np.asarray(variable.values, dtype=dtype).copy()
        return result

    def _push_external_impulses(self, rates: np.ndarray) -> None:
        """Apply one timestep of Poisson impulses before GeNN advances.

        Brian2's PoissonGroup is a per-timestep Poisson count source.  Keeping
        this source in Python also lets the same deterministic event contract
        be used by callers that prepare their own rates.  When
        ``impulse_schedule`` is set, it fully replaces the stochastic source.
        """

        n = len(self.circuit.neuron_ids)
        if self.impulse_schedule is not None:
            counts = np.asarray(
                self.impulse_schedule(self._step_index, rates), dtype=np.float64
            )
            if counts.shape != (n,):
                raise ValueError("impulse schedule must return one count per neuron")
        else:
            counts = self._rng.poisson(np.maximum(rates, 0.0) * self._dt_s)
            if self.background_rate_hz > 0.0:
                counts += self._rng.poisson(self.background_rate_hz * self._dt_s, size=n)
        self._step_index += 1
        if self._lesion_indices:
            counts = counts.copy()
            counts[list(self._lesion_indices)] = 0
        if np.any(counts):
            # ``vars[...].values`` returns a copy in PyGeNN 5.4, so mutate a
            # local array and write it back through the setter before pushing.
            values = np.asarray(self._neurons.vars["V"].values, dtype=np.float64).copy()
            refractory = np.asarray(self._neurons.vars["refrac"].values, dtype=np.float64)
            ready = refractory <= 0.0
            values[ready] += counts[ready] * EXTERNAL_EVENT_MV
            self._neurons.vars["V"].values = values
            self._neurons.vars["V"].push_to_device()

    def step(
        self,
        time_s: float,
        drives_hz: Mapping[int, float],
        *,
        window_s: float = 0.05,
    ) -> BrainStep:
        rates = np.zeros(len(self.circuit.neuron_ids), dtype=np.float64)
        for neuron_id, rate in drives_hz.items():
            neuron_id = int(neuron_id)
            if neuron_id not in self._index:
                raise ValueError(f"sensory drive targets unknown circuit ID {neuron_id}")
            rates[self._index[neuron_id]] = max(0.0, float(rate))
        for index in self._lesion_indices:
            rates[index] = 0.0

        if not np.isclose(float(window_s), self._control_window_s, atol=1e-12):
            raise ValueError(
                "this loaded GeNN model records exactly one 50 ms control window; "
                "create a new model for a different window"
            )
        started = perf_counter()
        self._neurons.vars["spike_count"].pull_from_device()
        counter_before = np.asarray(
            self._neurons.vars["spike_count"].values, dtype=np.uint32
        ).copy()
        for _ in range(self._control_window_steps):
            # Drive parity (verified empirically against Brian2 2.10): an
            # external event scheduled at t = k*dt enters the state AFTER
            # step k's integration and therefore first influences the
            # interval [k+1, k+2).  Pushing after step_time() reproduces
            # exactly that.
            self._model.step_time()
            self._push_external_impulses(rates)
        # Pull exactly once, and copy batch zero immediately: GeNN reuses the
        # allocation on the next drain.  Integer timesteps are the comparison
        # contract.
        self._model.pull_recording_buffers_from_device()
        batch_times, batch_ids = self._neurons.spike_recording_data[0]
        recorded_times = np.asarray(batch_times, dtype=np.float64).copy()
        indices = np.asarray(batch_ids, dtype=np.int64).copy()
        self._neurons.vars["spike_count"].pull_from_device()
        counter_after = np.asarray(
            self._neurons.vars["spike_count"].values, dtype=np.uint32
        ).copy()
        counted_spikes = int(
            np.sum((counter_after - counter_before).astype(np.uint32), dtype=np.uint64)
        )
        if len(indices) != counted_spikes:
            raise RuntimeError(
                "GeNN recording integrity failure: recorded rows "
                f"({len(indices)}) do not equal cumulative neuron counter ({counted_spikes})"
            )
        # Both systems stamp a spike with the START of the threshold-crossing
        # timestep (verified empirically: Brian2's SpikeMonitor logs t=k*dt
        # when the crossing happened during [k*dt,(k+1)*dt), and GeNN records
        # the same boundary), so recorded times map 1:1 onto timesteps.
        timesteps = np.rint(recorded_times / self._dt_ms).astype(np.int64)
        times = timesteps.astype(np.float64) * self._dt_s
        wall = perf_counter() - started

        counts = np.bincount(indices, minlength=len(self.circuit.neuron_ids))
        active = set(np.flatnonzero(counts))
        active.update(self._index[n] for n in self.selected_rate_ids if n in self._index)
        window_rates = {
            self.circuit.neuron_ids[idx]: float(counts[idx] / window_s)
            for idx in sorted(active)
        }
        self._time_s += float(window_s)
        provisional = BrainStep(
            time_s=self._time_s,
            backend="GeNN single_threaded_cpu",
            neuron_ids=self.circuit.neuron_ids,
            spikes=tuple(
                SpikeEvent(self.circuit.neuron_ids[idx], float(spike_time))
                for idx, spike_time in zip(indices, times)
            ),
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

    def close(self) -> None:
        if getattr(self, "_model", None) is not None:
            self._model.unload()
            self._model = None
        if getattr(self, "_model_dir", None) is not None:
            shutil.rmtree(self._model_dir, ignore_errors=True)
            self._model_dir = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
