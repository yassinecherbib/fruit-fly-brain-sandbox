"""Optional local MaleCNS normalized LIF model, distinct from Shiu dynamics.

Consumes verified fly.ai-format brain.npz/weights.npz artifacts without
installing another distribution into this project's ``flybrain`` namespace.
This implementation uses SciPy and explicit Poisson feature stimulation;
it is not claimed equivalent to either Shiu or the fly.ai simulator.
"""
from __future__ import annotations

import json
from math import exp, isfinite
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from .contracts import BrainStep, SpikeEvent
from .recording import file_sha256


class MaleCNSBrain:
    model = "MaleCNS-normalized-LIF-Poisson-v1"

    def __init__(self, data: str | Path, *, seed: int, expected_neurons: int = 166700,
                 expected_edges: int = 25582938, timestep_s: float = .002,
                 tau_s: float = .1, gain: float = 3, tonic: float = .14,
                 noise_hz: float = 1.2, noise_amplitude: float = .22,
                 stimulation_amplitude: float = 1):
        from scipy import sparse
        data = Path(data)
        provenance_path = data / "provenance.json"
        if not provenance_path.is_file():
            raise ValueError("MaleCNS requires provenance.json and verified local artifacts")
        self.provenance = json.loads(provenance_path.read_text())
        if self.provenance.get("dataset") != "MaleCNS" or self.provenance.get("version") != "1.0":
            raise ValueError("MaleCNS v1.0 provenance is required")
        if not self.provenance.get("source") or not self.provenance.get("license"):
            raise ValueError("MaleCNS provenance requires source and license")
        for name in ("brain.npz", "weights.npz"):
            if file_sha256(data / name) != self.provenance.get("sha256", {}).get(name):
                raise ValueError(f"MaleCNS artifact hash mismatch: {name}")
        with np.load(data / "brain.npz", allow_pickle=False) as metadata:
            self.neuron_ids = tuple(map(int, metadata["ids"]))
            self.cell_types = metadata["cell_type"].astype(str)
            self.sides = {value: {"L": "left", "R": "right"}.get(str(side), "unknown") for value, side in zip(self.neuron_ids, metadata["side"])}
            self.superclasses = metadata["superclass"].astype(str)
        self.weights = sparse.load_npz(data / "weights.npz").tocsr().astype(np.float32)
        n = len(self.neuron_ids)
        if n != expected_neurons or self.weights.nnz != expected_edges or self.weights.shape != (n, n):
            raise ValueError("MaleCNS neuron/connection counts do not match the requested dataset")
        if len(set(self.neuron_ids)) != n or any(value <= 0 for value in self.neuron_ids):
            raise ValueError("MaleCNS body IDs must be unique and positive")
        if len(self.cell_types) != n or len(self.superclasses) != n or len(self.sides) != n:
            raise ValueError("MaleCNS annotation dimensions differ from neuron IDs")
        if not np.isfinite(self.weights.data).all() or np.max(np.asarray(abs(self.weights).sum(axis=1))) > 1.001:
            raise ValueError("MaleCNS weights must be finite and normalized by absolute incoming strength")
        for name, value in {"timestep_s": timestep_s, "tau_s": tau_s, "gain": gain, "tonic": tonic,
                            "noise_hz": noise_hz, "noise_amplitude": noise_amplitude,
                            "stimulation_amplitude": stimulation_amplitude}.items():
            if not isfinite(value) or value < 0 or (name in {"timestep_s", "tau_s"} and value == 0):
                raise ValueError(f"invalid {name}")
        self.timestep_s, self.tau_s, self.gain = timestep_s, tau_s, gain
        self.decay = exp(-timestep_s / tau_s)
        self.tonic = tonic * (1-self.decay) / (1-exp(-.02/tau_s))
        self.noise_hz, self.noise_amplitude = noise_hz, noise_amplitude
        self.stimulation_amplitude = stimulation_amplitude
        self.index = {value: i for i, value in enumerate(self.neuron_ids)}
        self.test_only = expected_neurons != 166700 or expected_edges != 25582938
        self.reset(seed)

    @property
    def initial_state(self):
        return {"model": self.model, "seed": self.seed, "dataset": "MaleCNS-v1.0", "provenance": self.provenance,
            "dt_s": self.timestep_s, "tau_s": self.tau_s, "gain": self.gain, "tonic_per_step": self.tonic,
            "noise_hz": self.noise_hz, "noise_amplitude": self.noise_amplitude,
            "stimulation_amplitude": self.stimulation_amplitude, "test_only": self.test_only,
            "equivalent_to_shiu": False, "equivalent_to_flyai": False}

    def cells(self, types: Sequence[str], side: str | None = None) -> tuple[int, ...]:
        mask = np.isin(self.cell_types, types) | np.isin(self.superclasses, types)
        return tuple(value for i, value in enumerate(self.neuron_ids) if mask[i] and (side is None or self.sides[value] == side))

    @property
    def populations(self):
        return {"visual_threat": self.cells(["LC4", "LPLC2"]),
            "descending_forward": self.cells(["DNg100"]), "descending_steering": self.cells(["DNa02"]),
            "descending_reverse": self.cells(["MDN"]), "descending_escape": self.cells(["DNp01"]),
            "descending_all": self.cells(["descending_neuron"]), "motor_all": self.cells(["motor_neuron"])}

    def reset(self, seed: int) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.voltage = np.zeros(len(self.neuron_ids), dtype=np.float32)
        self.fired = np.zeros(len(self.neuron_ids), dtype=np.float32)
        self.disabled = np.zeros(len(self.neuron_ids), dtype=bool)
        self.time_s = 0.0
        self._latest = BrainStep(0)
        self.closed = False

    def lesion(self, ids: Sequence[int]) -> None:
        if set(ids) - set(self.index):
            raise ValueError("MaleCNS lesion includes unknown body IDs")
        for value in ids:
            self.disabled[self.index[value]] = True
        self.voltage[self.disabled] = self.fired[self.disabled] = 0

    def step(self, time_s: float, drives_hz: Mapping[int, float], *, window_s: float = .05) -> BrainStep:
        if self.closed:
            raise RuntimeError("brain is closed")
        steps = round(window_s / self.timestep_s)
        if not isfinite(window_s) or steps <= 0 or abs(steps*self.timestep_s-window_s) > 1e-9:
            raise ValueError("window must be a positive integer number of MaleCNS timesteps")
        if abs(time_s-self.time_s) > 1e-9:
            raise ValueError("MaleCNS step must follow simulation time")
        rates = np.zeros(len(self.neuron_ids))
        for value, rate in drives_hz.items():
            if value not in self.index or not isfinite(rate) or rate < 0:
                raise ValueError("MaleCNS stimulation requires known IDs and non-negative finite rates")
            rates[self.index[value]] = rate
        counts = np.zeros(len(self.neuron_ids), dtype=np.int64)
        spikes = []
        started = perf_counter()
        for _ in range(steps):
            self.voltage *= self.decay
            self.voltage += self.gain * (self.weights @ self.fired) + self.tonic
            self.voltage += (self.rng.random(len(rates)) < self.noise_hz*self.timestep_s) * self.noise_amplitude
            self.voltage += self.rng.poisson(rates*self.timestep_s) * self.stimulation_amplitude
            self.voltage[self.disabled] = 0
            fired = np.flatnonzero(self.voltage >= 1)
            self.fired.fill(0)
            self.fired[fired] = 1
            self.voltage[fired] = 0
            counts[fired] += 1
            self.time_s += self.timestep_s
            spikes.extend(SpikeEvent(self.neuron_ids[i], self.time_s) for i in fired)
        self._latest = BrainStep(self.time_s, backend=self.model, neuron_ids=self.neuron_ids, spikes=tuple(spikes),
            rates_hz={self.neuron_ids[i]: float(counts[i]/window_s) for i in np.flatnonzero(counts)},
            simulated_window_s=window_s, wall_time_s=perf_counter()-started)
        return self._latest

    def population_activity(self, population: Sequence[int]) -> float:
        if set(population) - set(self.index):
            raise ValueError("MaleCNS population contains unknown body IDs")
        return sum(self._latest.rates_hz.get(value, 0) for value in population) / len(population) if population else 0

    def close(self) -> None:
        self.closed = True
