"""Shared interfaces and adapters; no environment state crosses the motor boundary."""
from __future__ import annotations

from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import json
from pathlib import Path

from .contracts import BrainStep, NeuralOutput, SensoryFrame


@runtime_checkable
class BrainBackend(Protocol):
    initial_state: Mapping[str, object]

    def reset(self, seed: int) -> None: ...
    def step(self, time_s: float, drives_hz: Mapping[int, float], *, window_s: float = .05) -> BrainStep: ...
    def lesion(self, ids: Sequence[int]) -> None: ...
    def population_activity(self, population: Sequence[int]) -> float: ...
    def close(self) -> None: ...


class NeuralEncoder(Protocol):
    def encode(self, frame: SensoryFrame) -> Mapping[int, float]: ...


class SensorFrontend(Protocol):
    def observe_camera(self, environment, body, camera_rgb, *, blank: bool = False) -> SensoryFrame: ...


class MotorBackend(Protocol):
    def step(self, neural_output: NeuralOutput, dt: float): ...


def population_output(step: BrainStep, populations: Mapping[str, Sequence[int]]) -> NeuralOutput:
    ids = {name: tuple(int(value) for value in values) for name, values in populations.items()}
    rates = {name: sum(step.rates_hz.get(value, 0.0) for value in values) / len(values) if values else 0.0 for name, values in ids.items()}
    return NeuralOutput(
        brain_step=step, named_populations=rates, population_ids=ids,
        descending_activity={name: value for name, value in rates.items() if name.startswith("descending")},
        motor_activity={name: value for name, value in rates.items() if name.startswith("motor")},
    )


def stimulation_rates(neuron_ids: Sequence[int], drives: Mapping[int, float], background_rate_hz: float,
                      *, background_excluded_ids: Sequence[int] = (), lesions: Sequence[int] = ()) -> np.ndarray:
    index = {int(value): i for i, value in enumerate(neuron_ids)}
    if not np.isfinite(background_rate_hz) or background_rate_hz < 0:
        raise ValueError("background rate must be finite and non-negative")
    rates = np.full(len(neuron_ids), background_rate_hz, dtype=float)
    for value in background_excluded_ids:
        if int(value) not in index:
            raise ValueError("background exclusion targets unknown circuit ID")
        rates[index[int(value)]] = 0
    for value, rate in drives.items():
        if int(value) not in index or not np.isfinite(rate) or rate < 0:
            raise ValueError("stimulation requires known IDs and finite non-negative rates")
        rates[index[int(value)]] += float(rate)
    for value in lesions:
        if int(value) not in index:
            raise ValueError("lesion targets unknown circuit ID")
        rates[index[int(value)]] = 0
    return rates


class FAFBBrain:
    """Lifecycle adapter for the existing persistent Shiu/Brian2 model."""

    model = "ShiuFAFB-Brian2-linear"

    def __init__(self, circuit, *, seed: int, **kwargs):
        self.circuit, self.seed, self.options = circuit, int(seed), dict(kwargs)
        self.options.setdefault("strict_lesions", True)
        self.options.setdefault("bounded_monitor", True)
        self._brain = None
        self._latest = BrainStep(0)
        self.reset(seed)

    @property
    def initial_state(self):
        return {**self._brain.initial_state, "model": self.model, "circuit_version": self.circuit.version}

    def reset(self, seed: int) -> None:
        from .brain import PersistentBrian2Brain
        self.close()
        self.seed = int(seed)
        self._latest = BrainStep(0)
        self._brain = PersistentBrian2Brain(self.circuit, seed=self.seed, **self.options)

    def step(self, time_s: float, drives_hz: Mapping[int, float], *, window_s: float = .05) -> BrainStep:
        if self._brain is None:
            raise RuntimeError("brain is closed")
        self._latest = self._brain.step(time_s, drives_hz, window_s=window_s)
        return self._latest

    def lesion(self, ids: Sequence[int]) -> None:
        if self._brain is None:
            raise RuntimeError("brain is closed")
        self._brain.lesion(ids)
        self.options["lesions"] = tuple(self._brain.lesions)

    def population_activity(self, population: Sequence[int]) -> float:
        values = tuple(population)
        if set(values) - set(self.circuit.neuron_ids):
            raise ValueError("population contains unknown circuit IDs")
        return sum(self._latest.rates_hz.get(value, 0.0) for value in values) / len(values) if values else 0.0

    def close(self) -> None:
        if self._brain is not None:
            self._brain.close()
        self._brain = None


class ReducedFAFBBrain(FAFBBrain):
    def __init__(self, circuit, *, seed: int, **kwargs):
        if len(circuit.neuron_ids) not in {500, 1000, 2000, 5000}:
            raise ValueError("reduced backend requires a retained reduced circuit")
        super().__init__(circuit, seed=seed, **kwargs)


class FullFAFBBrain(FAFBBrain):
    def __init__(self, circuit, *, seed: int, expected_source_hashes: Mapping[str, str], **kwargs):
        if str(circuit.snapshot) != "783" or len(circuit.neuron_ids) != 138639 or len(circuit.pre_indices) != 15091983:
            raise ValueError("full FAFB backend requires the complete v783 graph")
        if any(circuit.metadata.get("source_hashes", {}).get(name) != value for name, value in expected_source_hashes.items()):
            raise ValueError("complete FAFB graph source hashes differ from pinned dataset")
        super().__init__(circuit, seed=seed, **kwargs)


def fafb_source_hashes(dataset: Mapping) -> dict[str, str]:
    artifacts = {item["id"]: str(item["sha256"]) for item in dataset["artifacts"]}
    return {"completeness": artifacts["completeness_783"], "connectivity": artifacts["connectivity_783"]}


def verify_complete_artifact(path: str | Path, *, expected_source_hashes: Mapping[str, str]) -> None:
    from .recording import file_sha256
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".manifest.json")
    if not sidecar.is_file():
        raise ValueError("complete FAFB requires its artifact manifest")
    manifest = json.loads(sidecar.read_text())
    if file_sha256(path) != manifest.get("sha256"):
        raise ValueError("complete FAFB artifact hash mismatch")
    if any(manifest.get("source_hashes", {}).get(name) != value for name, value in expected_source_hashes.items()):
        raise ValueError("complete FAFB artifact source hashes differ from pinned dataset")


class GaitProxyMotorBackend:
    label = "FlyGym gait proxy; leg trajectories supplied by HybridTurningController"

    def __init__(self, body, decoder, *, connected: bool = True, silenced_ids: Sequence[int] = ()):
        self.body, self.decoder = body, decoder
        self.connected, self.silenced_ids = bool(connected), tuple(silenced_ids)
        self.last_command = None

    def step(self, neural_output: NeuralOutput, dt: float):
        self.last_command = self.decoder.decode(neural_output, connected=self.connected, silenced_ids=self.silenced_ids)
        return self.body.step(self.last_command, dt)


class VNCMotorBackend:
    """Experimental adapter requiring a real motor-rate-to-muscle body mapping.

    This does not supply such a mapping and cannot be used with the gait proxy.
    """
    label = "experimental VNC motor readout; body mapping supplied by caller"

    def __init__(self, body, *, motor_ids: Sequence[int]):
        if not callable(getattr(body, "apply_motor_activity", None)):
            raise ValueError("VNC motor backend requires an explicit muscle/body mapping")
        self.body = body
        self.motor_ids = tuple(map(int, motor_ids))
        if not self.motor_ids:
            raise ValueError("VNC motor backend requires identified motor neurons")

    def step(self, neural_output: NeuralOutput, dt: float):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("motor dt must be positive and finite")
        registered = {value for name, ids in neural_output.population_ids.items() if name.startswith("motor") for value in ids}
        if set(self.motor_ids) - registered:
            raise ValueError("VNC mapping must reference registered motor neurons")
        return self.body.apply_motor_activity({value: neural_output.brain_step.rates_hz.get(value, 0) for value in self.motor_ids}, dt)
