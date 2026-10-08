from __future__ import annotations

from typing import Dict, Mapping, Sequence
from math import exp, isfinite
from dataclasses import replace

from .contracts import BrainStep, MotorCommand, SensoryFrame, NeuralOutput


class SensoryEncoder:
    """Encode measured sensory features into evidence-backed FAFB populations.

    The encoder has no environment-coordinate inputs. Visual drive comes only
    from pixels reduced to looming/motion/luminance features; odor drive comes
    only from concentration sampled at the two antennae.
    """

    version = "spatial-bilateral-lc9-v3"

    def __init__(
        self,
        populations: Mapping[str, Sequence[int]],
        sides: Mapping[int, str] | None = None,
        max_rate_hz: float = 150.0,
        retinotopy: Mapping[int, tuple[str, int, int]] | None = None,
    ) -> None:
        self.populations = {
            key: tuple(int(value) for value in ids)
            for key, ids in populations.items()
        }
        self.sides = {int(key): str(value) for key, value in (sides or {}).items()}
        self.max_rate_hz = float(max_rate_hz)
        if not isfinite(self.max_rate_hz) or self.max_rate_hz < 0:
            raise ValueError("max_rate_hz must be finite and non-negative")
        self.retinotopy = dict(retinotopy or {})

    def encode(self, frame: SensoryFrame) -> Dict[int, float]:
        drives: Dict[int, float] = {}
        # LC9 -> DNp09 is an anatomically supported walking pathway. The
        # transfer below is explicitly a pooled pixel-contrast proxy, not a
        # fitted LC9 receptive field or an anatomical retinotopy assignment.
        for neuron_id in self.populations.get("visual_walking", ()):
            side = self.sides.get(neuron_id)
            fields = tuple(field for field in frame.visual_fields
                           if side not in {"left", "right"} or field.side == side)
            contrast = max((field.object_contrast for field in fields), default=0.0)
            drives[neuron_id] = 0.0 if frame.visual_blank else contrast * self.max_rate_hz
        looming = max(frame.looming_expansion, frame.threat_luminance)
        visual = min(1.0, 0.75 * looming + 0.20 * frame.visual_motion + 0.05 * frame.visual_luminance)
        for neuron_id in self.populations.get("visual_threat", self.populations.get("visual_input", ())):
            fields = frame.visual_fields
            if fields:
                assignment = self.retinotopy.get(neuron_id)
                if assignment is not None:
                    fields = tuple(field for field in fields if (field.side, field.row, field.column) == assignment)
                    if not fields:
                        raise ValueError(f"retinotopic assignment has no measured field for neuron {neuron_id}")
                else:
                    side = self.sides.get(neuron_id)
                    fields = tuple(field for field in fields if side not in {"left", "right"} or field.side == side)
                values = [min(1.0, .75 * max(field.looming, field.change) +
                              .20 * min(1.0, (abs(field.motion_x) + abs(field.motion_y)) * 10) +
                              .05 * (1 - field.luminance)) for field in fields]
                drives[neuron_id] = (sum(values) / len(values) if values else 0) * self.max_rate_hz
                if frame.visual_blank:
                    drives[neuron_id] = 0
            else:
                drives[neuron_id] = visual * self.max_rate_hz

        for neuron_id in self.populations.get("attractive_odor", self.populations.get("olfactory_input", ())):
            side = self.sides.get(neuron_id)
            concentration = (
                frame.odor_left
                if side == "left"
                else frame.odor_right
                if side == "right"
                else frame.odor_concentration
            )
            drives[neuron_id] = concentration * self.max_rate_hz

        for neuron_id in self.populations.get("temperature_warm", ()):
            drives[neuron_id] = frame.temperature_warm_drive * self.max_rate_hz
        for neuron_id in self.populations.get("temperature_cool", ()):
            drives[neuron_id] = frame.temperature_cool_drive * self.max_rate_hz
        return drives


class LegacySensoryEncoder(SensoryEncoder):
    """Historical scalar encoder retained for pre-upgrade qualification runs."""
    version = "scalar-sensory-v1"

    def __init__(self, populations, *args, **kwargs):
        # Historical qualification must retain the historical sensory inputs.
        super().__init__({key: ids for key, ids in populations.items() if key != "visual_walking"}, *args, **kwargs)

    def encode(self, frame: SensoryFrame) -> Dict[int, float]:
        return super().encode(replace(frame, visual_fields=()))


class DescendingDecoder:
    """Decode DNp09 initiation and DNa02 bilateral steering activity."""

    version = "dnp09-dna02-v1"

    def __init__(
        self,
        populations: Mapping[str, Sequence[int]],
        sides: Mapping[int, str] | None = None,
        *,
        forward_baseline_hz: float = 2.0,
        turn_baseline_hz: float = 0.0,
        forward_gain: float = 0.035,
        turn_gain: float = 0.025,
        deadband_hz: float = 1.0,
    ) -> None:
        legacy = populations.get("descending_locomotion", ())
        self.forward_ids = tuple(
            int(value) for value in populations.get("descending_forward", legacy)
        )
        self.steering_ids = tuple(
            int(value) for value in populations.get("descending_steering", ())
        )
        self.sides = {int(key): str(value) for key, value in (sides or {}).items()}
        self.forward_baseline_hz = float(forward_baseline_hz)
        self.turn_baseline_hz = float(turn_baseline_hz)
        self.forward_gain = float(forward_gain)
        self.turn_gain = float(turn_gain)
        self.deadband_hz = float(deadband_hz)

    @staticmethod
    def _clip(value: float) -> tuple[float, bool]:
        clipped = max(-1.0, min(1.0, value))
        return clipped, clipped != value

    def decode(
        self,
        step: BrainStep,
        *,
        connected: bool = True,
        silenced_ids: Sequence[int] = (),
    ) -> MotorCommand:
        if not connected:
            return MotorCommand(brain_connected=False)
        silenced = {int(value) for value in silenced_ids}
        forward_rates = [
            float(step.rates_hz.get(neuron_id, 0.0))
            for neuron_id in self.forward_ids
            if neuron_id not in silenced
        ]
        if forward_rates:
            forward_drive = sum(forward_rates) / len(forward_rates) - self.forward_baseline_hz
        else:
            forward_drive = 0.0
        if abs(forward_drive) < self.deadband_hz:
            forward_drive = 0.0
        forward, sat_forward = self._clip(max(0.0, forward_drive * self.forward_gain))

        left_rates = [
            float(step.rates_hz.get(neuron_id, 0.0))
            for neuron_id in self.steering_ids
            if self.sides.get(neuron_id) == "left" and neuron_id not in silenced
        ]
        right_rates = [
            float(step.rates_hz.get(neuron_id, 0.0))
            for neuron_id in self.steering_ids
            if self.sides.get(neuron_id) == "right" and neuron_id not in silenced
        ]
        left = sum(left_rates) / len(left_rates) if left_rates else 0.0
        right = sum(right_rates) / len(right_rates) if right_rates else 0.0
        turn_drive = right - left - self.turn_baseline_hz
        if abs(turn_drive) < self.deadband_hz:
            turn_drive = 0.0
        turn, sat_turn = self._clip(turn_drive * self.turn_gain)
        contributors = tuple(
            neuron_id
            for neuron_id in (*self.forward_ids, *self.steering_ids)
            if neuron_id not in silenced
        )
        return MotorCommand(
            forward=forward,
            turn=turn,
            gait="walk" if forward > 0.05 else "stand",
            contributing_neuron_ids=contributors,
            decoder_version=self.version,
            saturated_forward=sat_forward,
            saturated_turn=sat_turn,
            brain_connected=True,
        )


class PopulationDecoder(DescendingDecoder):
    """Simulation-time rate estimate with fixed, declared population membership."""

    version = "population-ema-v2"

    def __init__(self, populations, sides=None, *, timescale_s: float = .15, **kwargs):
        super().__init__(populations, sides, **kwargs)
        if not isfinite(timescale_s) or timescale_s <= 0:
            raise ValueError("timescale_s must be positive and finite")
        self.timescale_s = float(timescale_s)
        self.reset()

    def reset(self) -> None:
        self._filtered = {}
        self._last_step = None

    def decode(self, output: NeuralOutput | BrainStep, *, connected: bool = True, silenced_ids: Sequence[int] = ()) -> MotorCommand:
        step = output.brain_step if isinstance(output, NeuralOutput) else output
        if self._last_step is not None and step.time_s < self._last_step.time_s:
            raise ValueError("decoder time moved backwards; reset between episodes")
        if self._last_step is None or step.time_s != self._last_step.time_s:
            dt = step.simulated_window_s
            if dt <= 0:
                raise ValueError("filtered decoding requires a positive simulated window")
            elapsed = dt if self._last_step is None else step.time_s - self._last_step.time_s
            decay = exp(-max(dt, elapsed) / self.timescale_s)
            current_gain = 1 - exp(-dt / self.timescale_s)
            ids = set(self._filtered) | set(step.rates_hz) | set(self.forward_ids) | set(self.steering_ids)
            self._filtered = {value: decay * self._filtered.get(value, 0) + current_gain * step.rates_hz.get(value, 0) if connected else 0 for value in ids}
            self._last_step = step
        elif step.rates_hz != self._last_step.rates_hz or step.simulated_window_s != self._last_step.simulated_window_s:
            raise ValueError("conflicting neural output at the same simulation time")
        if not connected:
            return MotorCommand(brain_connected=False)
        rates = dict(self._filtered)
        for value in silenced_ids:
            rates[int(value)] = 0
        command = super().decode(replace(step, rates_hz=rates))
        silenced = set(map(int, silenced_ids))
        return replace(command, contributing_neuron_ids=tuple(value for value in command.contributing_neuron_ids if value not in silenced))
