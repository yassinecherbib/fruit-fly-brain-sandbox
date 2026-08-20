from __future__ import annotations

from typing import Dict, Mapping, Sequence

from .contracts import BrainStep, MotorCommand, SensoryFrame


class SensoryEncoder:
    """Encode measured sensory features into evidence-backed FAFB populations.

    The encoder has no environment-coordinate inputs. Visual drive comes only
    from pixels reduced to looming/motion/luminance features; odor drive comes
    only from concentration sampled at the two antennae.
    """

    def __init__(
        self,
        populations: Mapping[str, Sequence[int]],
        sides: Mapping[int, str] | None = None,
        max_rate_hz: float = 150.0,
    ) -> None:
        self.populations = {
            key: tuple(int(value) for value in ids)
            for key, ids in populations.items()
        }
        self.sides = {int(key): str(value) for key, value in (sides or {}).items()}
        self.max_rate_hz = float(max_rate_hz)

    def encode(self, frame: SensoryFrame) -> Dict[int, float]:
        drives: Dict[int, float] = {}
        looming = max(frame.looming_expansion, frame.threat_luminance)
        visual = min(1.0, 0.75 * looming + 0.20 * frame.visual_motion + 0.05 * frame.visual_luminance)
        for neuron_id in self.populations.get("visual_threat", self.populations.get("visual_input", ())):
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
