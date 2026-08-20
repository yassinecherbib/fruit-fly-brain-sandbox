from __future__ import annotations

from typing import Mapping, Protocol, Sequence

from .activity import RegionActivityAggregator
from .adapters import DescendingDecoder, SensoryEncoder
from .contracts import BrainStep, MotorCommand, SensoryFrame


class BrainBackend(Protocol):
    def step(
        self, time_s: float, drives_hz: Mapping[int, float], *, window_s: float = 0.05
    ) -> BrainStep:
        """Advance the neural backend and return spikes/rates keyed by FlyWire ID."""


class BodyBackend(Protocol):
    def observe(self) -> SensoryFrame:
        """Read one normalized observation from FlyGym."""

    def apply(self, command: MotorCommand) -> None:
        """Apply a normalized command to the body/controller."""

    def step(self) -> None:
        """Advance one physics timestep."""


class ClosedLoopController:
    """One deterministic orchestration point for the embodied v1 loop."""

    def __init__(
        self,
        brain: BrainBackend,
        encoder: SensoryEncoder,
        decoder: DescendingDecoder,
        regions: RegionActivityAggregator,
    ) -> None:
        self.brain = brain
        self.encoder = encoder
        self.decoder = decoder
        self.regions = regions

    def step(self, frame: SensoryFrame) -> tuple[BrainStep, MotorCommand, Mapping[str, float]]:
        drives = self.encoder.encode(frame)
        brain_step = self.brain.step(frame.time_s, drives)
        command = self.decoder.decode(brain_step)
        region_rates = self.regions.rates_by_region(brain_step)
        return brain_step, command, region_rates
