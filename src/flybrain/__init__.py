"""FAFB v783 reduced-circuit embodied fly integration."""

from .contracts import (
    BodyTelemetry,
    BrainStep,
    CapabilityReport,
    ExperimentConfig,
    MotorCommand,
    RunManifest,
    SensoryFrame,
    SpikeEvent,
    StimulusSettings,
    TelemetryFrame,
)
from .adapters import DescendingDecoder, SensoryEncoder
from .activity import RegionActivityAggregator
from .circuit import CircuitDefinition
from .evidence import EvidenceRegistry
from .pipeline import BrainBackend, BodyBackend, ClosedLoopController

__all__ = [
    "BrainStep",
    "BodyTelemetry",
    "CapabilityReport",
    "ExperimentConfig",
    "MotorCommand",
    "RunManifest",
    "SensoryFrame",
    "SpikeEvent",
    "StimulusSettings",
    "TelemetryFrame",
    "DescendingDecoder",
    "SensoryEncoder",
    "RegionActivityAggregator",
    "CircuitDefinition",
    "EvidenceRegistry",
    "BrainBackend",
    "BodyBackend",
    "ClosedLoopController",
]
