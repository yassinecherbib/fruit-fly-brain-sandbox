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
    NeuralOutput,
    VisualField,
)
from .adapters import DescendingDecoder, SensoryEncoder, PopulationDecoder
from .backends import NeuralEncoder, MotorBackend, SensorFrontend, ReducedFAFBBrain, FullFAFBBrain, GaitProxyMotorBackend, VNCMotorBackend
from .malecns import MaleCNSBrain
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
    "NeuralOutput", "VisualField", "PopulationDecoder", "NeuralEncoder", "MotorBackend", "SensorFrontend",
    "ReducedFAFBBrain", "FullFAFBBrain", "GaitProxyMotorBackend",
    "MaleCNSBrain",
    "VNCMotorBackend",
]
