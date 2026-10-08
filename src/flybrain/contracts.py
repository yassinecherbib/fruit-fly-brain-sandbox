from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Mapping, Tuple
import numpy as np


FAFB_SNAPSHOT = "783"


def _finite(value: float, name: str) -> float:
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return value


def _bounded(value: float, name: str, lower: float, upper: float) -> float:
    value = _finite(value, name)
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}]")
    return value


def jsonable(value: Any) -> Any:
    """Convert contracts to values accepted by JSON encoders."""

    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if isinstance(value, int) and abs(value) > 9_007_199_254_740_991:
        return str(value)
    return value


@dataclass(frozen=True)
class StimulusSettings:
    odor_type: str = "vinegar"
    odor_x_mm: float = 18.0
    odor_y_mm: float = 0.0
    odor_radius_mm: float = 12.0
    odor_intensity: float = 0.7
    odor_diffusion: float = 0.8
    odor_decay: float = 0.01
    threat_size_deg: float = 12.0
    threat_speed_mm_s: float = 6.0
    threat_trajectory: str = "crossing"
    temperature_c: float = 25.0

    def __post_init__(self) -> None:
        _bounded(self.odor_intensity, "odor_intensity", 0.0, 1.0)
        _bounded(self.odor_diffusion, "odor_diffusion", 0.01, 10.0)
        _bounded(self.odor_decay, "odor_decay", 0.0, 1.0)
        _bounded(self.odor_radius_mm, "odor_radius_mm", 0.1, 1_000.0)
        _bounded(self.threat_size_deg, "threat_size_deg", 0.1, 170.0)
        _bounded(self.threat_speed_mm_s, "threat_speed_mm_s", 0.0, 1_000.0)
        _bounded(self.temperature_c, "temperature_c", 5.0, 45.0)
        if self.threat_trajectory not in {"crossing", "approach", "orbit", "pursuit"}:
            raise ValueError("unsupported threat_trajectory")


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "live-reduced"
    duration_s: float = 60.0
    seed: int = 0
    circuit_version: str = "fafb-v783-500"
    backend: str = "cython"
    control_window_ms: float = 50.0
    display_fps: float = 10.0
    recording_policy: str = "required"
    stimulus: StimulusSettings = field(default_factory=StimulusSettings)
    background_rate_hz: float = 2.0
    lesions: Tuple[int, ...] = field(default_factory=tuple)
    brain_output_connected: bool = True
    runtime_policy: str = "interactive_realtime"
    motor_timescale_s: float = 0.15
    background_policy: str = "exclude_outputs"
    locomotion: str = "walk"

    def __post_init__(self) -> None:
        if self.locomotion not in {"walk", "flight"}:
            raise ValueError("locomotion must be walk or flight")
        flight_circuit = self.circuit_version in {"fafb-v783-flight-500", "fafb-v783-complete"}
        if self.locomotion == "flight" and (not flight_circuit or self.runtime_policy != "scientific_unbounded"):
            raise ValueError("flight requires scientific_unbounded and a flight or complete circuit")
        if self.locomotion == "walk" and "flight" in self.circuit_version:
            raise ValueError("flight circuit requires flight locomotion")
        if self.mode != "live-reduced":
            raise ValueError("ExperimentConfig.mode must be 'live-reduced'")
        _bounded(self.duration_s, "duration_s", 0.05, 86_400.0)
        _bounded(self.control_window_ms, "control_window_ms", 1.0, 1_000.0)
        _bounded(self.display_fps, "display_fps", 1.0, 20.0)
        _bounded(self.background_rate_hz, "background_rate_hz", 0.0, 1_000.0)
        # GeNN remains an offline Kaggle batch backend until the complete
        # embodied qualification passes; live mode intentionally stays Brian2.
        if self.backend not in {"numpy", "cython"}:
            raise ValueError("backend must be numpy or cython")
        if self.recording_policy not in {"required", "summary", "off"}:
            raise ValueError("unsupported recording_policy")
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative")
        if self.runtime_policy not in {"interactive_realtime", "scientific_unbounded"}:
            raise ValueError("unsupported runtime_policy")
        if self.runtime_policy == "scientific_unbounded" and self.recording_policy != "required":
            raise ValueError("scientific_unbounded requires lossless recording")
        if self.runtime_policy == "scientific_unbounded":
            windows = self.duration_s * 1000.0 / self.control_window_ms
            if abs(windows - round(windows)) > 1e-9:
                raise ValueError("scientific_unbounded duration must contain whole control windows")
        _bounded(self.motor_timescale_s, "motor_timescale_s", 0.001, 10.0)
        if self.background_policy not in {"exclude_outputs", "legacy_uniform"}:
            raise ValueError("unsupported background_policy")


@dataclass(frozen=True)
class CapabilityReport:
    snapshot: str
    neural_backends: Mapping[str, Mapping[str, Any]]
    compiler: Mapping[str, Any]
    mujoco: Mapping[str, Any]
    memory: Mapping[str, Any]
    storage: Mapping[str, Any]
    modalities: Mapping[str, Mapping[str, Any]]
    selected_circuit: str | None
    benchmark_status: str
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    runtime_policies: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class VisualField:
    """Pixel-grid features; coordinates are normalized, not calibrated eye angles."""

    side: str
    row: int
    column: int
    azimuth: float
    elevation: float
    luminance: float = 0.0
    change: float = 0.0
    motion_x: float = 0.0
    motion_y: float = 0.0
    looming: float = 0.0
    object_contrast: float = 0.0

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"} or self.row < 0 or self.column < 0:
            raise ValueError("visual field requires side and non-negative grid indices")
        for name in ("azimuth", "elevation", "motion_x", "motion_y"):
            _bounded(getattr(self, name), name, -1, 1)
        for name in ("luminance", "change", "looming", "object_contrast"):
            _bounded(getattr(self, name), name, 0, 1)


@dataclass(frozen=True)
class SensoryFrame:
    """Only normalized observations may cross the world-to-brain boundary."""

    time_s: float
    visual_luminance: float = 0.0
    threat_luminance: float = 0.0
    visual_motion: float = 0.0
    looming_expansion: float = 0.0
    odor_concentration: float = 0.0
    odor_left: float = 0.0
    odor_right: float = 0.0
    temperature_c: float = 25.0
    temperature_warm_drive: float = 0.0
    temperature_cool_drive: float = 0.0
    touch: Tuple[float, ...] = field(default_factory=tuple)
    visual_fields: Tuple[VisualField, ...] = field(default_factory=tuple)
    visual_blank: bool = False

    def __post_init__(self) -> None:
        if _finite(self.time_s, "time_s") < 0:
            raise ValueError("time_s must be non-negative")
        for name in (
            "visual_luminance",
            "threat_luminance",
            "visual_motion",
            "looming_expansion",
            "odor_concentration",
            "odor_left",
            "odor_right",
            "temperature_warm_drive",
            "temperature_cool_drive",
        ):
            _bounded(getattr(self, name), name, 0.0, 1.0)
        _bounded(self.temperature_c, "temperature_c", 5.0, 45.0)
        for value in self.touch:
            _finite(value, "touch")


@dataclass(frozen=True)
class SpikeEvent:
    neuron_id: int
    time_s: float

    def __post_init__(self) -> None:
        if int(self.neuron_id) <= 0:
            raise ValueError("neuron_id must be positive")
        if _finite(self.time_s, "time_s") < 0:
            raise ValueError("spike time must be non-negative")


@dataclass(frozen=True)
class BrainStep:
    time_s: float
    backend: str = "unknown"
    neuron_ids: Tuple[int, ...] = field(default_factory=tuple)
    spikes: Tuple[SpikeEvent, ...] = field(default_factory=tuple)
    rates_hz: Mapping[int, float] = field(default_factory=dict)
    region_proxy_activity: Mapping[str, float] = field(default_factory=dict)
    simulated_window_s: float = 0.0
    wall_time_s: float = 0.0

    def __post_init__(self) -> None:
        if _finite(self.time_s, "time_s") < 0:
            raise ValueError("time_s must be non-negative")
        for neuron_id in self.neuron_ids:
            if int(neuron_id) <= 0:
                raise ValueError("neuron_ids must be positive")
        for neuron_id, rate in self.rates_hz.items():
            if int(neuron_id) <= 0 or _finite(rate, "rate") < 0:
                raise ValueError("rates must be non-negative and keyed by positive IDs")
        for value in self.region_proxy_activity.values():
            if _finite(value, "region activity") < 0:
                raise ValueError("region activity must be non-negative")
        if _finite(self.simulated_window_s, "simulated_window_s") < 0:
            raise ValueError("simulated_window_s must be non-negative")
        if _finite(self.wall_time_s, "wall_time_s") < 0:
            raise ValueError("wall_time_s must be non-negative")


@dataclass(frozen=True)
class NeuralOutput:
    """Arbitrary biological populations, retaining the original spike evidence."""

    brain_step: BrainStep
    named_populations: Mapping[str, float] = field(default_factory=dict)
    descending_activity: Mapping[str, float] = field(default_factory=dict)
    motor_activity: Mapping[str, float] = field(default_factory=dict)
    population_ids: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for values in (self.named_populations, self.descending_activity, self.motor_activity):
            for value in values.values():
                if _finite(value, "population activity") < 0:
                    raise ValueError("population activity must be non-negative")


@dataclass(frozen=True)
class MotorCommand:
    """High-level command consumed only by the VNC/leg-pattern proxy."""

    forward: float = 0.0
    turn: float = 0.0
    gait: str = "stand"
    contributing_neuron_ids: Tuple[int, ...] = field(default_factory=tuple)
    decoder_version: str = "dnp09-dna02-v1"
    saturated_forward: bool = False
    saturated_turn: bool = False
    brain_connected: bool = True
    flight_power: float = 0.0
    flight_asymmetry: float = 0.0

    def __post_init__(self) -> None:
        _bounded(self.forward, "forward", -1.0, 1.0)
        _bounded(self.turn, "turn", -1.0, 1.0)
        _bounded(self.flight_power, "flight_power", 0, 1)
        _bounded(self.flight_asymmetry, "flight_asymmetry", -1, 1)
        if self.gait not in {"stand", "walk", "fly"}:
            raise ValueError("gait must be stand, walk or fly")
        if self.gait != "fly" and (self.flight_power or self.flight_asymmetry):
            raise ValueError("flight commands require fly gait")
        if not self.brain_connected and (self.forward != 0 or self.turn != 0 or self.gait != "stand" or self.flight_power or self.flight_asymmetry):
            raise ValueError("disconnected brain output must be neutral")


@dataclass(frozen=True)
class BodyTelemetry:
    x_mm: float
    y_mm: float
    z_mm: float
    heading_rad: float
    speed_mm_s: float
    controller: str = "FlyGym hybrid VNC/leg-pattern proxy"
    # MuJoCo geometry transforms, ordered as the pinned browser view model.
    geometry_poses: Tuple[Tuple[float, ...], ...] = field(default_factory=tuple)
    geometry_model: str = "flygym-2.1-mujoco-geometry-v1"


@dataclass(frozen=True)
class TelemetryFrame:
    run_id: str
    state: str
    time_s: float
    sensory: SensoryFrame
    brain: BrainStep
    motor: MotorCommand
    body: BodyTelemetry
    environment: Mapping[str, Any]
    simulation_speed: float
    render_fps: float
    memory_mb: float
    writer_backlog: int
    events: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    snapshot: str
    status: str
    created_utc: str
    config: Mapping[str, Any]
    hashes: Mapping[str, str]
    source_commits: Mapping[str, str]
    neuron_registry_version: str
    evidence_citations: Tuple[str, ...]
    calibration: Mapping[str, Any]
    seed: int
    performance: Mapping[str, Any]
    warnings: Tuple[str, ...]
    produced_files: Tuple[str, ...]
    capabilities: Mapping[str, Any] = field(default_factory=dict)
