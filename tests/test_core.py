from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from flybrain import (
    BrainStep,
    DescendingDecoder,
    EvidenceRegistry,
    MotorCommand,
    SensoryEncoder,
    SensoryFrame,
)
from flybrain.body import KinematicTestBody
from flybrain.circuit import CircuitDefinition
from flybrain.contracts import BodyTelemetry
from flybrain.sensors import CompoundEyeSensor, EnvironmentState
from flybrain.contracts import StimulusSettings


ROOT = Path(__file__).resolve().parents[1]


def test_registry_has_exact_verified_populations_and_sides():
    registry = EvidenceRegistry.load(ROOT / "config" / "populations.json")
    assert len(registry.ids("visual_threat")) == 104
    assert len(registry.ids("attractive_odor")) == 68
    assert len(registry.ids("temperature_warm")) == 7
    assert len(registry.ids("temperature_cool")) == 9
    assert len(registry.ids("descending_forward")) == 2
    assert len(registry.ids("descending_steering")) == 2
    assert "unknown" not in {
        registry.sides[value]
        for key in registry.population_ids
        for value in registry.ids(key)
    }
    assert {registry.sides[value] for value in registry.ids("descending_forward")} == {"left", "right"}
    assert {registry.sides[value] for value in registry.ids("descending_steering")} == {"left", "right"}


def test_candidates_are_nested_and_retain_every_seed():
    registry = EvidenceRegistry.load(ROOT / "config" / "populations.json")
    previous = set()
    for size in (500, 1000, 2000, 5000):
        circuit = CircuitDefinition.load(ROOT / "config" / "circuits" / f"circuit_{size}.json.gz")
        ids = set(circuit.neuron_ids)
        assert len(ids) == size
        assert set(registry.all_ids) <= ids
        assert previous <= ids
        assert all(count >= 5 for count in circuit.synapse_counts)
        previous = ids


def test_camera_blank_control_removes_visual_drive_without_coordinates():
    body = BodyTelemetry(0, 0, 0.8, 0, 0)
    env = EnvironmentState(StimulusSettings(threat_trajectory="approach"))
    eye = CompoundEyeSensor()
    visible = eye.observe(env, body)
    blank = eye.observe(env, body, blank=True)
    encoder = SensoryEncoder({"visual_threat": [101]})
    assert encoder.encode(visible)[101] > 0
    assert encoder.encode(blank)[101] == 0


def test_camera_grid_reduction_matches_full_frame_float_conversion():
    rng = np.random.default_rng(783)
    raw = rng.integers(0, 256, size=(2, 73, 91, 3), dtype=np.uint8)
    rows, columns = 24, 32
    y_index = np.linspace(0, raw.shape[1] - 1, rows).astype(int)
    x_index = np.linspace(0, raw.shape[2] - 1, columns).astype(int)

    old_gray = raw.astype(np.float32).mean(axis=-1) / 255.0
    old_reduced = np.concatenate(
        (
            old_gray[0][np.ix_(y_index, x_index)],
            old_gray[1][np.ix_(y_index, x_index)],
        ),
        axis=1,
    )
    sampled = raw[:, y_index[:, None], x_index[None, :], :]
    new_reduced = np.concatenate(
        (
            sampled.mean(axis=-1, dtype=np.float32)[0] / np.float32(255.0),
            sampled.mean(axis=-1, dtype=np.float32)[1] / np.float32(255.0),
        ),
        axis=1,
    )

    np.testing.assert_array_equal(new_reduced, old_reduced)


def test_encoder_uses_sampled_odor_not_source_coordinates():
    populations = {"attractive_odor": [201, 202]}
    encoder = SensoryEncoder(populations, {201: "left", 202: "right"})
    first = SensoryFrame(time_s=0, odor_concentration=.4, odor_left=.3, odor_right=.5)
    second = SensoryFrame(time_s=1, odor_concentration=.4, odor_left=.3, odor_right=.5)
    assert encoder.encode(first) == encoder.encode(second)


def test_temperature_has_no_effect_without_verified_population():
    encoder = SensoryEncoder({"visual_threat": [101]})
    cold = SensoryFrame(time_s=0, temperature_c=15, temperature_cool_drive=1)
    warm = SensoryFrame(time_s=1, temperature_c=35, temperature_warm_drive=1)
    assert encoder.encode(cold) == encoder.encode(warm) == {101: 0.0}


def test_brain_disconnect_and_descending_silencing_are_neutral():
    populations = {
        "descending_forward": [301, 302],
        "descending_steering": [401, 402],
    }
    sides = {301: "left", 302: "right", 401: "left", 402: "right"}
    decoder = DescendingDecoder(populations, sides)
    step = BrainStep(time_s=.05, rates_hz={301: 40, 302: 40, 401: 5, 402: 25})
    assert decoder.decode(step).gait == "walk"
    assert decoder.decode(step).turn > 0
    disconnected = decoder.decode(step, connected=False)
    assert disconnected == MotorCommand(brain_connected=False)
    assert decoder.decode(step, silenced_ids=[301, 302]).forward == 0
    assert decoder.decode(step, silenced_ids=[401, 402]).turn == 0


def test_neutral_command_stops_active_test_body():
    body = KinematicTestBody()
    assert body.step(MotorCommand(forward=.8, gait="walk"), .05).speed_mm_s > 0
    assert body.step(MotorCommand(), .05).speed_mm_s == 0
