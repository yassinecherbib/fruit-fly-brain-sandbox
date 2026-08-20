from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain import (  # noqa: E402
    BrainStep,
    DescendingDecoder,
    RegionActivityAggregator,
    SensoryEncoder,
    SensoryFrame,
    SpikeEvent,
    ClosedLoopController,
)


def main() -> None:
    populations = {
        "visual_threat": [101, 102],
        "attractive_odor": [201],
        "descending_forward": [301, 302],
        "descending_steering": [401, 402],
    }
    sides = {201: "left", 301: "left", 302: "right", 401: "left", 402: "right"}
    frame = SensoryFrame(
        time_s=0.01,
        looming_expansion=0.8,
        odor_concentration=0.6,
        odor_left=0.6,
        odor_right=0.4,
    )
    encoder = SensoryEncoder(populations, sides)
    drives = encoder.encode(frame)
    assert abs(drives[101] - 90.0) < 1e-9 and abs(drives[201] - 90.0) < 1e-9

    step = BrainStep(
        time_s=0.01,
        spikes=(SpikeEvent(301, 0.01),),
        rates_hz={301: 20.0, 302: 10.0, 999: 5.0},
    )
    decoder = DescendingDecoder(populations, sides)
    command = decoder.decode(step)
    assert command.gait == "walk" and 0.0 < command.forward < 1.0

    regions = RegionActivityAggregator({301: "descending", 302: "descending", 999: "optic_lobe"})
    assert regions.rates_by_region(step)["descending"] == 15.0

    class OneStepBrain:
        def step(self, time_s, drives_hz):
            return step

    _, loop_command, loop_regions = ClosedLoopController(
        OneStepBrain(), encoder, decoder, regions
    ).step(frame)
    assert loop_command == command and loop_regions["descending"] == 15.0
    print("PASS: sensory -> brain-step -> motor-command -> region activity")


if __name__ == "__main__":
    main()
