from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.circuit import CircuitDefinition  # noqa: E402
from flybrain.genn_brain import PersistentGeNNBrain  # noqa: E402


def main() -> int:
    circuit = CircuitDefinition(
        version="genn-smoke-v783",
        snapshot="783",
        neuron_ids=(101, 102),
        pre_indices=(0,),
        post_indices=(1,),
        synapse_counts=(10,),
        signs=(1,),
        nt_types=("ACH",),
        region_weights={101: {"LO_L": 1.0}, 102: {"GNG": 1.0}},
        metadata={"seed_ids": [101, 102]},
    )
    brain = PersistentGeNNBrain(
        circuit,
        seed=783,
        backend="single_threaded_cpu",
        background_rate_hz=0.0,
        selected_rate_ids=(101, 102),
    )
    try:
        result = brain.step(0.0, {}, window_s=0.05)
        if result.simulated_window_s != 0.05 or result.neuron_ids != (101, 102):
            raise RuntimeError("minimal GeNN run returned an invalid scientific contract")
    finally:
        brain.close()
    print("PASS: PyGeNN 5.4 compiled and ran one exact 50 ms control window")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
