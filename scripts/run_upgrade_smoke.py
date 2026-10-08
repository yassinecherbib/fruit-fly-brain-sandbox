"""Short real-camera, reduced-brain, FlyGym-body and recording integration check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.backends import ReducedFAFBBrain
from flybrain.adapters import SensoryEncoder
from flybrain.body import FlyGymVNCProxy
from flybrain.circuit import CircuitDefinition
from flybrain.contracts import StimulusSettings
from flybrain.evidence import EvidenceRegistry
from flybrain.experiments import run_control_episode
from flybrain.recording import RunRecorder, file_sha256
from flybrain.runtime import _source_commits
from flybrain.worker_lease import exclusive_brain_worker


@exclusive_brain_worker(root=ROOT)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=.15)
    args = parser.parse_args()
    registry = EvidenceRegistry.load(ROOT / "config/populations.json")
    dataset = json.loads((ROOT / "config/dataset_manifest.json").read_text())
    circuit_path = ROOT / "config/circuits/circuit_500.json.gz"
    circuit = CircuitDefinition.load(circuit_path)
    outputs = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
    brain = ReducedFAFBBrain(circuit, seed=23, backend="numpy", selected_rate_ids=outputs, background_excluded_ids=outputs)
    body = recorder = None
    try:
        body = FlyGymVNCProxy(seed=23)
        recorder = RunRecorder(args.output, run_id="upgrade-smoke", config={"runtime_policy": "scientific_unbounded", "duration_s": args.duration},
            hashes={"circuit": file_sha256(circuit_path), "populations": file_sha256(ROOT / "config/populations.json")},
            source_commits=_source_commits(dataset), registry_version=registry.version, citations=registry.citations,
            calibration={"brain_initial_state": brain.initial_state, "encoder_version": SensoryEncoder.version, "decoder_version": "population-ema-v2", "motor_timescale_s": .15}, seed=23)
        report, _ = run_control_episode(brain=brain, body=body, registry=registry, recorder=recorder,
            condition="intact", duration_s=args.duration, stimulus=StimulusSettings())
        report.update(frames_written=recorder.frames_written, spikes_written=recorder.spikes_written,
            scope="short reduced native integration check; not gait, behavioral or real-time qualification")
        (args.output / "upgrade-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        if recorder is None:
            brain.close()
            if body is not None:
                body.close()


if __name__ == "__main__":
    main()
