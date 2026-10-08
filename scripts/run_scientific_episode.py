"""Recorded, simulation-time FAFB or MaleCNS closed-loop experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.backends import ReducedFAFBBrain, FullFAFBBrain, fafb_source_hashes, verify_complete_artifact
from flybrain.adapters import SensoryEncoder
from flybrain.body import FlyGymVNCProxy
from flybrain.circuit import CircuitDefinition
from flybrain.contracts import StimulusSettings
from flybrain.evidence import EvidenceRegistry
from flybrain.experiments import run_control_episode
from flybrain.malecns import MaleCNSBrain
from flybrain.recording import RunRecorder, file_sha256
from flybrain.runtime import _source_commits
from flybrain.worker_lease import exclusive_brain_worker


@exclusive_brain_worker(root=ROOT)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("reduced-fafb", "full-fafb", "malecns"), default="reduced-fafb")
    parser.add_argument("--circuit", type=Path, default=ROOT / "config/circuits/circuit_500.json.gz")
    parser.add_argument("--malecns-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=1)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--backend", choices=("numpy", "cython"), default="cython")
    args = parser.parse_args()
    if args.duration <= 0 or abs(args.duration / .05 - round(args.duration / .05)) > 1e-9:
        parser.error("duration must be a positive multiple of 50 ms")
    dataset = json.loads((ROOT / "config/dataset_manifest.json").read_text())
    if args.model == "malecns":
        if args.malecns_data is None:
            parser.error("MaleCNS requires --malecns-data with verified local artifacts")
        brain = MaleCNSBrain(args.malecns_data, seed=args.seed)
        registry = SimpleNamespace(population_ids=brain.populations, sides=brain.sides,
            version="malecns-v1.0-types-v1", citations=("https://male-cns.janelia.org/",))
        hashes = brain.provenance["sha256"]
        source_commits = {"model": brain.model}
    else:
        registry = EvidenceRegistry.load(ROOT / "config/populations.json")
        full_options = {}
        if args.model == "full-fafb":
            full_options["expected_source_hashes"] = fafb_source_hashes(dataset)
            verify_complete_artifact(args.circuit, expected_source_hashes=full_options["expected_source_hashes"])
        circuit = CircuitDefinition.load(args.circuit)
        outputs = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
        brain = (FullFAFBBrain if args.model == "full-fafb" else ReducedFAFBBrain)(circuit,
            seed=args.seed, backend=args.backend, selected_rate_ids=outputs, background_excluded_ids=outputs, **full_options)
        hashes = {item["id"]: str(item["sha256"]) for item in dataset["artifacts"]}
        hashes.update(circuit=file_sha256(args.circuit), populations=file_sha256(ROOT / "config/populations.json"))
        source_commits = _source_commits(dataset)
    body = recorder = None
    try:
        body = FlyGymVNCProxy(seed=args.seed)
        recorder = RunRecorder(args.output, run_id=f"{args.model}-{args.seed}",
            snapshot="MaleCNS-v1.0" if args.model == "malecns" else "783",
            neuron_id_column="body_id" if args.model == "malecns" else "flywire_id",
            config={"model": args.model, "duration_s": args.duration, "runtime_policy": "scientific_unbounded"},
            hashes=hashes, source_commits=source_commits, registry_version=registry.version, citations=registry.citations,
            calibration={"brain_initial_state": brain.initial_state, "encoder_version": SensoryEncoder.version, "decoder_version": "population-ema-v2",
                "motor_timescale_s": .15, "sensory_mapping": ("LC9 pixel-contrast and LC4 looming proxies pooled by official side; uncalibrated rates"
                    if "visual_walking" in registry.population_ids else "bilateral LC4/LPLC2 pooling proxy; no anatomical retinotopy")}, seed=args.seed)
        metrics, _ = run_control_episode(brain=brain, body=body, registry=registry, recorder=recorder,
            condition="intact", duration_s=args.duration, stimulus=StimulusSettings())
        print(json.dumps(metrics, indent=2))
    finally:
        if recorder is None:
            brain.close()
            if body is not None:
                body.close()


if __name__ == "__main__":
    main()
