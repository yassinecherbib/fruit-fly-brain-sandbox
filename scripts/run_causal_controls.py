"""Run paired, losslessly recorded FlyGym control episodes (slow science allowed)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.backends import FAFBBrain
from flybrain.adapters import SensoryEncoder
from flybrain.body import FlyGymVNCProxy
from flybrain.circuit import CircuitDefinition
from flybrain.contracts import StimulusSettings
from flybrain.evidence import EvidenceRegistry
from flybrain.experiments import CONDITIONS, ReplayBrain, degree_preserving_shuffle, run_control_episode, summarize_trials, trial_seeds
from flybrain.recording import RunRecorder, file_sha256
from flybrain.runtime import _source_commits
from flybrain.worker_lease import exclusive_brain_worker


@exclusive_brain_worker(root=ROOT)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuit", type=Path, default=ROOT / "config/circuits/circuit_500.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--duration", type=float, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("numpy", "cython"), default="cython")
    parser.add_argument("--pathway-ids", nargs="+", type=int, required=True)
    parser.add_argument("--success-distance-mm", type=float, default=1)
    parser.add_argument("--exploratory", action="store_true", help="Allow fewer than 30 trials; report remains exploratory")
    args = parser.parse_args()
    if args.trials < 30 and not args.exploratory:
        parser.error("fewer than 30 trials requires --exploratory")
    calibration, seeds = trial_seeds(args.trials, seed=args.seed)
    circuit = CircuitDefinition.load(args.circuit)
    if set(args.pathway_ids) - set(circuit.neuron_ids):
        parser.error("pathway IDs must exist in the selected circuit")
    registry = EvidenceRegistry.load(ROOT / "config/populations.json")
    dataset = json.loads((ROOT / "config/dataset_manifest.json").read_text())
    output_ids = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
    hashes = {item["id"]: str(item["sha256"]) for item in dataset["artifacts"]}
    hashes.update(circuit=file_sha256(args.circuit), populations=file_sha256(ROOT / "config/populations.json"))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {condition: [] for condition in CONDITIONS}
    for seed in seeds:
        replay = ()
        for condition in CONDITIONS:
            candidate = degree_preserving_shuffle(circuit, seed=seed) if condition == "shuffled" else circuit
            brain = ReplayBrain(replay) if condition in {"replay", "trivial"} else FAFBBrain(candidate,
                seed=seed, backend=args.backend, selected_rate_ids=output_ids, background_excluded_ids=output_ids)
            run_id = f"{condition}-{seed}"
            body = recorder = None
            try:
                body = FlyGymVNCProxy(seed=seed)
                recorder = RunRecorder(args.output / run_id, run_id=run_id,
                    config={"condition": condition, "duration_s": args.duration, "runtime_policy": "scientific_unbounded",
                        "circuit_version": candidate.version, "shuffle": candidate.metadata.get("shuffle"), "pathway_ids": list(map(str, args.pathway_ids))},
                    hashes=hashes, source_commits=_source_commits(dataset), registry_version=registry.version,
                    citations=registry.citations, calibration={"encoder_version": SensoryEncoder.version, "decoder_version": "population-ema-v2",
                        "motor_timescale_s": .15, "success_distance_mm": args.success_distance_mm, "brain_initial_state": brain.initial_state,
                        "replay_source": f"intact-{seed}" if condition == "replay" else None}, seed=seed)
                metrics, trace = run_control_episode(brain=brain, body=body, registry=registry, recorder=recorder,
                    condition=condition, duration_s=args.duration, stimulus=StimulusSettings(),
                    pathway_ids=args.pathway_ids, success_distance_mm=args.success_distance_mm)
                rows[condition].append({**metrics, "seed": seed})
                if condition == "intact":
                    replay = trace
                print(json.dumps({"condition": condition, "seed": seed, "distance_mm": metrics["distance_mm"]}), flush=True)
            except Exception:
                # The episode closes resources once ownership has transferred.
                if recorder is None:
                    brain.close()
                    if body is not None:
                        body.close()
                raise
    report = {"schema_version": "2.0", "exploratory": args.exploratory or args.trials < 30,
        "calibration_seeds_reserved": calibration, "test_seeds": seeds, "hashes": hashes,
        "fixed_success_criterion": {"distance_mm_at_least": args.success_distance_mm},
        "conditions": {name: summarize_trials(values) for name, values in rows.items()}, "trials": rows,
        "interpretation": "Paired same-body locomotion controls; displacement is not evidence of spatial sensory computation or biological gait.",
        "production_qualified": False}
    (args.output / "control-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
