"""Measured reduced-circuit walking regression, with matched causal controls.

This is an exploratory functional check, not biological or real-time
qualification. It uses native cameras and records extracted visual features,
integer-timestep spikes, decoded motor commands and geometry poses. Contact
diagnostics are summarized per episode; raw camera frames are not saved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.adapters import SensoryEncoder
from flybrain.backends import FAFBBrain
from flybrain.body import FlyGymVNCProxy
from flybrain.circuit import CircuitDefinition
from flybrain.contracts import StimulusSettings
from flybrain.evidence import EvidenceRegistry
from flybrain.experiments import run_control_episode
from flybrain.recording import RunRecorder, file_sha256
from flybrain.runtime import _source_commits
from flybrain.worker_lease import exclusive_brain_worker


@exclusive_brain_worker(root=ROOT)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[23, 24, 25])
    parser.add_argument("--backend", choices=("numpy", "cython"), default="numpy")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    registry = EvidenceRegistry.load(ROOT / "config/populations.json")
    dataset = json.loads((ROOT / "config/dataset_manifest.json").read_text())
    path = ROOT / "config/circuits/circuit_500.json.gz"
    circuit = CircuitDefinition.load(path)
    outputs = registry.ids("descending_forward") + registry.ids("descending_steering")
    hashes = {"circuit": file_sha256(path), "populations": file_sha256(ROOT / "config/populations.json")}
    rows = []
    for seed in args.seeds:
        for condition in ("intact", "no_input", "pathway_lesion", "output_lesion"):
            folder = args.output / f"{condition}-{seed}"
            brain = FAFBBrain(circuit, seed=seed, backend=args.backend,
                             selected_rate_ids=outputs, background_excluded_ids=outputs)
            body = None
            recorder = None
            try:
                body = FlyGymVNCProxy(seed=seed)
                recorder = RunRecorder(folder, run_id=folder.name,
                    config={"condition": condition, "duration_s": args.duration, "runtime_policy": "scientific_unbounded"},
                    hashes=hashes, source_commits=_source_commits(dataset),
                    registry_version=registry.version, citations=registry.citations,
                    calibration={"encoder_version": SensoryEncoder.version, "decoder_version": "population-ema-v2",
                                 "brain_initial_state": brain.initial_state, "production_qualified": False}, seed=seed)
                metrics, _ = run_control_episode(brain=brain, body=body, registry=registry, recorder=recorder,
                    condition=condition, duration_s=args.duration, stimulus=StimulusSettings(),
                    pathway_ids=registry.ids("visual_walking"))
                telemetry = pq.read_table(sorted(folder.glob("telemetry-*.parquet"))).to_pandas()
                spike_paths = sorted(folder.glob("spikes-*.parquet"))
                spikes = pq.read_table(spike_paths).to_pandas() if spike_paths else None
                forward_spikes = 0 if spikes is None else int(spikes.flywire_id.isin(registry.ids("descending_forward")).sum())
                expected_spikes = recorder.spikes_written
                saved_spikes = 0 if spikes is None else len(spikes)
                row = {**metrics, "seed": seed, "forward_spikes": forward_spikes,
                       "walking_frames": int(telemetry.gait.eq("walk").sum()),
                       "max_forward": float(telemetry.forward.max()), "min_height_mm": float(telemetry.z_mm.min()),
                       "saved_spikes": saved_spikes, "recorded_spikes": expected_spikes,
                       "lost_records": expected_spikes - saved_spikes,
                       "recording_sha256": {p.name: file_sha256(p) for p in folder.glob("*.parquet")}}
                if condition == "intact":
                    row["passed"] = bool(forward_spikes > 0 and row["walking_frames"] > 0 and metrics["distance_mm"] >= 1
                        and metrics["finite_physics"] and row["min_height_mm"] > .2
                        and metrics["minimum_contact_distance"] > -.03 and saved_spikes == expected_spikes)
                else:
                    row["passed"] = bool(forward_spikes == 0 and row["walking_frames"] == 0
                        and row["max_forward"] == 0 and metrics["distance_mm"] < .1
                        and metrics["finite_physics"] and saved_spikes == expected_spikes)
                rows.append(row)
                report = {"schema_version": "1.0", "scope": "exploratory reduced FAFB camera/brain/gait functional regression",
                          "production_qualified": False, "hashes": hashes,
                          "conditions": rows, "passed": len(rows) == len(args.seeds)*4 and all(r["passed"] for r in rows),
                          "limitations": ["Pixel-to-LC9 rates and leg coordination are declared proxies.",
                                          "This does not qualify biological behavior, full-brain gait, or real-time operation."]}
                (args.output / "walking-report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps({k: row[k] for k in ("seed", "condition", "forward_spikes", "walking_frames", "distance_mm", "passed")}), flush=True)
            finally:
                if recorder is None:
                    brain.close()
                    if body is not None:
                        body.close()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
