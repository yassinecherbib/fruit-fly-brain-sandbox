from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.adapters import DescendingDecoder, LegacySensoryEncoder as SensoryEncoder  # noqa: E402
from flybrain.adapters import SensoryEncoder as SpatialSensoryEncoder, PopulationDecoder  # noqa: E402
from flybrain.circuit import CircuitDefinition  # noqa: E402
from flybrain.contracts import StimulusSettings  # noqa: E402
from flybrain.embodied import production_embodied_runner  # noqa: E402
from flybrain.evidence import EvidenceRegistry  # noqa: E402
from flybrain.exact_recurrence import manifest_hash  # noqa: E402
from flybrain.genn_brain import PersistentGeNNBrain  # noqa: E402
from flybrain.job_contracts import canonical_hash, write_json_atomic  # noqa: E402
from flybrain.recording import RunRecorder, file_sha256  # noqa: E402
from flybrain.qualification import embodied_model_identity


NEURON_COUNT = 138_639
EDGE_COUNT = 15_091_983


def _consolidate_spikes(recording_dir: Path, output: Path, circuit: CircuitDefinition) -> int:
    files = sorted(recording_dir.glob("spikes-*.parquet"))
    index = circuit.index_by_id
    tables: list[pa.Table] = []
    for path in files:
        table = pq.read_table(path)
        ids = [int(value) for value in table.column("flywire_id").to_pylist()]
        tables.append(
            pa.table(
                {
                    "time_s": table.column("time_s"),
                    "neuron_index": pa.array([index[value] for value in ids], type=pa.int64()),
                    "flywire_id": pa.array([str(value) for value in ids], type=pa.string()),
                }
            )
        )
    combined = (
        pa.concat_tables(tables)
        if tables
        else pa.table(
            {
                "time_s": pa.array([], type=pa.float64()),
                "neuron_index": pa.array([], type=pa.int64()),
                "flywire_id": pa.array([], type=pa.string()),
            }
        )
    )
    pq.write_table(combined, output, compression="zstd", row_group_size=250_000)
    return combined.num_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the real complete FAFB/FlyGym embodied worker")
    parser.add_argument("--request-manifest", type=Path, required=True)
    parser.add_argument("--circuit", type=Path, required=True)
    parser.add_argument("--populations", type=Path, default=ROOT / "config" / "populations.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "single_threaded_cpu"), default="cuda")
    parser.add_argument("--scientific-upgrade", action="store_true", help="Use measured spatial inputs, population filtering and no direct motor background drive")
    args = parser.parse_args()
    started_at_utc = datetime.now(timezone.utc).isoformat()

    request = json.loads(args.request_manifest.read_text(encoding="utf-8"))
    scientific = request.get("scientific", {})
    if canonical_hash(scientific) != request.get("request_hash"):
        raise RuntimeError("request manifest hash is invalid")
    if scientific.get("mode") != "embodied":
        raise RuntimeError("the embodied worker accepts only mode=embodied")
    if scientific.get("recurrence_hash") != manifest_hash():
        raise RuntimeError("request recurrence hash differs from the running code")
    if scientific.get("snapshot") != "783":
        raise RuntimeError("only FAFB snapshot v783 is supported")

    circuit = CircuitDefinition.load(args.circuit)
    if len(circuit.neuron_ids) != NEURON_COUNT or len(circuit.pre_indices) != EDGE_COUNT:
        raise RuntimeError(
            f"complete graph required: got {len(circuit.neuron_ids)} neurons and "
            f"{len(circuit.pre_indices)} edges"
        )
    registry = EvidenceRegistry.load(args.populations)
    missing = set(registry.all_ids) - set(circuit.neuron_ids)
    if missing:
        raise RuntimeError(f"production population IDs are absent from the complete graph: {sorted(missing)[:3]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    recording_dir = args.output_dir / "recording"
    encoder_type = SpatialSensoryEncoder if args.scientific_upgrade else SensoryEncoder
    decoder_type = PopulationDecoder if args.scientific_upgrade else DescendingDecoder
    encoder = encoder_type(registry.population_ids, registry.sides)
    decoder = decoder_type(registry.population_ids, registry.sides)
    model_identity = embodied_model_identity(ROOT, populations_path=args.populations,
        encoder_version=encoder.version, decoder_version=decoder.version,
        background_policy="exclude_outputs" if args.scientific_upgrade else "legacy_uniform",
        motor_timescale_s=getattr(decoder, "timescale_s", None))
    output_ids = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
    brain = PersistentGeNNBrain(
        circuit,
        seed=int(scientific["seed"]),
        backend=args.backend,
        background_rate_hz=2.0,
        selected_rate_ids=output_ids,
        timestep_ms=0.1,
        device_input_sources=True,
        background_excluded_ids=output_ids if args.scientific_upgrade else (),
        connectivity_layout="compact_csr" if args.backend == "cuda" else "sparse",
    )
    hashes = dict(scientific.get("dataset_hashes", {}))
    hashes.update(
        {
            "request": request["request_hash"],
            "recurrence": manifest_hash(),
            "circuit": file_sha256(args.circuit),
            "populations": file_sha256(args.populations),
        }
    )
    recorder = RunRecorder(
        recording_dir,
        run_id=str(scientific["job_id"]),
        config=scientific,
        hashes=hashes,
        source_commits={"code": str(scientific.get("code_version", "unknown"))},
        registry_version=registry.version,
        citations=registry.citations,
        calibration={
            "decoder_version": decoder.version,
            "control_window_ms": 50.0,
            "neural_timestep_ms": 0.1,
            "physics_timestep_ms": 0.1,
            "precision": "float64",
            "brain_initial_state": brain.initial_state,
            "encoder_version": encoder.version,
            "behavior_policy": "scientific-spatial-population" if args.scientific_upgrade else "historical",
            "model_identity": model_identity,
        },
        seed=int(scientific["seed"]),
        enabled=True,
        flush_interval_s=5.0,
        batch_row_limit=250_000,
    )
    runner = production_embodied_runner(
        run_id=str(scientific["job_id"]),
        duration_s=float(scientific["duration_s"]),
        seed=int(scientific["seed"]),
        stimulus=StimulusSettings(**dict(scientific.get("stimulus", {}))),
        stimulus_events=tuple(scientific.get("stimulus_events", ())),
        brain=brain,
        encoder=encoder,
        decoder=decoder,
        recorder=recorder,
        manifest_id=request["request_hash"],
        output_dir=args.output_dir,
        brain_connected=True,
        progress=lambda value: write_json_atomic(
            args.output_dir / "runner-progress.json", dict(value)
        ),
    )
    performance = dict(runner.run())
    spike_path = args.output_dir / "exact-recurrence-spikes.parquet"
    rows = _consolidate_spikes(recording_dir, spike_path, circuit)
    if rows != int(performance["spikes_recorded"]):
        raise RuntimeError("consolidated spike rows do not match the recorder counter")

    replay_path = args.output_dir / "replay-frames.parquet"
    camera_trace_path = args.output_dir / "camera-trace.parquet"
    run_manifest_path = recording_dir / "run-manifest.json"
    artifacts = {
        "spikes_sha256": file_sha256(spike_path),
        "replay_sha256": file_sha256(replay_path),
        "camera_trace_sha256": file_sha256(camera_trace_path),
        "run_manifest_sha256": file_sha256(run_manifest_path),
    }
    scientific_input = {
        key: scientific.get(key)
        for key in (
            "mode",
            "duration_s",
            "seed",
            "stimulus",
            "stimulus_events",
            "snapshot",
            "dataset_hashes",
            "recurrence_hash",
            "code_version",
        )
    }
    scientific_input["circuit_sha256"] = file_sha256(args.circuit)
    scientific_input["model_identity"] = model_identity
    validation = {
        "lossless_rows": (
            rows == int(performance["spikes_recorded"])
            and int(performance["frames_recorded"])
            == int(round(float(scientific["duration_s"]) / 0.05))
            and int(performance["missing_rows"]) == 0
            and int(performance["duplicate_rows"]) == 0
        ),
        "camera_valid": performance.get("camera_valid") is True,
        "physics_valid": performance.get("physics_valid") is True,
        "gait_valid": performance.get("gait_valid") is True,
        "motor_causality_valid": performance.get("motor_causality_valid") is True,
        "disconnected_neutral_valid": performance.get("disconnected_neutral_valid") is True,
        "real_flygym_body": performance.get("body_controller")
        == "FlyGym hybrid VNC/leg-pattern proxy",
        "host_memory_below_10_gb": float(performance.get("host_memory_gb", float("inf"))) < 10.0,
        "gpu_memory_below_14_gb": (
            performance.get("gpu_memory_gb") is not None
            and float(performance["gpu_memory_gb"]) < 14.0
        ),
    }
    report: dict[str, Any] = {
        "schema_version": "3.0",
        "result": "pass" if all(validation.values()) else "fail",
        "started_at_utc": started_at_utc,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_id": scientific["job_id"],
        "nonce": scientific["nonce"],
        "request_hash": request["request_hash"],
        "exact_recurrence_hash": manifest_hash(),
        "requested_duration_s": scientific["duration_s"],
        "seed": scientific["seed"],
        "mode": "embodied",
        "scientific_input_hash": canonical_hash(scientific_input),
        "model_identity": model_identity,
        "output_identity": canonical_hash(
            {
                "spikes": artifacts["spikes_sha256"],
                "replay": artifacts["replay_sha256"],
                "camera_trace": artifacts["camera_trace_sha256"],
            }
        ),
        "artifacts": artifacts,
        "validation": validation,
        "graph": {
            "neurons": len(circuit.neuron_ids),
            "aggregated_directed_edges": len(circuit.pre_indices),
            "sha256": scientific.get("dataset_hashes", {}),
            "circuit_sha256": file_sha256(args.circuit),
        },
        "stages": {
            "recorded_lossless": {
                "spikes": rows,
                "cumulative_spike_counter": rows,
                "control_windows": int(round(float(scientific["duration_s"]) / 0.05)),
            },
            "production_closed_loop": performance,
        },
    }
    report["report_hash"] = canonical_hash(report)
    write_json_atomic(args.output_dir / "exact-recurrence-report.json", report)
    write_json_atomic(
        args.output_dir / "job-result.json",
        {
            "job_id": scientific["job_id"],
            "nonce": scientific["nonce"],
            "request_hash": request["request_hash"],
            "exact_recurrence_hash": manifest_hash(),
            "report_hash": report["report_hash"],
        },
    )
    print(json.dumps(report, indent=2))
    return 0 if report["result"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
