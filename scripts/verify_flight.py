"""Native camera -> FAFB spikes -> fluid-wing flight controls, with recordings."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flybrain.adapters import SensoryEncoder
from flybrain.backends import ReducedFAFBBrain, FullFAFBBrain, population_output, fafb_source_hashes, verify_complete_artifact
from flybrain.circuit import CircuitDefinition, circuit_path
from flybrain.contracts import ExperimentConfig, TelemetryFrame, jsonable
from flybrain.evidence import EvidenceRegistry
from flybrain.flight import FlightDecoder, FlightSensoryEncoder, FlyBodyFlightProxy
from flybrain.recording import RunRecorder, file_sha256
from flybrain.sensors import CompoundEyeSensor, EnvironmentState
from flybrain.worker_lease import exclusive_brain_worker


@exclusive_brain_worker(root=ROOT)
def episode(destination, *, condition, seed, duration_s, backend, complete=False):
    config = ExperimentConfig(locomotion="flight", circuit_version="fafb-v783-complete" if complete else "fafb-v783-flight-500",
                              runtime_policy="scientific_unbounded", seed=seed, duration_s=duration_s, backend=backend)
    registry_path = ROOT / "config/populations_flight.json"
    registry = EvidenceRegistry.load(registry_path)
    dataset = json.loads((ROOT / "config/dataset_manifest.json").read_text())
    path = Path(dataset["data_root"]) / dataset["paths"]["model_ready"] / "circuit_complete_v783.npz" if complete else circuit_path(ROOT, config.circuit_version)
    options = {}
    if complete:
        options["expected_source_hashes"] = fafb_source_hashes(dataset)
        verify_complete_artifact(path, expected_source_hashes=options["expected_source_hashes"])
    circuit = CircuitDefinition.load(path)
    initiation = registry.ids("descending_flight_initiation")
    outputs = (*initiation, *registry.ids("descending_flight_power"))
    lesions = initiation if condition == "initiation_lesion" else outputs if condition == "output_lesion" else ()
    config = ExperimentConfig(**(asdict(config) | {"stimulus": config.stimulus, "lesions": lesions, "brain_output_connected": condition != "disconnected"}))
    brain = body = recorder = None
    wall = time.perf_counter()
    try:
        brain = (FullFAFBBrain if complete else ReducedFAFBBrain)(circuit, seed=seed, backend=backend,
            background_rate_hz=0. if condition == "no_input" else 2., selected_rate_ids=outputs,
            background_excluded_ids=outputs, lesions=lesions, **options)
        body = FlyBodyFlightProxy(root=ROOT)
        decoder = FlightDecoder(registry.population_ids, registry.sides)
        encoder = FlightSensoryEncoder(registry.population_ids, registry.sides)
        environment, eye = EnvironmentState(config.stimulus), CompoundEyeSensor(baseline_first_camera=True)
        recorder = RunRecorder(destination, run_id=destination.name, config=asdict(config),
            hashes={"circuit": file_sha256(path), "population_registry": file_sha256(registry_path),
                    "flight_body_manifest": file_sha256(ROOT / "config/flight_body.json"),
                    "flight_code": file_sha256(ROOT / "src/flybrain/flight.py")},
            source_commits={"flybody": body.asset_manifest["commit"]}, registry_version=registry.version,
            citations=registry.citations, calibration={"decoder": decoder.version, "encoder": encoder.version,
              "release_height_mm": 3., "release_pitch_degrees": 47.5, "initial_velocity": 0,
              "motor_proxy": "218 Hz analytic wing pattern; 0.5 s DNp01 bouts; DNg02 modulation",
              "condition": condition, "production_qualified": False}, seed=seed)
        state = body.telemetry()
        heights, snapshots, init_spikes, power_spikes, fly_frames, spike_count = [state.z_mm], [], 0, 0, 0, 0
        for window in range(round(duration_s/.05)):
            camera = body.capture_compound_eye(*environment.threat_position(state), environment.settings.threat_size_deg)
            sensory = eye.observe_camera(environment, state, camera, blank=condition == "no_input")
            drives = {} if condition == "no_input" else encoder.encode(sensory)
            neural = brain.step(window*.05, drives, window_s=.05)
            command = decoder.decode(neural, connected=condition != "disconnected", silenced_ids=lesions)
            state = body.step(command, .05)
            environment.advance(.05)
            init_spikes += sum(s.neuron_id in initiation for s in neural.spikes)
            spike_count += len(neural.spikes)
            power_spikes += sum(s.neuron_id in registry.ids("descending_flight_power") for s in neural.spikes)
            fly_frames += command.gait == "fly"
            heights.append(state.z_mm)
            diagnostics = body.physics_diagnostics()
            snapshots.append(jsonable(diagnostics))
            recorder.record(TelemetryFrame(destination.name, "running", (window+1)*.05, sensory, neural, command,
                state, environment.as_dict(state), (window+1)*.05/max(time.perf_counter()-wall, 1e-9), 0, 0, recorder.backlog))
        recorder.flush(duration_s)
        recorder.finish(status="completed", performance={"wall_time_s": time.perf_counter()-wall, "simulated_seconds": duration_s}, warnings=("Airborne release assay; stable flight and ground launch unqualified",))
        result = dict(condition=condition, seed=seed, duration_s=duration_s, complete=complete, initiation_spikes=init_spikes,
            power_spikes=power_spikes, powered_frames=fly_frames, maximum_sampled_height_mm=max(heights),
            final_height_mm=heights[-1], final_x_mm=state.x_mm, final_y_mm=state.y_mm,
            finite=all(x["finite_state"] for x in snapshots), powered_physics_steps=body.powered_steps,
            wall_time_s=time.perf_counter()-wall, recording_manifest=str(destination / "run-manifest.json"),
            maximum_physics_height_mm=max(x["maximum_height_mm"] for x in snapshots),
            physics_warnings=max(x["physics_warnings"] for x in snapshots),
            lost_spikes=spike_count-recorder.spikes_written, lost_frames=round(duration_s/.05)-recorder.frames_written)
        result["passed"] = result["finite"] and result["physics_warnings"] == 0 and result["lost_spikes"] == 0 and result["lost_frames"] == 0 and (fly_frames > 0 and init_spikes > 0 and max(heights) > 3.5 if condition == "intact" else fly_frames == 0 and body.powered_steps == 0)
        (destination / "flight_physics.json").write_text(json.dumps(snapshots, indent=2))
        (destination / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return result
    finally:
        if recorder is not None and not recorder._closed:
            recorder.finish(status="error", performance={}, warnings=("verification interrupted",))
        if body is not None:
            body.close()
        if brain is not None:
            brain.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=ROOT / "runs/flight-controls")
    parser.add_argument("--duration", type=float, default=1.)
    parser.add_argument("--seeds", nargs="+", type=int, default=[23, 24, 25])
    parser.add_argument("--conditions", nargs="+", default=["intact", "no_input", "initiation_lesion", "output_lesion", "disconnected"])
    parser.add_argument("--backend", choices=["numpy", "cython"], default="numpy")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    rows = [episode(args.destination / f"seed-{seed}-{condition}", condition=condition, seed=seed,
             duration_s=args.duration, backend=args.backend, complete=args.complete)
            for seed in args.seeds for condition in args.conditions]
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "summary.json").write_text(json.dumps(dict(passed=all(x["passed"] for x in rows), results=rows), indent=2))
    return 0 if all(x["passed"] for x in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
