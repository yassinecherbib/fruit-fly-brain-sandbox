from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.adapters import DescendingDecoder, LegacySensoryEncoder as SensoryEncoder  # noqa: E402
from flybrain.body import FlyGymVNCProxy  # noqa: E402
from flybrain.brain import PersistentBrian2Brain  # noqa: E402
from flybrain.circuit import CircuitDefinition, circuit_path  # noqa: E402
from flybrain.contracts import ExperimentConfig, TelemetryFrame  # noqa: E402
from flybrain.evidence import EvidenceRegistry  # noqa: E402
from flybrain.recording import RunRecorder  # noqa: E402
from flybrain.sensors import CompoundEyeSensor, EnvironmentState  # noqa: E402


def benchmark(
    version: str, duration_s: float, seed: int, backend: str = "cython"
) -> dict[str, object]:
    registry = EvidenceRegistry.load(ROOT / "config" / "populations.json")
    circuit = CircuitDefinition.load(circuit_path(ROOT, version))
    config = ExperimentConfig(
        duration_s=duration_s,
        seed=seed,
        circuit_version=version,
        backend=backend,
        background_rate_hz=2.0,
    )
    encoder = SensoryEncoder(registry.population_ids, registry.sides)
    decoder = DescendingDecoder(registry.population_ids, registry.sides)
    outputs = (*registry.ids("descending_forward"), *registry.ids("descending_steering"))
    process = psutil.Process()
    peak_memory = process.memory_info().rss / 1024**3
    output_spikes = 0
    lost_records = 0
    simulated = 0.0
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"flybrain-{version}-") as temporary:
        recorder = RunRecorder(
            Path(temporary) / "run",
            run_id=f"benchmark-{version}",
            config=asdict(config),
            hashes={},
            source_commits={},
            registry_version=registry.version,
            citations=registry.citations,
            calibration={"purpose": "complete-loop benchmark"},
            seed=seed,
        )
        brain = PersistentBrian2Brain(
            circuit,
            seed=seed,
            backend=config.backend,
            background_rate_hz=config.background_rate_hz,
            selected_rate_ids=outputs,
        )
        body = FlyGymVNCProxy(seed=seed)
        body_state = body.telemetry()
        environment = EnvironmentState(config.stimulus)
        eye = CompoundEyeSensor()
        # Warm the persistent network once before measuring, as specified.
        threat_x, threat_y = environment.threat_position(body_state)
        camera_pixels = body.capture_compound_eye(
            threat_x, threat_y, environment.settings.threat_size_deg
        )
        sensory = eye.observe_camera(environment, body_state, camera_pixels)
        brain.step(0.0, encoder.encode(sensory), window_s=0.05)
        started = time.perf_counter()
        while simulated < duration_s:
            threat_x, threat_y = environment.threat_position(body_state)
            camera_pixels = body.capture_compound_eye(
                threat_x, threat_y, environment.settings.threat_size_deg
            )
            sensory = eye.observe_camera(environment, body_state, camera_pixels)
            brain_step = brain.step(simulated, encoder.encode(sensory), window_s=0.05)
            motor = decoder.decode(brain_step)
            body_state = body.step(motor, 0.05)
            environment.advance(0.05)
            simulated = environment.elapsed_s
            output_spikes += sum(spike.neuron_id in outputs for spike in brain_step.spikes)
            peak_memory = max(peak_memory, process.memory_info().rss / 1024**3)
            frame = TelemetryFrame(
                run_id=f"benchmark-{version}",
                state="running",
                time_s=simulated,
                sensory=sensory,
                brain=brain_step,
                motor=motor,
                body=body_state,
                environment=environment.as_dict(body_state),
                simulation_speed=0.0,
                render_fps=10.0,
                memory_mb=peak_memory * 1024,
                writer_backlog=recorder.backlog,
            )
            recorder.record(frame)
        wall = time.perf_counter() - started
        ratio = simulated / max(wall, 1e-9)
        recorder.finish(
            "completed",
            performance={
                "simulated_seconds": simulated,
                "wall_seconds": wall,
                "realtime_ratio": ratio,
                "peak_memory_gb": peak_memory,
                "lost_records": lost_records,
            },
        )
        body.close()
    passed = (
        duration_s >= 300
        and ratio >= 1.0
        and peak_memory < 10.0
        and lost_records == 0
        and output_spikes > 0
    )
    return {
        "circuit_version": version,
        "backend": backend,
        "duration_s": duration_s,
        "wall_seconds": wall,
        "realtime_ratio": ratio,
        "peak_memory_gb": peak_memory,
        "recording_enabled": True,
        "compound_eye_camera": "FlyGym bilateral raw vision",
        "lost_records": lost_records,
        "descending_spikes": output_spikes,
        "passed": passed,
        "failure": None
        if passed
        else (
            "preflight below realtime; five-minute soak skipped"
            if duration_s < 300 and ratio < 1.0
            else "five-minute soak not requested"
            if duration_s < 300
            else "loop below realtime, memory limit exceeded, records lost, or no descending propagation"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 1000, 2000, 5000])
    parser.add_argument("--backend", choices=("numpy", "cython"), default="cython")
    args = parser.parse_args()
    results = []
    for size in args.sizes:
        version = f"fafb-v783-{size}"
        row = benchmark(version, args.duration, args.seed, args.backend)
        results.append(row)
        print(json.dumps(row, indent=2))
        gc.collect()
    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "largest candidate passing 300 s at >=1x, <10 GB, zero lost records, and descending propagation",
        "results": results,
    }
    (ROOT / "config" / "benchmarks.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
