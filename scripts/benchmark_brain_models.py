"""Compare the existing Shiu Brian2 and GeNN implementations on identical impulses.

This measures end-to-end neural trials including setup/compilation/readout;
it is not a cumulative embodied profile or a full-graph throughput claim.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.circuit import CircuitDefinition
from flybrain.exact_recurrence import manifest_hash
from flybrain.recording import file_sha256
from flybrain.worker_lease import exclusive_brain_worker
from run_genn_equivalence import _brian2_result, _genn_result, _schedule_hash, _arrivals_at_boundary


@exclusive_brain_worker(root=ROOT)
def main():
    from brian2 import prefs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuit", type=Path, default=ROOT / "config/circuits/circuit_500.json.gz")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 500 or args.trials <= 0:
        parser.error("steps must be positive and divisible by 500; trials must be positive")
    circuit = CircuitDefinition.load(args.circuit)
    rng = np.random.default_rng(args.seed)
    events = [(step, index) for step in range(args.steps) for index in range(len(circuit.neuron_ids)) if rng.random() < .002]
    rows = []
    reference = reference_states = None
    for backend in ("brian2_numpy", "brian2_cython", "genn_cpu"):
        for trial in range(args.trials):
            if backend.startswith("brian2"):
                prefs.codegen.target = backend.removeprefix("brian2_")
            started = perf_counter()
            raster, states = (_genn_result if backend == "genn_cpu" else _brian2_result)(circuit, events, args.steps, ())
            wall = perf_counter()-started
            if reference is None:
                reference, reference_states = sorted(raster), states
            error = 0.0
            for index, (expected, actual) in enumerate(zip(reference_states, states)):
                for key in ("V", "g"):
                    expected_value = expected[key]
                    if key == "g" and backend == "genn_cpu":
                        expected_value = expected_value - _arrivals_at_boundary(circuit, reference, (index+1)*500, expected["ready"], ())
                    error = max(error, float(np.max(np.abs(expected_value-actual[key]))))
            rows.append({"backend": backend, "trial": trial, "wall_seconds_including_setup": wall,
                "spikes": len(raster), "spikes_exact": sorted(raster) == reference, "maximum_boundary_state_error_mV": error,
                "passed": sorted(raster) == reference and error <= 1e-9})
            gc.collect()
    report = {"schema_version": "1.0", "scope": "neural-only trial including setup/compilation/readout; not production speed qualification",
        "circuit_sha256": file_sha256(args.circuit), "recurrence_hash": manifest_hash(), "stimulus_seed": args.seed,
        "schedule_hash": _schedule_hash(events), "simulated_seconds_per_trial": args.steps*.0001,
        "results": rows, "passed": all(row["passed"] for row in rows),
        "summary": {backend: {"mean_wall_s": float(np.mean([row["wall_seconds_including_setup"] for row in rows if row["backend"] == backend])),
            "std_wall_s": float(np.std([row["wall_seconds_including_setup"] for row in rows if row["backend"] == backend])),
            "p95_wall_s": float(np.percentile([row["wall_seconds_including_setup"] for row in rows if row["backend"] == backend], 95))}
            for backend in ("brian2_numpy", "brian2_cython", "genn_cpu")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
