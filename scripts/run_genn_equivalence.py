from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from importlib.metadata import version as package_version
import json
from pathlib import Path
import platform
import sys
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.circuit import CircuitDefinition  # noqa: E402
from flybrain.exact_recurrence import (  # noqa: E402
    DT_MS,
    RECURRENT_DELAY_STEPS,
    SYNAPSE_WEIGHT_MV,
    manifest,
    manifest_hash,
)
from flybrain.genn_brain import PersistentGeNNBrain  # noqa: E402
from flybrain.job_contracts import canonical_hash, write_json_atomic  # noqa: E402
from flybrain.recording import file_sha256  # noqa: E402
from flybrain.toolchain import configure_brian2_cache, ensure_msvc_environment  # noqa: E402


WINDOW_STEPS = 500
VALIDATION_BACKEND = "single_threaded_cpu"
VALIDATION_LAYOUT = "sparse"
STATE_TOLERANCE_MV = 1e-9
REQUIRED_CASES = (
    "rest_and_decay",
    "forced_threshold",
    "excitatory_and_inhibitory_recurrence",
    "delay_18_steps",
    "refractory_22_steps_and_input_discard",
    "outgoing_lesion",
    "consecutive_recording_windows",
    "circuit_500_one_second",
)


def tiny_circuit() -> CircuitDefinition:
    return CircuitDefinition(
        version="equivalence-v783",
        snapshot="783",
        neuron_ids=(101, 102, 103),
        pre_indices=(0, 1),
        post_indices=(1, 2),
        synapse_counts=(200, 200),
        signs=(1, -1),
        nt_types=("ACH", "GABA"),
        region_weights={101: {"LO_L": 1}, 102: {"SMP_L": 1}, 103: {"GNG": 1}},
        metadata={"seed_ids": [101, 103]},
    )


def _schedule_hash(events: Iterable[tuple[int, int]]) -> str:
    return canonical_hash([[int(step), int(index)] for step, index in sorted(events)])


def _boundary_hash(states: Iterable[tuple[np.ndarray, np.ndarray]]) -> str:
    digest = sha256()
    for voltage, conductance in states:
        for value in (voltage, conductance):
            array = np.ascontiguousarray(value, dtype="<f8")
            digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()


def _schedule(n: int, events: list[tuple[int, int]]):
    per_step: dict[int, list[int]] = {}
    for step, index in events:
        per_step.setdefault(int(step), []).append(int(index))

    def deliver(step_index: int, rates: np.ndarray) -> np.ndarray:
        counts = np.zeros(n, dtype=np.float64)
        for index in per_step.get(step_index, ()):
            counts[index] += 1.0
        return counts

    return deliver


def _brian2_result(
    circuit: CircuitDefinition,
    events: list[tuple[int, int]],
    total_steps: int,
    lesions: tuple[int, ...],
) -> tuple[list[tuple[int, int]], list[dict[str, np.ndarray]]]:
    from brian2 import Network, NeuronGroup, SpikeGeneratorGroup, SpikeMonitor, Synapses, defaultclock, mV, ms, prefs, start_scope

    ensure_msvc_environment()
    configure_brian2_cache(prefs)
    start_scope()
    defaultclock.dt = DT_MS * ms
    n = len(circuit.neuron_ids)
    lesion_indices = {circuit.index_by_id[value] for value in lesions}
    filtered = [(step, index) for step, index in events if index not in lesion_indices]
    neurons = NeuronGroup(
        n,
        """
        dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
        dg/dt = -g / tau : volt (unless refractory)
        """,
        threshold="v > v_th",
        reset="v = v_rst; g = 0*mV",
        refractory=2.2 * ms,
        method="linear",
        namespace={"v_0": -52 * mV, "v_rst": -52 * mV, "v_th": -45 * mV, "t_mbr": 20 * ms, "tau": 5 * ms},
    )
    neurons.v = -52 * mV
    neurons.g = 0 * mV
    drive = SpikeGeneratorGroup(
        n,
        np.asarray([index for _, index in filtered], dtype=int),
        np.asarray([step * DT_MS for step, _ in filtered]) * ms,
    )
    drive_syn = Synapses(
        drive, neurons, on_pre="v_post += 68.75*mV * int(not_refractory_post)"
    )
    drive_syn.connect(j="i")
    weights = np.asarray(circuit.synapse_counts, dtype=np.float64) * np.asarray(circuit.signs, dtype=np.float64) * 0.275
    for edge, pre in enumerate(circuit.pre_indices):
        if int(pre) in lesion_indices:
            weights[edge] = 0.0
    recurrent = Synapses(
        neurons,
        neurons,
        model="w : volt",
        on_pre="g_post += w * int(not_refractory_post)",
        delay=1.8 * ms,
    )
    recurrent.connect(i=circuit.pre_indices, j=circuit.post_indices)
    recurrent.w = weights * mV
    monitor = SpikeMonitor(neurons)
    network = Network(neurons, drive, drive_syn, recurrent, monitor)
    boundaries: list[dict[str, np.ndarray]] = []
    for _ in range(total_steps // WINDOW_STEPS):
        network.run(WINDOW_STEPS * DT_MS * ms)
        boundaries.append(
            {
                "V": np.asarray(neurons.v / mV, dtype=np.float64).copy(),
                "g": np.asarray(neurons.g / mV, dtype=np.float64).copy(),
                "ready": np.asarray(neurons.not_refractory, dtype=bool).copy(),
            }
        )
    timesteps = np.rint(np.asarray(monitor.t / ms, dtype=np.float64) / DT_MS).astype(np.int64)
    ids = np.asarray(monitor.i, dtype=np.int64)
    raster = [(int(step), int(circuit.neuron_ids[index])) for step, index in zip(timesteps, ids)]
    return raster, boundaries


def _genn_result(
    circuit: CircuitDefinition,
    events: list[tuple[int, int]],
    total_steps: int,
    lesions: tuple[int, ...],
) -> tuple[list[tuple[int, int]], list[dict[str, np.ndarray]]]:
    brain = PersistentGeNNBrain(
        circuit,
        seed=23,
        backend=VALIDATION_BACKEND,
        connectivity_layout=VALIDATION_LAYOUT,
        device_input_sources=False,
        background_rate_hz=0.0,
        selected_rate_ids=(),
        lesions=lesions,
    )
    brain.impulse_schedule = _schedule(len(circuit.neuron_ids), events)
    raster: list[tuple[int, int]] = []
    boundaries: list[dict[str, np.ndarray]] = []
    try:
        for window in range(total_steps // WINDOW_STEPS):
            result = brain.step(window * 0.05, {}, window_s=0.05)
            raster.extend((int(round(event.time_s / 0.0001)), int(event.neuron_id)) for event in result.spikes)
            snapshot = brain.state_snapshot()
            boundaries.append({"V": snapshot["V"], "g": snapshot["g"]})
    finally:
        brain.close()
        gc.collect()
    return raster, boundaries


def _arrivals_at_boundary(
    circuit: CircuitDefinition,
    raster: list[tuple[int, int]],
    boundary_step: int,
    ready: np.ndarray,
    lesions: tuple[int, ...],
) -> np.ndarray:
    """Brian2 has committed final-slot deliveries that GeNN commits next step.

    Normalize both systems to the explicitly hashed
    post-integration/pre-synaptic-delivery phase. The source spike is 18
    timesteps behind the final processed timestep, hence ``boundary-18-1``.
    """

    source_step = boundary_step - RECURRENT_DELAY_STEPS - 1
    spiking = {
        circuit.index_by_id[neuron_id]
        for timestep, neuron_id in raster
        if timestep == source_step
    }
    result = np.zeros(len(circuit.neuron_ids), dtype=np.float64)
    if not spiking:
        return result
    pre = np.asarray(circuit.pre_indices, dtype=np.int64)
    post = np.asarray(circuit.post_indices, dtype=np.int64)
    weights = (
        np.asarray(circuit.synapse_counts, dtype=np.float64)
        * np.asarray(circuit.signs, dtype=np.float64)
        * SYNAPSE_WEIGHT_MV
    )
    if lesions:
        lesion_indices = {circuit.index_by_id[value] for value in lesions}
        weights[np.isin(pre, list(lesion_indices))] = 0.0
    selected = np.isin(pre, list(spiking))
    np.add.at(result, post[selected], weights[selected])
    result *= np.asarray(ready, dtype=bool)
    return result


def run_case(
    name: str,
    circuit: CircuitDefinition,
    events: list[tuple[int, int]],
    total_steps: int,
    *,
    lesions: tuple[int, ...] = (),
) -> dict[str, Any]:
    expected, expected_states = _brian2_result(circuit, events, total_steps, lesions)
    actual, actual_states = _genn_result(circuit, events, total_steps, lesions)
    # Recording order among neurons that spike on the same timestep is a
    # backend implementation detail. The scientific identity is the exact
    # multiset of integer-timestep/FlyWire-ID pairs.
    expected = sorted(expected)
    actual = sorted(actual)
    spike_match = actual == expected
    max_error = 0.0
    reference_boundaries: list[tuple[np.ndarray, np.ndarray]] = []
    actual_boundaries: list[tuple[np.ndarray, np.ndarray]] = []
    for window_index, (expected_state, actual_state) in enumerate(
        zip(expected_states, actual_states)
    ):
        expected_g = expected_state["g"] - _arrivals_at_boundary(
            circuit,
            expected,
            (window_index + 1) * WINDOW_STEPS,
            expected_state["ready"],
            lesions,
        )
        reference_boundaries.append((expected_state["V"], expected_g))
        actual_boundaries.append((actual_state["V"], actual_state["g"]))
        for key in ("V", "g"):
            reference = expected_g if key == "g" else expected_state[key]
            max_error = max(max_error, float(np.max(np.abs(reference - actual_state[key]))))
    status = "pass" if spike_match and max_error <= STATE_TOLERANCE_MV else "fail"
    return {
        "name": name,
        "status": status,
        "total_steps": total_steps,
        "event_count": len(events),
        "schedule_hash": _schedule_hash(events),
        "brian2_spike_hash": canonical_hash(expected),
        "genn_spike_hash": canonical_hash(actual),
        "spike_count": len(actual),
        "spikes_exact": spike_match,
        "boundary_count": len(actual_states),
        "brian2_boundary_state_hash": _boundary_hash(reference_boundaries),
        "genn_boundary_state_hash": _boundary_hash(actual_boundaries),
        "max_boundary_state_error_mV": max_error,
        "state_tolerance_mV": STATE_TOLERANCE_MV,
        "boundary_state_phase": "post_integration_pre_synaptic_delivery",
        "lesions": [str(value) for value in lesions],
    }


def main() -> int:
    global VALIDATION_BACKEND, VALIDATION_LAYOUT
    parser = argparse.ArgumentParser(description="Run exact Brian2/PyGeNN equivalence gates")
    parser.add_argument("--output", type=Path, default=ROOT / "config" / "genn_equivalence_report.json")
    parser.add_argument("--backend", choices=("single_threaded_cpu", "cuda"), default="single_threaded_cpu")
    parser.add_argument("--layout", choices=("sparse", "compact_csr"), default="sparse")
    args = parser.parse_args()
    VALIDATION_BACKEND = args.backend
    VALIDATION_LAYOUT = args.layout
    circuit = tiny_circuit()
    cases: list[dict[str, Any]] = []
    failure: str | None = None
    try:
        cases.append(run_case("rest_and_decay", circuit, [], 500))
        cases.append(run_case("forced_threshold", circuit, [(3, 0)], 500))
        recurrence_events = [(step, 0) for step in range(3, 500, 25)] + [(120, 1)]
        cases.append(run_case("excitatory_and_inhibitory_recurrence", circuit, recurrence_events, 500))
        cases.append(run_case("delay_18_steps", circuit, [(3, 0)], 500))
        cases.append(run_case("refractory_22_steps_and_input_discard", circuit, [(3, 0), (10, 0), (30, 0)], 500))
        cases.append(run_case("outgoing_lesion", circuit, [(step, 0) for step in range(3, 500, 20)], 500, lesions=(101,)))
        cases.append(run_case("consecutive_recording_windows", circuit, [(step, 0) for step in range(3, 1000, 25)], 1000))
        circuit_500_path = ROOT / "config" / "circuits" / "circuit_500.json.gz"
        circuit_500 = CircuitDefinition.load(circuit_500_path)
        rng = np.random.default_rng(7)
        locations = np.nonzero(rng.random((10_000, 500)) < 150 * 0.0001)
        events_500 = [(int(step), int(index)) for step, index in zip(*locations)]
        cases.append(run_case("circuit_500_one_second", circuit_500, events_500, 10_000))
    except Exception as exc:
        import traceback
        failure = traceback.format_exc()
    passed = failure is None and len(cases) == len(REQUIRED_CASES) and all(case["status"] == "pass" for case in cases)
    dataset_manifest = ROOT / "config" / "dataset_manifest.json"
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "result": "pass" if passed else "fail",
        "exact_recurrence_hash": manifest_hash(),
        "recurrence": manifest(),
        "required_cases": list(REQUIRED_CASES),
        "cases": cases,
        "environment": {
            "genn_backend": args.backend,
            "connectivity_layout": args.layout,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "brian2": package_version("brian2"),
            "pygenn": package_version("pygenn"),
            "numpy": package_version("numpy"),
        },
        "artifacts": {
            "dataset_manifest_sha256": file_sha256(dataset_manifest),
            "circuit_500_sha256": file_sha256(ROOT / "config" / "circuits" / "circuit_500.json.gz"),
            "exact_recurrence_code_sha256": file_sha256(ROOT / "src" / "flybrain" / "exact_recurrence.py"),
            "genn_backend_code_sha256": file_sha256(ROOT / "src" / "flybrain" / "genn_brain.py"),
            "equivalence_runner_sha256": file_sha256(Path(__file__)),
        },
        "failure": failure,
    }
    report["report_hash"] = canonical_hash(report)
    write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
