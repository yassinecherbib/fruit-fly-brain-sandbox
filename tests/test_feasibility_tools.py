from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts.kaggle_exact_recurrence_probe import (
    EQUATION_CONSTANTS,
    SENSORY_NEURON_COUNT,
    closed_form_step,
    gate_results,
    projection as exact_projection,
)
from scripts.kaggle_full_graph_probe import projection


ROOT = Path(__file__).resolve().parents[1]


def test_projection_accounts_for_setup_simulation_io_and_storage(tmp_path: Path) -> None:
    spike_file = tmp_path / "spikes.parquet"
    spike_file.write_bytes(b"x" * 1_000)
    row = {
        "t_run": "10",
        "realtime_ratio": "0.1",
        "setup_time": "10",
        "build_time": "20",
        "sim_time": "100",
        "total_time": "135",
        "spikes": "200",
    }

    result = projection(row, spike_file)

    assert result["measured_compressed_bytes_per_spike"] == 5.0
    assert result["projected_five_minute_wall_hours"] == pytest.approx(
        3_180 / 3_600
    )
    assert result["projected_five_minute_spike_gib"] == pytest.approx(
        30_000 / 1024**3
    )
    assert result["fits_safe_ten_hour_session"] is True
    assert result["fits_safe_twenty_four_hour_week"] is True
    assert result["fits_sixteen_gib_spike_budget"] is True


def test_generated_kaggle_notebook_embeds_current_probe() -> None:
    notebook_path = ROOT / "notebooks" / "kaggle_full_graph_feasibility.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assignment = "".join(notebook["cells"][1]["source"]).splitlines()[1]
    embedded_source = ast.literal_eval(assignment.split("=", 1)[1].strip())
    probe_source = (ROOT / "scripts" / "kaggle_full_graph_probe.py").read_text(
        encoding="utf-8"
    )

    assert embedded_source == probe_source


def test_generated_exact_recurrence_notebook_embeds_current_probe() -> None:
    notebook_path = ROOT / "notebooks" / "kaggle_exact_recurrence.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assignment = "".join(notebook["cells"][1]["source"]).splitlines()[1]
    embedded_source = ast.literal_eval(assignment.split("=", 1)[1].strip())
    probe_source = (ROOT / "scripts" / "kaggle_exact_recurrence_probe.py").read_text(
        encoding="utf-8"
    )

    assert embedded_source == probe_source


def _numeric_expression(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in {"mV", "ms", "Hz"}:
        return 1.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _numeric_expression(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        left, right = _numeric_expression(node.left), _numeric_expression(node.right)
        return left * right if isinstance(node.op, ast.Mult) else left / right
    raise AssertionError(f"not a numeric expression: {ast.dump(node)}")


def test_exact_probe_constants_match_brain_source_of_truth() -> None:
    tree = ast.parse((ROOT / "src" / "flybrain" / "brain.py").read_text(encoding="utf-8"))
    values: dict[str, float] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            keys = [key.value for key in node.value.keys if isinstance(key, ast.Constant)]
            if "v_0" in keys:
                for key, value in zip(node.value.keys, node.value.values):
                    if isinstance(key, ast.Constant) and key.value in {"v_0", "v_rst", "v_th", "t_mbr", "tau"}:
                        values[key.value] = _numeric_expression(value)
    function_args = next(
        node.args
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    defaults_by_name = {
        argument.arg: _numeric_expression(default)
        for argument, default in zip(function_args.kwonlyargs, function_args.kw_defaults)
        if default is not None
        if argument.arg in {"timestep_ms", "background_rate_hz"}
    }
    refractory = next(
        _numeric_expression(keyword.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "NeuronGroup"
        for keyword in node.keywords
        if keyword.arg == "refractory"
    )
    delay = next(
        _numeric_expression(keyword.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Synapses"
        for keyword in node.keywords
        if keyword.arg == "delay"
    )
    assert values == {"v_0": -52.0, "v_rst": -52.0, "v_th": -45.0, "t_mbr": 20.0, "tau": 5.0}
    assert defaults_by_name == {"background_rate_hz": 2.0, "timestep_ms": 0.1}
    assert refractory == 2.2 and delay == 1.8
    numeric_literals = {
        float(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
    }
    assert EQUATION_CONSTANTS["synapse_weight_mv_per_count"] in numeric_literals
    assert EQUATION_CONSTANTS["external_event_mv"] in numeric_literals
    assert EQUATION_CONSTANTS["refractory_steps"] == refractory / EQUATION_CONSTANTS["dt_ms"]
    assert EQUATION_CONSTANTS["recurrent_delay_steps"] == delay / EQUATION_CONSTANTS["dt_ms"]


def test_exact_projection_and_gates_are_pure(tmp_path: Path) -> None:
    measurement = {
        "simulated_s": 10.0,
        "setup_s": 10.0,
        "build_s": 20.0,
        "sim_s": 100.0,
        "total_s": 135.0,
        "realtime_ratio": 0.1,
    }
    result = exact_projection(measurement, target_seconds=300.0, runs=3, spike_bytes=1_000)
    assert result["projected_run_s"] == pytest.approx(3_180.0)
    assert result["fits_safe_ten_hour_session"] is True
    assert result["fits_sixteen_gib_spike_budget"] is True
    stages = {"neural": {"status": "pass", "projection": result}, "body": {"status": "blocked"}}
    gates = gate_results(stages)
    assert gates["compile_and_full_graph_load"] is True
    assert gates["proceed_to_embodied_benchmark"] is True


def test_exact_recurrence_and_verified_sensory_count() -> None:
    assert SENSORY_NEURON_COUNT == 188
    v, g, refractory, fired = closed_form_step(-52.0, 0.0, incoming_v=68.75)
    assert fired is True
    assert (v, g, refractory) == (-52.0, 0.0, 22)
    v, g, remaining, fired = closed_form_step(v, g, incoming_g=10.0, refractory_steps=refractory)
    assert (v, g, remaining, fired) == (-52.0, 0.0, 21, False)
