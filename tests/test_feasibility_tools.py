from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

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
