from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "kaggle_full_graph_probe.py"
OUTPUT = ROOT / "notebooks" / "kaggle_full_graph_feasibility.ipynb"


def code_cell(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> int:
    probe_source = SOURCE.read_text(encoding="utf-8")
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# FAFB v783 full-graph feasibility probe\n",
                    "\n",
                    "This is the intentionally small **step-zero** test. It does not "
                    "implement the application backend. It checks whether direct PyGeNN "
                    "compiles, loads the exact 138,639-neuron / 15,091,983-edge graph, "
                    "and runs cheaply enough on Kaggle Free before that engineering work "
                    "is authorized.\n",
                    "\n",
                    "Before running: open **Notebook options**, enable **Internet**, and "
                    "select a **P100 GPU**. If P100 is unavailable or its CUDA toolkit "
                    "cannot compile GeNN, restart with **T4 x2**; the probe initially uses "
                    "one T4. Run both cells below. Expected first-run time is minutes, not "
                    "hours. The final JSON states `proceed_to_exact_backend: true/false`.\n",
                ],
            },
            code_cell(
                "from pathlib import Path\n"
                f"probe_source = {probe_source!r}\n"
                "probe_path = Path('/kaggle/working/kaggle_full_graph_probe.py')\n"
                "probe_path.write_text(probe_source, encoding='utf-8')\n"
                "print(f'Prepared {probe_path}')\n"
            ),
            code_cell(
                "%run /kaggle/working/kaggle_full_graph_probe.py "
                "--workdir /kaggle/working/flybrain-feasibility\n"
            ),
            code_cell(
                "import json\n"
                "from pathlib import Path\n"
                "report_path = Path('/kaggle/working/flybrain-feasibility/"
                "full-graph-feasibility-report.json')\n"
                "report = json.loads(report_path.read_text())\n"
                "report['projection'], report['gates']\n"
            ),
        ],
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
