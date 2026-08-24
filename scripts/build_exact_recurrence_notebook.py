from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "kaggle_exact_recurrence_probe.py"
OUTPUT = ROOT / "notebooks" / "kaggle_exact_recurrence.ipynb"
SUBMIT_OUTPUT = ROOT / ".kaggle-exact-submit" / "kaggle_exact_recurrence.ipynb"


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
                    "# FAFB v783 exact recurrence probe\n",
                    "\n",
                    "This second-phase probe benchmarks the application's exact Brian2 `method=linear` LIF recurrence in PyGeNN 5.4.0 on a free P100. It runs the full graph through predetermined sensory trains, lossless Parquet recording, and host-side descending-neuron decoding. It is neural-only; real FlyGym/MuJoCo belongs to the embodied qualification gate.\n",
                    "\n",
                    "Before running, enable **Internet** and select a **P100 GPU**. The report is written to `/kaggle/working/flybrain-exact-recurrence/exact-recurrence-report.json`; the final gate is `proceed_to_embodied_benchmark`.\n",
                ],
            },
            code_cell(
                "from pathlib import Path\n"
                f"probe_source = {probe_source!r}\n"
                "probe_path = Path('/kaggle/working/kaggle_exact_recurrence_probe.py')\n"
                "probe_path.write_text(probe_source, encoding='utf-8')\n"
                "print(f'Prepared {probe_path}')\n"
            ),
            code_cell(
                "%run /kaggle/working/kaggle_exact_recurrence_probe.py "
                "--workdir /kaggle/working/flybrain-exact-recurrence\n"
            ),
            code_cell(
                "import json\n"
                "from pathlib import Path\n"
                "report_path = Path('/kaggle/working/flybrain-exact-recurrence/exact-recurrence-report.json')\n"
                "report = json.loads(report_path.read_text())\n"
                "report['stages'], report['gates']\n"
            ),
        ],
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    serialized = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SUBMIT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(serialized, encoding="utf-8")
    SUBMIT_OUTPUT.write_text(serialized, encoding="utf-8")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
