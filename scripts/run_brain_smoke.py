from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(r"D:\fruit-fly-data")
MODEL_ROOT = ROOT / "vendor" / "Drosophila_brain_model"
MODEL_DATA = DATA_ROOT / "flywire" / "FAFB_v783" / "model-ready"
RESULTS = DATA_ROOT / "runs" / "brain_smoke"
sys.path.insert(0, str(MODEL_ROOT))


def main() -> int:
    try:
        import pandas as pd
        from brian2 import Hz, second, prefs
        from model import default_params, run_exp
    except ImportError as exc:
        print(f"BLOCKED: install Brian2/pandas before running the whole-brain smoke test ({exc})")
        return 2

    completeness = MODEL_DATA / "Completeness_783.csv"
    connectivity = MODEL_DATA / "Connectivity_783.parquet"
    if not completeness.exists() or not connectivity.exists():
        print("BLOCKED: run scripts\\bootstrap.ps1 first")
        return 2
    neuron_id = int(pd.read_csv(completeness, index_col=0).index[0])
    RESULTS.mkdir(parents=True, exist_ok=True)
    params = dict(default_params)
    # Use the portable NumPy backend for this correctness smoke test. A later
    # benchmark can select C++ standalone once compiler flags are configured.
    prefs.codegen.target = "numpy"
    params.update({"t_run": 0.005 * second, "n_run": 1, "r_poi": 50 * Hz})
    run_exp(
        exp_name="first_neuron",
        neu_exc=[neuron_id],
        path_res=RESULTS,
        path_comp=completeness,
        path_con=connectivity,
        params=params,
        n_proc=1,
        force_overwrite=True,
    )
    output = RESULTS / "first_neuron.parquet"
    print(json.dumps({"status": "pass", "neuron_id": neuron_id, "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
