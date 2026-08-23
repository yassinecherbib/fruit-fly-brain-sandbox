# Local setup

## Prerequisites

- Windows x86-64.
- PowerShell 5+ (PowerShell 7 is also suitable).
- Git on `PATH`.
- Python **3.14.6**. `scripts/setup-python.ps1` first looks for the bundled Codex runtime and then for `python` on `PATH`, but rejects other versions.
- Visual Studio Build Tools 2022 with the MSVC x64 compiler and Windows SDK. These are required for the default Brian2 Cython backend; NumPy can run without them.
- Enough disk for the downloaded FAFB artifacts, pinned source checkouts, and run output. The capability report reads free space from the data-root drive.

## 1. Bootstrap data and pinned sources

From the repository root:

```powershell
.\scripts\bootstrap.ps1
```

The default data root is `D:\fruit-fly-data`. The script creates:

- `flywire/FAFB_v783/model-ready/` for completeness and weighted connectivity;
- `flywire/FAFB_v783/codex-annotations/` for Codex and official annotations;
- `flywire/FAFB_v783/manifests/` for retrieval/source metadata;
- `flygym/source/` for FlyGym;
- `runs/` for experiment outputs;
- `vendor/Drosophila_brain_model/` for the pinned offline model.

Codex downloads may require an authenticated session. If a Codex product cannot be downloaded, the script warns and continues; `verify_setup.py` will identify the missing artifact later.

To use another location:

```powershell
.\scripts\bootstrap.ps1 -DataRoot E:\fruit-fly-data
.\scripts\setup-python.ps1 -DataRoot E:\fruit-fly-data
```

Also change `data_root` in `config/dataset_manifest.json` to the same path before running the application. The manifest is deliberately explicit rather than reading an implicit environment variable.

## 2. Create the Python environment

```powershell
.\scripts\setup-python.ps1
```

This creates `.venv`, installs `requirements-lock.txt`, and installs the pinned FlyGym checkout editable. The lock was verified with Python 3.14.6 and includes Brian2 2.10.1, MuJoCo 3.9.0, FlyGym 2.1.0, FastAPI 0.141.1, Uvicorn 0.52.4, NumPy 2.5.2, Pandas 2.3.3, and PyArrow 22.0.0.

## 3. Verify inputs and native acceleration

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe scripts\run_brian2_cython_smoke.py
```

`verify_setup.py` checks snapshot, size, SHA-256, and basic CSV/Parquet structure. The Cython smoke test compiles a one-neuron Brian2 model. If it fails, run the application with the NumPy backend; do not edit the scientific model to hide a compiler problem.

## 4. Run the dashboard

```powershell
.\scripts\start.ps1
```

Open <http://127.0.0.1:8000>. `start.ps1` launches Uvicorn with `--host 127.0.0.1`, the package source directory as the app directory, and access logging disabled. You can choose another loopback port with `-Port 8010`.

The API's interactive schema is at <http://127.0.0.1:8000/api/docs> while the server is running.

## 5. Rebuild generated scientific artifacts

After changing the downloaded inputs or evidence-selection policy:

```powershell
.\.venv\Scripts\python.exe scripts\build_population_registry.py
.\.venv\Scripts\python.exe scripts\build_circuits.py
```

The circuit builder defaults to 500, 1,000, 2,000, and 5,000 neurons. Review the generated metadata and rerun causality/benchmark checks before treating a circuit as usable.

## 6. Test and benchmark

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_smoke.py
.\.venv\Scripts\python.exe scripts\verify_neural_causality.py
.\.venv\Scripts\python.exe scripts\benchmark_circuits.py --duration 1
```

See [TESTING.md](TESTING.md) for what each check proves and what it does not prove.

## Common setup problems

| Symptom | Cause and remedy |
| --- | --- |
| `data root does not exist` or missing artifacts | Run bootstrap, or correct `data_root` in `config/dataset_manifest.json`. |
| SHA-256/size mismatch | Delete the bad artifact and rerun bootstrap; do not silently update the manifest. |
| Codex annotation download warning | Sign in to the Codex/FlyWire portal, then rerun with `-CodexProducts consolidated_cell_types,connections_princeton` as appropriate. |
| Cython says MSVC/Windows SDK unavailable | Run from a Visual Studio Developer PowerShell, install the x64 C++ workload/SDK, or select the NumPy backend. `toolchain.py` also probes `C:\BuildTools`. |
| FlyGym import fails | Confirm the pinned clone exists under the data root and rerun `setup-python.ps1`. |
| Live Start is disabled | This is normally the benchmark gate: no candidate in `config/benchmarks.json` has passed the five-minute, ≥1×, <10 GB, zero-loss policy. |
| Offline job is rejected | Only one brain worker may run at once; wait for the live/offline worker to finish and verify the complete-model files exist. |
| Run stops with a memory error | The combined parent/worker RSS crossed the 10 GB soft or 12 GB hard limit. Reduce workload or use an offline preset; do not remove the guard. |
