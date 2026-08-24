# FAFB Walking Lab

FAFB Walking Lab is a local, CPU-only scientific sandbox that connects measured sensory features to a reduced FAFB v783 spiking circuit and then to a FlyGym/MuJoCo fly-body proxy. It is designed for reproducible experiments and honest performance reporting: the dashboard does not enable live mode unless a recorded five-minute run reaches at least 1× real time, stays below the memory budget, records descending spikes, and loses no rows.

The repository also contains a separate offline path for short experiments using the complete v783 brain model. That path is neural-only and is never coupled to body movement.

## What is implemented

- Bilateral FlyGym compound-eye RGB capture, reduced to luminance, frame change, motion, and looming features.
- Deterministic bilateral odor-field samples and temperature drives.
- Evidence-controlled FAFB v783 populations: LC4 (104), DM1/Or42b ORNs (68), VP2 (7), VP3 (9), DNp09 (2), and DNa02 (2).
- Four nested reduced circuits: 500, 1,000, 2,000, and 5,000 neurons.
- Persistent Brian2 LIF simulation with Cython and NumPy CPU backends.
- DNp09 forward decoding and bilateral DNa02 steering into a FlyGym hybrid VNC/leg-pattern proxy.
- MuJoCo body telemetry, live browser visualization, and lossless bounded Parquet recording.
- Short offline jobs against the complete v783 model (5, 10, 25, or 50 ms presets).
- Dataset/source hashes, run manifests, causality checks, timing profiles, and physics/vision validation reports.

## Current status

The live dashboard is intentionally unavailable in the checked-in benchmark state. The best recorded candidate is `fafb-v783-500` at `0.174×` real time under the historical complete-loop preflight, and the validated 0.1 ms physics configuration is slower. No candidate has passed the required five-minute qualification gate. The offline complete-brain panel remains available when the downloaded model data is present.

The complete model data currently contains 138,639 neuron rows and 15,091,983 weighted directed edges (54,492,922 anatomical contacts). The reduced circuits are not the complete brain; they are deterministic evidence-preserving candidates for live experiments.

The zero-cost GPU feasibility gate has passed: the verified complete graph ran
on a free Kaggle P100 at `3.1346x` real time without spike output and `1.9050x`
while recording lossless spike Parquet over a ten-second trial. This validates
the direct-GeNN foundation and authorizes an exact-recurrence GPU prototype; it
does not yet make the embodied dashboard or its current Brian2 backend real
time. See [Free-compute feasibility](FREE_COMPUTE_FEASIBILITY.md).

## Technology stack

- Python 3.14.6 on Windows x86-64 (the verified environment)
- Brian2 2.10.1, NumPy, Pandas, PyArrow
- FlyGym 2.1.0 and MuJoCo 3.9.0
- FastAPI + Uvicorn + WebSockets
- Plain HTML, CSS, and JavaScript served as static assets; there is no Node build step
- `pytest` for automated tests
- PowerShell bootstrap/setup/launcher scripts

## Quick start

The default data root is `D:\fruit-fly-data`. The bootstrap downloads the pinned FAFB v783 artifacts, clones the pinned FlyGym and Shiu model sources, and writes retrieval metadata.

```powershell
.\scripts\bootstrap.ps1
.\scripts\setup-python.ps1
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe -m pytest
.\scripts\start.ps1
```

Open <http://127.0.0.1:8000>. The server binds to loopback only.

If the data root is elsewhere, pass the same `-DataRoot` value to both PowerShell setup scripts and update `config/dataset_manifest.json` so its `data_root` matches. Do not commit downloaded datasets or secrets.

## Useful commands

```powershell
# Rebuild evidence registry and reduced circuits from downloaded data
.\.venv\Scripts\python.exe scripts\build_population_registry.py
.\.venv\Scripts\python.exe scripts\build_circuits.py

# Contract, data, and model checks
.\.venv\Scripts\python.exe scripts\run_smoke.py
.\.venv\Scripts\python.exe scripts\verify_neural_causality.py
.\.venv\Scripts\python.exe scripts\run_brian2_cython_smoke.py

# Candidate performance preflight
.\.venv\Scripts\python.exe scripts\benchmark_circuits.py --duration 1

# Diagnostics used by the current performance reports
.\.venv\Scripts\python.exe scripts\profile_incremental_loop.py
.\.venv\Scripts\python.exe scripts\benchmark_vision.py
.\.venv\Scripts\python.exe scripts\benchmark_physics_timestep.py
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — components, boundaries, data flow, and lifecycle diagrams.
- [Project structure](docs/PROJECT_STRUCTURE.md) — meaningful directories and files.
- [Setup](docs/SETUP.md) — prerequisites, installation, data, and troubleshooting.
- [Environment variables](docs/ENVIRONMENT.md) — runtime/build environment inputs and data-root configuration.
- [API](docs/API.md) — HTTP and WebSocket contracts with validation and status codes.
- [Database and persistence](docs/DATABASE.md) — the project has no database; this explains its file-backed storage.
- [Scientific model](docs/SCIENTIFIC_MODEL.md) — evidence, reduced circuits, sensors, brain, decoder, and limits.
- [Testing and benchmarks](docs/TESTING.md) — test commands, gates, and interpretation of reports.
- [Deployment and operations](docs/DEPLOYMENT.md) — local deployment model, hosting constraints, and run artifacts.
- [Implementation record](IMPLEMENTATION.md) — detailed historical implementation and validation notes.
- [Free-compute feasibility](FREE_COMPUTE_FEASIBILITY.md) — the zero-cost full-graph/Kaggle feasibility gate.

## Architectural constraints worth knowing

1. The API is local-only and has no authentication system. Do not expose it directly to an untrusted network.
2. Live and offline workers are separate spawned processes, and only one brain-loading worker may run at a time.
3. The motor bridge receives neural output only. Disconnecting the brain produces neutral forward/turn commands.
4. The neuropil display is a synapse-weighted activity proxy, not calcium activity; the body is a VNC/leg-pattern proxy, not a VNC neural simulation.
5. The recorder uses a bounded one-batch queue and blocks under backpressure. It fails the run instead of dropping scientific rows.
6. The production physics timestep is FlyGym's validated 0.1 ms reference. Larger timesteps require an explicit experimental flag and are not eligible for live qualification.

## License and provenance

The repository does not declare a project license file. The downloaded data and pinned upstream sources retain their own licenses and citations. See `config/dataset_manifest.json`, `config/populations.json`, and the run manifests for provenance and hashes.
