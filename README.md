# FAFB Walking Lab

FAFB Walking Lab is a reproducible FAFB v783 walking instrument with two explicitly different products: a reduced local Brian2 research sandbox and a complete-brain GPU batch-and-replay pipeline. The complete path runs the real bilateral FlyGym camera, production encoder, double-precision PyGeNN recurrence, DNp09/DNa02 decoder, FlyGym/MuJoCo body, and lossless recorder in 50 ms control windows. Complete live control remains locked unless three independent five-minute embodied runs pass every scientific gate and timing reaches real time.

## What is implemented

The [October embodied upgrade](docs/EMBODIED_UPGRADE.md) adds interchangeable brain/motor interfaces, bilateral spatial features, population outputs with a 150 ms filter, output-excluded background drive, recorded slower-than-real-time science, repeated causal controls and an optional distinct MaleCNS model. The full 138,639-neuron FAFB graph has completed a short native closed-loop recording. Long-run scientific/behavioral qualification and full MaleCNS/VNC validation remain outstanding. Historical qualification paths retain their original encoder/decoder.

- Bilateral FlyGym compound-eye RGB capture, retaining a spatial grid with side, change, signed motion and localized expansion.
- Deterministic bilateral odor-field samples and temperature drives.
- Evidence-controlled FAFB v783 populations: LC9 (179), LC4 (104), DM1/Or42b ORNs (68), VP2 (7), VP3 (9), DNp09 (2), and DNa02 (2).
- Four nested reduced circuits: 500, 1,000, 2,000, and 5,000 neurons.
- Persistent Brian2 LIF simulation with Cython and NumPy CPU backends.
- DNp09 forward decoding and bilateral DNa02 steering into a FlyGym hybrid VNC/leg-pattern proxy.
- MuJoCo body telemetry, live browser visualization, and lossless bounded Parquet recording.
- Backward-compatible local Brian2 neural jobs (5, 10, 25, or 50 ms).
- Durable 10/60/300-second Kaggle or persistent-GPU jobs with strict request identity, restart recovery, validation, stable replay cursors, and timed environment changes.
- A compact 138,639-neuron/15,091,983-edge complete circuit format with 79 stable neuropil regions.
- A real embodied production runner fixed at 0.1 ms neural and MuJoCo timesteps.
- Dataset/source hashes, run manifests, causality checks, timing profiles, and physics/vision validation reports.

## Current status

The [LC9 walking repair](docs/WALKING_REPAIR.md) adds the missing visual input to DNp09 and regenerates the reduced circuits. A native camera/500-neuron/FlyGym episode walked 9.52 mm in one simulated second with finite physics and lossless recording. Camera-to-LC9 rate encoding and leg coordination remain explicit proxies; natural pursuit and real-time operation are unqualified. Historical standing recordings retain their original data.

Gate 0 and Gate 1 pass locally. Both pinned environments are reproducible, the real FlyGym/MuJoCo smoke runs, and the exact Brian2/PyGeNN suite passes twice with report hash `0e3da1b2e5b273206e6a3bedb1585873a1d1d8466933a6a6a19e2fff4b29f6bc`. Its 500-neuron/one-second case matches all 61,872 integer-timestep/FlyWire-ID spikes with maximum boundary-state error `1.261923898709938e-11 mV`.

The complete compact graph has been generated outside Git at the configured data root (201,698,017 bytes; SHA-256 `cc57707c88bfdb7471d23f0ec6fce1ba32d58b38090931469fbbd072b7413947`). The current-source Kaggle neural batch passed CUDA equivalence and complete-graph measurements on 16 October 2026; its ten-second recording contains 7,694,639 lossless spikes. The GPU neural batch option is enabled by the checked-in qualification and CUDA reports. Embodied qualification and real-time use remain locked. Recorded scientific CPU closed loops are available for reduced and complete FAFB circuits without a real-time claim.

The complete model data currently contains 138,639 neuron rows and 15,091,983 weighted directed edges (54,492,922 anatomical contacts). The reduced circuits are not the complete brain; they are deterministic evidence-preserving candidates for live experiments.

The zero-cost GPU feasibility gate has passed: the verified complete graph ran
on a free Kaggle P100 at `3.1346x` real time without spike output and `1.9050x`
while recording lossless spike Parquet over a ten-second trial. This validates
the direct-GeNN foundation and authorizes an exact-recurrence GPU prototype; it
does not yet make the embodied dashboard or its current Brian2 backend real
time. See [Free-compute feasibility](FREE_COMPUTE_FEASIBILITY.md).

## Technology stack

- Python 3.14.6 on Windows x86-64 for the application; Python 3.12/PyGeNN 5.4 for GeNN validation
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
.\scripts\setup_genn_venv.ps1
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe -m pytest
.\scripts\start.ps1
```

Open <http://127.0.0.1:8000>. The server binds to loopback only.

### Flight experiment

Install the pinned official wing/body assets once:

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap_flight.py
```

Choose **Movement → Flight · airborne release assay**, then start a recorded
science run. Flight has a separate 500-neuron circuit and also supports the
complete FAFB circuit on the CPU. DNp01 spikes gate a wing-pattern motor proxy;
DNg02 rates modulate bilateral stroke amplitude. MuJoCo computes wing fluid
forces and the resulting body trajectory. The viewer displays measured poses.

This is an experimental powered-flight mechanism from a 3 mm airborne release,
not a model of a ground launch or qualified sustained flight. It still needs
VNC/muscle physiology and calibrated flight control. The current reduced assay
activates DNp01; DNg02 is silent. See [flight mechanism](docs/FLIGHT_MECHANISM.md)
for the evidence and limits.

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
.\.venv-genn\Scripts\python.exe scripts\run_genn_equivalence.py

# Build the complete compact circuit outside Git
.\.venv\Scripts\python.exe scripts\build_complete_circuit.py --output D:\fruit-fly-data\flywire\FAFB_v783\model-ready\circuit_complete_v783.npz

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
7. Kaggle/persistent controls are enabled only by checked-in qualification reports whose recurrence and complete-model identities match the running code.

## License and provenance

The repository does not declare a project license file. The downloaded data and pinned upstream sources retain their own licenses and citations. See `config/dataset_manifest.json`, `config/populations.json`, and the run manifests for provenance and hashes.
