# FAFB Walking Lab

A local, CPU-only scientific sandbox joining a connectome-derived Brian2 circuit to a FlyGym/MuJoCo fly:

`compound-eye pixels + antenna samples + temperature → FAFB v783 circuit → DNp09/DNa02 → VNC proxy → body`

The project enforces a strict no-shortcut rule. The motor bridge receives only neural output; it never receives stimulus coordinates. If the neural output is disconnected, forward and turn become zero. Whole-brain v783 experiments are separate, slow, neural-only jobs.

## Current verified status

- FAFB snapshot: v783 only; five data artifacts pass their recorded SHA-256 hashes.
- Evidence registry: 104 LC4, 68 DM1/Or42b ORNs, 7 VP2 warming cells, 9 VP3 cooling cells, bilateral DNp09, and bilateral DNa02. Sides come from official annotations.
- Reduced circuits: deterministic, nested 500/1,000/2,000/5,000-neuron candidates with every evidence seed, signed recurrent edges, a five-synapse floor, and retained paths of at most four hops.
- Neural causality: paired deterministic Brian2 runs show all four sensory populations changing DNp09/DNa02 spike counts through retained v783 edges. This is a model result, not measured physiology.
- Runtime: Brian2 Cython by default (NumPy remains available as a fallback), FlyGym 2.1/MuJoCo 3.9 at the validated 0.1 ms physics timestep, real bilateral compound-eye RGB capture, bounded asynchronous Parquet recording, a local FastAPI dashboard, and 10/12 GB memory guards.
- Cython acceleration: verified with Visual Studio Build Tools 2022 and Windows SDK 10.0.26100. The app automatically loads the installed x64 developer environment from `C:\BuildTools` when launched from an ordinary shell.
- Live walking: currently unavailable by design. The historical 0.174× preflight used a 0.5 ms physics timestep that later failed gait/contact validation; it cannot qualify a circuit. The validated 0.1 ms loop is slower, so the Start button remains disabled.
- Offline whole brain: 5, 10, 25, and 50 ms presets are available. These jobs are not embodied.

The historical candidate measurements are in `config/benchmarks.json`; camera, physics, and asynchronous-recording audits are in `config/vision_benchmark.json`, `config/physics_timestep_benchmark.json`, and `config/incremental_profile_optimized.json`. Only a new full 300-second pass using the validated production settings can enable live mode.

## Start the dashboard

From PowerShell:

```powershell
.\scripts\start.ps1
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server binds only to the loopback address. The dashboard shows the capability gate, editable environment, arena/body telemetry, activity proxy, spike raster, evidence, events, recording status, and offline whole-brain jobs.

Because no candidate currently qualifies, use the dashboard’s **Complete v783 brain** panel for offline jobs. Live controls will become available automatically only after `config/benchmarks.json` contains a genuine qualifying five-minute result.

## Reproduce the environment and data

The bootstrap keeps source in this repository and reusable data under `D:\fruit-fly-data`:

```powershell
.\scripts\bootstrap.ps1
.\scripts\setup-python.ps1
```

The setup uses the exact Python 3.14 package set in `requirements-lock.txt`, then installs FlyGym from commit `38c8ec61034cd59bc5ba0de20688d4a3c0000d60`. The Shiu source is pinned to `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`. Runtime policy and primary versions are in `config/runtime_manifest.json`; dataset hashes and source URLs are in `config/dataset_manifest.json`.

To reconstruct evidence and candidate circuits from the pinned artifacts:

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe scripts\build_population_registry.py
.\.venv\Scripts\python.exe scripts\build_circuits.py
```

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_smoke.py
.\.venv\Scripts\python.exe scripts\verify_neural_causality.py
.\.venv\Scripts\python.exe scripts\benchmark_circuits.py --duration 1
```

Only run the required qualification soak on a laptop connected to power:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_circuits.py --duration 300
```

That command measures every candidate after warm-up. A candidate passes only at ≥1× wall-clock speed, below 10 GB combined memory, with zero lost records and observed descending spikes. The largest passing circuit is selected automatically.

## Recorded data

Runs are written to `D:\fruit-fly-data\runs\<run-id>`. Reduced live runs record every spike plus telemetry, region proxies, parameter changes, evidence versions, seeds, hashes, capabilities, calibration, and performance in bounded Parquet chunks. One writer thread may encode/write in the background, with one waiting batch maximum; a full queue blocks the simulation and never drops data. `finish()` drains all accepted rows before `summary.csv` and the successful final manifest are written.

The neuropil display is a synapse-weighted activity proxy, not calcium activity. The locomotion controller is a VNC/leg-pattern proxy, not a VNC simulation. Curated SWC anatomy is intentionally not downloaded in bulk; an anatomy pane remains unavailable until official skeletons are selected and fetched on demand (maximum 20).

## API

- `GET /api/capabilities`
- `POST /api/runs`
- `PATCH /api/runs/{id}/environment`
- `POST /api/runs/{id}/pause`, `/resume`, or `/stop`
- `GET /api/runs/{id}`
- `POST /api/offline-jobs`
- `GET /api/offline-jobs/{id}`
- `WS /ws/runs/{id}`

Interactive API documentation is at [http://127.0.0.1:8000/api/docs](http://127.0.0.1:8000/api/docs) while the app is running.

## Scientific scope

The supported claim is deliberately narrow: a reduced FAFB-v783-derived spiking circuit can control high-level walking initiation and steering through an explicit VNC proxy, provided the machine passes the live qualification gate. This build has verified neural propagation but has not passed that real-time hardware gate. It does not claim a complete embodied brain, leg-level neural control, autonomous target seeking, learning, flight, or measured physiology.
