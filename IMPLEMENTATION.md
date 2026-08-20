# FAFB Walking Lab — implementation record

Status: implemented locally and verified on Windows on 2026-08-20.

This document explains what was built, why each part exists, which scientific claims are supported, which parts are approximations, and what the current benchmark actually proves.

## 1. Executive summary

This project is a local scientific sandbox with the following intended signal path:

```text
FlyGym/MuJoCo environment
    ↓
real bilateral compound-eye pixels + bilateral antenna samples + temperature
    ↓
normalized sensory features
    ↓
reduced FAFB v783 spiking circuit
    ↓
DNp09 forward activity + DNa02 bilateral steering activity
    ↓
high-level FlyGym VNC/leg-pattern proxy
    ↓
MuJoCo fly body
```

The complete FAFB v783 model is available as a separate offline experiment. It is not coupled to body movement.

The live mode is deliberately disabled at present. The fastest finalized complete-loop candidate runs at about 0.174× real time, below the required 1.0× threshold. The application refuses to turn that result into a fake live demonstration.

## 2. What was built

### Data and provenance

- FAFB snapshot is pinned to v783.
- Dataset artifacts have recorded URLs, sizes, snapshots, and SHA-256 hashes.
- Official neuron annotations are used for neuron type and side.
- A versioned evidence registry records FlyWire IDs, sides, roles, selection queries, confidence, citations, and source hashes.
- The registry contains these populations:

| Population | Count | Role |
|---|---:|---|
| LC4 visual threat | 104 | camera-derived looming input |
| DM1/Or42b attractive odor | 68 | bilateral antenna odor input |
| VP2 warming | 7 | warming input |
| VP3 cooling | 9 | cooling input |
| DNp09 forward | 2 | forward-walking initiation |
| DNa02 steering | 2 | right-minus-left steering |

There are 192 distinct evidence seed neurons in total.

Pinned data artifacts:

| Artifact | Size | SHA-256 |
|---|---:|---|
| `Completeness_783.csv` | 3,465,987 bytes | `52b0ac6094cd32c546f8d4c341e094376f48f4e791f8db9b166de5dff8199ea4` |
| `Connectivity_783.parquet` | 100,804,642 bytes | `efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347` |
| `consolidated_cell_types.csv.gz` | 901,707 bytes | `8aba246d71dc40361677493629972ce3883048c3d02010adc42bda22962a1a2d` |
| `connections_princeton.csv.gz` | 68,456,801 bytes | `445f996bf6c4b1803b9ba186189138a3061ff8623aa94c0abcf38af30a5bd48b` |
| `Supplemental_file1_neuron_annotations.tsv` | 31,718,505 bytes | `9a4f8b2f843196074431ebd7cd883536afa1be86c8a4ce90970441e8be81d1be` |

### Reduced live circuits

Four deterministic, nested candidate circuits were generated:

| Circuit | Neurons | Retained edges |
|---|---:|---:|
| `fafb-v783-500` | 500 | 7,216 |
| `fafb-v783-1000` | 1,000 | 25,673 |
| `fafb-v783-2000` | 2,000 | 70,673 |
| `fafb-v783-5000` | 5,000 | 209,817 |

Every candidate retains all 192 evidence seeds.

The selection algorithm:

1. Start with every evidence seed.
2. Use connections with at least five synapses.
3. Find strong directed paths of at most four synaptic hops from sensory populations to DNp09/DNa02 outputs.
4. Preserve signed neurotransmitter direction and recurrent edges.
5. Add the strongest connected boundary neurons until the requested size is reached.
6. Break ties deterministically using weighted degree and FlyWire root ID.

The circuit metadata stores the algorithm, seed IDs, input IDs, output IDs, edge count, path counts, and snapshot.

### Persistent spiking brain

`PersistentBrian2Brain` constructs a Brian2 network once and advances it repeatedly. It does not recreate the network every control window.

The current reduced model uses Shiu-style leaky integrate-and-fire dynamics:

```text
dv/dt = (v0 - v + g) / membrane_time_constant
dg/dt = -g / synaptic_time_constant
```

Current parameters include:

- neural timestep: 0.1 ms;
- membrane time scale: 20 ms;
- conductance time scale: 5 ms;
- refractory period: 2.2 ms;
- synaptic delay: 1.8 ms;
- synaptic weight scale: 0.275 mV × synapse count × neurotransmitter sign;
- sensory Poisson input: up to 150 Hz;
- recorded background Poisson input: 2 Hz by default;
- initial voltage: -52 mV;
- threshold: -45 mV.

The supported backends are Cython and NumPy. Visual Studio Build Tools 2022, MSVC 14.44, and Windows SDK 10.0.26100 are verified on this workstation, so the reduced live network now defaults to Cython. The app automatically loads the x64 developer environment when launched from an ordinary shell. NumPy remains a manually selectable fallback. CUDA is explicitly disabled by the project’s CPU-only policy.

Implementation: [brain.py](src/flybrain/brain.py).

### Sensory processing

The sensory boundary is intentionally restricted. The encoder accepts normalized sensory observations, not environment coordinates.

#### Visual input

The real FlyGym body is created with vision enabled. A dark threat object is placed in the MuJoCo scene and rendered through the fly’s bilateral compound-eye cameras.

The raw RGB camera frames are reduced to features including:

- luminance;
- frame-to-frame change;
- motion proxy;
- dark-area expansion/looming proxy.

Threat coordinates are used internally to place the object in the physics scene, but they are not passed to the brain encoder or motor decoder.

#### Odor input

The environment has a deterministic Gaussian-like odor field with:

- source type;
- source position;
- radius;
- intensity;
- diffusion;
- temporal decay.

Concentration is sampled at two antenna positions. The encoder receives left and right sampled concentrations, not source coordinates.

#### Temperature input

Temperature is represented as a uniform room value. Values above 25 °C drive VP2; values below 25 °C drive VP3. Temperature never directly changes speed, turn, gait, or physics.

Implementation: [sensors.py](src/flybrain/sensors.py).

### Motor decoding

The decoder uses recorded rates from the descending output populations:

```text
forward = mean(DNp09 rates) - forward baseline
turn = mean(right DNa02 rates) - mean(left DNa02 rates)
```

The outputs then pass through:

- baseline subtraction;
- a 1 Hz deadband;
- configurable gains;
- clipping to [-1, 1];
- gait selection (`walk` when forward is sufficiently positive, otherwise `stand`).

Disconnecting the brain returns a neutral command with zero forward, zero turn, and `stand` gait.

Implementation: [adapters.py](src/flybrain/adapters.py).

### FlyGym body bridge

The body adapter uses:

- FlyGym 2.1;
- MuJoCo 3.9;
- `make_locomotion_fly`;
- `FlatGroundWorld`;
- FlyGym’s hybrid turning controller;
- FlyGym's official 0.1 ms MuJoCo physics timestep;
- real FlyGym raw bilateral vision;
- a non-colliding mocap threat sphere.

The controller receives only high-level `forward`, `turn`, and `stand/walk` signals. It is explicitly labelled a VNC/leg-pattern proxy and does not claim to model the VNC or individual leg-joint neural control.

Implementation: [body.py](src/flybrain/body.py).

### Region activity display

Each neuron’s activity is distributed across official neuropil entries using synapse weights. The dashboard labels this as a synapse-weighted activity proxy.

It is not calcium imaging and should not be interpreted as measured physiological fluorescence.

Implementation: [activity.py](src/flybrain/activity.py).

### Recording

Reduced runs record:

- every reduced-circuit spike;
- sensory telemetry;
- motor commands;
- body position, heading, speed, and controller label;
- neuropil proxy activity;
- environment changes;
- seeds;
- calibration;
- dataset and circuit hashes;
- source commits;
- backend and capability report;
- performance and memory data.

Data is written in bounded Parquet chunks every five seconds or when the in-memory buffer reaches 50,000 rows. Recording errors terminate the run rather than silently dropping scientific data.

#### Asynchronous recording and backpressure contract

Parquet encoding and disk writes may run on one recorder-owned writer thread, but asynchronous operation must not weaken data integrity. The recorder therefore follows this fixed policy:

- The simulation thread remains the sole producer. At five simulated seconds or 50,000 buffered rows, it atomically rotates the active buffers into an immutable batch.
- The writer has a bounded queue with capacity for exactly one waiting batch. At most one additional batch may be in the writer itself; the active producer buffer remains capped by the same rotation threshold. Memory cannot grow through an unbounded recording queue.
- If the waiting slot is occupied, the simulation thread blocks until the writer catches up. Backpressure reduces the reported real-time ratio; it never drops, overwrites, coalesces, or silently samples scientific rows.
- While blocked, the producer repeatedly checks writer health. A Parquet conversion, write, or verification failure terminates recording with `RecordingError`; the run is marked as an error rather than claiming zero loss.
- `writer_backlog` counts active, queued, and currently-writing rows so the dashboard and memory guard see real outstanding work.
- `finish()` rotates the final partial batch, waits for every accepted batch, stops and joins the writer, checks its error state, and only then creates `summary.csv` and the final manifest. A successful manifest therefore means all accepted rows are durably represented in verified Parquet parts.
- Part numbers and `produced_files` are updated only by the single writer, preserving deterministic ordering. IPC remains unchanged and is not involved in this queue.

Each run also receives a CSV summary and `run-manifest.json`.

Implementation: [recording.py](src/flybrain/recording.py).

## 3. Runtime architecture

### Web process

FastAPI serves the local dashboard and exposes:

- `GET /api/capabilities`
- `POST /api/runs`
- `PATCH /api/runs/{id}/environment`
- `POST /api/runs/{id}/pause`
- `POST /api/runs/{id}/resume`
- `POST /api/runs/{id}/stop`
- `GET /api/runs/{id}`
- `POST /api/offline-jobs`
- `GET /api/offline-jobs/{id}`
- `WS /ws/runs/{id}`

The server only accepts loopback clients (`127.0.0.1`, `::1`, and the local test client).

Implementation: [api.py](src/flybrain/api.py).

### Live worker

The live worker is a separate multiprocessing process. It:

1. Loads the selected circuit.
2. Validates that all evidence seeds are present.
3. Builds the persistent Brian2 network.
4. Builds the FlyGym body.
5. Creates the environment, sensor, encoder, decoder, and recorder.
6. Enters 50 ms control windows.
7. Captures camera pixels.
8. Extracts sensory features.
9. Advances the brain.
10. Decodes DNp09/DNa02 activity.
11. Advances MuJoCo.
12. Records and publishes telemetry.

Only one live or offline brain worker may be active at a time.

### Offline worker

The offline worker uses the pinned Shiu whole-brain model and the complete v783 completeness/connectivity files. In the current workspace, the completeness file contains 138,639 neuron rows.

Allowed presets are 5, 10, 25, and 50 ms. The offline worker is never connected to MuJoCo movement.

It produces:

- `selected-neuron-spikes.parquet`;
- `region-summary.parquet`;
- `offline-manifest.json`.

## 4. Capability and safety gates

The capability report checks:

- FAFB snapshot;
- Brian2 availability;
- Cython compiler and `io.h` availability;
- FlyGym/MuJoCo availability;
- installed and available memory;
- free storage;
- verified sensory populations;
- benchmark results;
- selected circuit.

Memory policy:

- 10 GB combined-process soft limit;
- 12 GB hard stop;
- one brain worker at a time.

Live mode is enabled only when a candidate has:

- a measured duration of at least 300 seconds;
- real-time ratio at least 1.0;
- peak memory below 10 GB;
- zero lost records;
- descending output spikes.

If no candidate qualifies, the server rejects live-run creation with a conflict response and the dashboard disables Start.

Implementation: [capabilities.py](src/flybrain/capabilities.py) and [runtime.py](src/flybrain/runtime.py).

## 5. Benchmark results

The finalized complete-loop preflight used:

- real bilateral FlyGym camera frames;
- MuJoCo body physics;
- persistent Brian2 NumPy backend (the backend used for this original report);
- 50 ms control windows;
- recording enabled.

Results:

| Circuit | Real-time ratio | Peak memory | Lost records | Result |
|---|---:|---:|---:|---|
| 500 | 0.174× | 0.816 GB | 0 | rejected |
| 1,000 | 0.162× | 0.902 GB | 0 | rejected |
| 2,000 | 0.155× | 0.929 GB | 0 | rejected |
| 5,000 | 0.124× | 1.000 GB | 0 | rejected |

At 0.174×, one simulated second takes approximately 5.7 real seconds. A 50 ms simulated control window takes approximately 287 ms of wall-clock time.

The benchmark script skips the five-minute soak when the preflight is already below real time. This is why the current report contains one-second preflight measurements with a recorded reason that the five-minute soak was skipped.

Report: [benchmarks.json](config/benchmarks.json).

### Incremental component profile

An additional cumulative 120-window profile was run after the full-loop benchmark. It uses a spawned worker and a bounded telemetry queue drained by its parent, so it includes the local multiprocessing/serialization boundary. Every later stage retains the earlier components:

| Cumulative stage | Mean time per 50 ms window | Standard deviation | Marginal mean cost | Peak combined memory |
|---|---:|---:|---:|---:|
| Brain only | 156.0 ms | 8.0 ms | baseline | 0.210 GB |
| Brain + real FlyGym camera/features | 277.8 ms | 46.4 ms | +121.8 ms | 0.865 GB |
| Brain + camera + MuJoCo physics | 381.1 ms | 17.2 ms | +103.3 ms | 0.864 GB |
| Full loop, including recording | 399.6 ms | 49.0 ms | +18.5 ms | 0.919 GB |

The direct measured component means help explain the interaction:

- Brian2: 147.3 ms in the brain-only stage and 201.4 ms in the full stage;
- real camera capture plus feature reduction: 57.9 ms in the full stage;
- MuJoCo step: 127.9 ms in the full stage;
- telemetry publication: 1.8 ms on average, at 10 simulated FPS;
- recording: typically 0.16 ms per window, but one five-second Parquet flush took 428.4 ms and created the large recording variance.

All 60 scheduled telemetry messages were received by the parent in every stage. Camera-plus-brain timing had the highest non-recording variance, so camera/rendering and the brain path have meaningful scheduling interaction rather than a single constant cost.

This diagnostic profile is intentionally more conservative than the historical eligibility benchmark: it includes spawned-worker IPC and runs a fixed 10 simulated FPS telemetry schedule. `benchmarks.json` is retained for provenance, but its 0.5 ms physics results cannot qualify live mode; qualification must be regenerated under the validated production settings.

Report: [incremental_profile.json](config/incremental_profile.json). Script: [profile_incremental_loop.py](scripts/profile_incremental_loop.py).

### Optimization and physical-validity audit

The original reports above remain useful historical timing baselines, but their 0.5 ms physics setting is not accepted for future qualification.

#### Camera and feature extraction

The original camera reducer converted both full 512×450 RGB eye frames to floating point before selecting the 24×32 feature grid. Selecting the grid first is pixel-exact and changed the reduction microbenchmark from 12.475 ms to 0.093 ms per bilateral frame, a 134.8× substep speedup and 12.382 ms saved per control window.

Native FlyGym rendering remains in production. A sparse fisheye implementation reproduced all four sensory traces exactly but was slower (63.6 ms versus 59.0 ms). Reduced raw-render resolutions saved little and changed the motion trace; 384×336 produced up to 0.187 absolute motion error. Those paths are retained only behind explicit experimental APIs and cannot be selected accidentally.

Report: [vision_benchmark.json](config/vision_benchmark.json). Script: [benchmark_vision.py](scripts/benchmark_vision.py).

#### Physics timestep validation

FlyGym's pinned `mujoco_globals.yaml` and official complex-terrain tests use a 0.1 ms physics timestep. The project's deterministic 1.5-second validation compared 0.25, 0.5, 0.75, 1, and 2 ms against that reference using thorax/tarsus trajectories, joint angles and velocities, six-leg ground-contact duty cycles, tripod alternation, forward progress, contact penetration, and finite-state checks.

No relaxed timestep passed every gate. The previous 0.5 ms setting remained finite but produced roughly 4 mm thorax/tarsus trajectory RMSE, 0.198 mm contact penetration, and 189 rad/s maximum joint velocity. At 0.75 and 1 ms the thorax crossed the ground plane. At 2 ms the simulation reported instability, approximately 56 mm penetration, and roughly 378,000 rad/s maximum joint velocity. Production therefore uses FlyGym's 0.1 ms reference; larger values require an explicit experimental flag and never participate in qualification.

Report: [physics_timestep_benchmark.json](config/physics_timestep_benchmark.json). Script: [benchmark_physics_timestep.py](scripts/benchmark_physics_timestep.py).

#### Asynchronous Parquet result

A six-simulated-second spawned full-loop profile exercised the real five-second rotation. Recorder calls averaged 0.150 ms and peaked at 0.341 ms, compared with the earlier 428.4 ms synchronous flush spike. Final draining took 59.7 ms, peak combined memory was 0.923 GB, every scheduled telemetry message arrived, and the lossless recorder tests passed. The validated 0.1 ms physics step now dominates at 494.5 ms per 50 ms control window; this is slower but physically defensible.

A fresh one-second 500-neuron preflight with Cython, native vision, validated 0.1 ms physics, and asynchronous recording achieved 0.0692× real time, used 0.816 GB peak memory, recorded descending spikes, and lost zero records. It failed the real-time gate, so no five-minute soak was attempted.

Report: [incremental_profile_optimized.json](config/incremental_profile_optimized.json).

## 6. Neural causality verification

The paired causality script runs deterministic conditions with the same seed and compares a baseline against:

- visual threat drive;
- attractive odor drive;
- warming drive;
- cooling drive.

The report confirms that each verified sensory condition changes descending output spike counts through retained circuit paths. This verifies model connectivity and stimulation propagation. It does not prove measured biological behavior.

Report: [causality_report.json](config/causality_report.json).

## 7. Verification performed

The following checks have passed:

```text
13 automated tests passed
all five dataset artifacts passed SHA-256 verification
contract smoke test passed
persistent Brian2 determinism/propagation test passed
real FlyGym compound-eye capture returned bilateral RGB frames
real MuJoCo body initialization and stepping passed
real offline 5 ms API job completed
JavaScript syntax check passed
PowerShell setup/launcher syntax checks passed
```

The test suite has one non-failing Starlette/httpx deprecation warning.

## 8. Exact environment

The verified environment is recorded in [runtime_manifest.json](config/runtime_manifest.json).

Primary versions:

| Component | Version |
|---|---|
| Python | 3.14.6 |
| Brian2 | 2.10.1 |
| FlyGym | 2.1.0 |
| FlyGym source commit | `38c8ec61034cd59bc5ba0de20688d4a3c0000d60` |
| Shiu model source commit | `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960` |
| MuJoCo | 3.9.0 |
| NumPy | 2.5.2 |
| Pandas | 2.3.3 |
| PyArrow | 22.0.0 |
| FastAPI | 0.141.1 |
| Uvicorn | 0.52.4 |
| WebSockets | 16.1.1 |

The exact package environment is in [requirements-lock.txt](requirements-lock.txt).

## 9. Main files

| File | Purpose |
|---|---|
| `config/dataset_manifest.json` | FAFB data paths, hashes, and source metadata |
| `config/runtime_manifest.json` | Python, package, memory, and CPU policy |
| `config/populations.json` | evidence-controlled neuron registry |
| `config/circuits/*.json.gz` | reduced circuit definitions |
| `config/benchmarks.json` | measured candidate performance |
| `config/causality_report.json` | paired sensory propagation verification |
| `config/incremental_profile.json` | cumulative brain/camera/physics/recording profile |
| `config/incremental_profile_optimized.json` | validated 0.1 ms full-loop and asynchronous-writer profile |
| `config/vision_benchmark.json` | native/reduced/sparse vision fidelity and feature-cost audit |
| `config/physics_timestep_benchmark.json` | gait/contact timestep validation against FlyGym's 0.1 ms reference |
| `src/flybrain/contracts.py` | typed data contracts |
| `src/flybrain/evidence.py` | registry validation |
| `src/flybrain/circuit.py` | circuit loading and validation |
| `src/flybrain/brain.py` | persistent Brian2 reduced brain |
| `src/flybrain/sensors.py` | environment and visual/odor/temperature sensing |
| `src/flybrain/adapters.py` | sensory encoding and motor decoding |
| `src/flybrain/body.py` | FlyGym/MuJoCo bridge |
| `src/flybrain/runtime.py` | live/offline workers and lifecycle |
| `src/flybrain/recording.py` | Parquet recorder and manifests |
| `src/flybrain/api.py` | local-only FastAPI API |
| `src/flybrain/static/` | bundled dashboard |
| `scripts/bootstrap.ps1` | pinned data/source bootstrap |
| `scripts/setup-python.ps1` | exact Python environment setup |
| `scripts/start.ps1` | local server launcher |
| `scripts/benchmark_circuits.py` | candidate benchmark |
| `scripts/profile_incremental_loop.py` | strict cumulative component profiler |
| `scripts/benchmark_vision.py` | camera fidelity and feature reduction benchmark |
| `scripts/benchmark_physics_timestep.py` | physics stability and gait/contact benchmark |
| `scripts/verify_neural_causality.py` | sensory propagation test |
| `scripts/verify_setup.py` | data hash verification |
| `tests/` | automated tests |

## 10. How to run it

From PowerShell:

```powershell
.\\scripts\\start.ps1
```

Open:

```text
http://127.0.0.1:8000
```

To run checks:

```powershell
.\\.venv\\Scripts\\python.exe -m pytest
.\\.venv\\Scripts\\python.exe scripts\\verify_setup.py
.\\.venv\\Scripts\\python.exe scripts\\run_smoke.py
.\\.venv\\Scripts\\python.exe scripts\\verify_neural_causality.py
```

To rebuild the registry and circuits from the pinned downloaded data:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\build_population_registry.py
.\\.venv\\Scripts\\python.exe scripts\\build_circuits.py
```

To run the candidate preflight:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\benchmark_circuits.py --duration 1
```

The five-minute qualification command is:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\benchmark_circuits.py --duration 300
```

It should only be run when the machine is connected to power and a preflight is plausibly near real time.

## 11. Scientific claims and limits

Supported claim:

> A reduced FAFB-v783-derived spiking circuit can be wired to high-level walking initiation and steering through an explicit VNC/leg-pattern proxy, subject to the measured live-performance gate.

The current build has verified sensory-to-descending propagation in the model, but no candidate has passed the live real-time gate on this laptop.

No Vercel, Kaggle, or other remote deployment was performed. All implementation checks and benchmarks described here were run locally.

Not claimed:

- complete biological brain simulation in real time;
- full VNC simulation;
- individual leg-joint neural control;
- measured calcium activity;
- autonomous target seeking;
- learning or plasticity;
- flight;
- feeding or grooming;
- biological validation from the software benchmark alone.

## 12. Why these engineering choices were made

### Local-only first

The dataset and worker are large and stateful. Keeping the first implementation local makes data access, process ownership, recording, and failure behavior inspectable.

### Evidence-controlled populations

The decoder must not use arbitrary neuron IDs. Every sensory and descending ID is checked against the pinned snapshot, official side annotations, and the registry.

### Reduced candidates before full embodiment

The full model is valuable for offline neural experiments but too expensive to assume live. The reduced candidates preserve all seed populations and connectome paths while making benchmark testing possible.

### No scripted movement fallback

If the brain cannot produce a qualified real-time loop, the correct scientific result is “live unavailable,” not a body that secretly moves from a scripted policy.

### Separate offline worker

The complete brain must not compete with the live worker for memory. The runtime enforces one active brain worker and applies memory limits to both modes.

### Static browser dashboard

The dashboard uses bundled HTML, CSS, and JavaScript rather than a frontend build system. This keeps the installation small and makes the local app easier to reproduce.

## 13. Known gaps and next upgrades

1. Continue profiling Brian2 Cython against NumPy at each candidate size, and evaluate standalone C++ mode if runtime Cython overhead remains significant.
2. Add a compiled sparse/event-driven neural backend.
3. Add an explicit GPU backend only after profiling identifies neural computation as the dominant bottleneck.
4. Add curated on-demand SWC anatomy for at most 20 selected neurons.
5. Add a real remote-worker deployment path for a persistent VM; Vercel is suitable for the static dashboard but not the current long-running WebSocket worker.
6. Re-run the full five-minute benchmark only after a substantial performance improvement.

## 14. Source references

- [FlyWire Codex FAQ](https://codex.flywire.ai/faq)
- [FlyWire annotation repository](https://github.com/flyconnectome/flywire_annotations)
- [LC4 looming study](https://doi.org/10.1016/j.neuron.2017.05.036)
- [DNp09 forward-walking study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9435592/)
- [DNa02 steering study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12279373/)
- [FlyGym pinned MuJoCo globals (0.1 ms timestep)](https://github.com/NeLy-EPFL/flygym/blob/38c8ec61034cd59bc5ba0de20688d4a3c0000d60/src/flygym/assets/model/neuromechfly/mujoco_globals.yaml)
- [FlyGym maintainers' faithful low-timestep policy](https://github.com/NeLy-EPFL/flygym/issues/277)
- [DM1/Or42b vinegar attraction study](https://pmc.ncbi.nlm.nih.gov/articles/PMC2702439/)
- [VP2/VP3 thermosensation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443704/)
- [Shiu Drosophila brain model](https://github.com/philshiu/Drosophila_brain_model)
- [FlyGym](https://github.com/NeLy-EPFL/flygym)
