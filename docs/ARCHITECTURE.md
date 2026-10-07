# Architecture

## System boundary

This is a single-user local instrument, not a hosted multi-user service. A FastAPI process serves the dashboard and owns lifecycle state. A live or offline brain experiment runs in a separate spawned process so a Brian2/FlyGym failure cannot corrupt the web process. Persistent scientific output is written to the configured data root as Parquet, CSV, and JSON files.

```mermaid
flowchart LR
    Browser[Browser dashboard\nstatic HTML/CSS/JS] -->|HTTP + WebSocket\nloopback only| API[FastAPI / Uvicorn]
    API --> Caps[Capability report\nbenchmarks + toolchain + memory]
    API --> Live[Spawned live worker]
    API --> Offline[Durable offline job manager]
    Live --> Body[FlyGym + MuJoCo\nbody, cameras, physics]
    Body --> Features[Normalized sensory frame]
    Features --> Encode[SensoryEncoder]
    Encode --> Brian[Persistent Brian2\nreduced circuit]
    Brian --> Decode[DNp09/DNa02 decoder]
    Decode --> Body
    Live --> Record[Bounded RunRecorder]
    Record --> Files[(Data-root run folder\nParquet + manifests)]
    Offline --> LocalFull[Historical complete-v783\nBrian2 NumPy smoke]
    Offline --> Remote[Submit once / resume polling\nKaggle or persistent GPU]
    Remote --> GeNN[Complete double-precision PyGeNN\n138,639 neurons]
    GeNN --> RealLoop[Real camera + encoder + decoder\nFlyGym/MuJoCo at 0.1 ms]
    RealLoop --> Validate[Identity, hashes, counters,\nphysics and causality gates]
    Validate --> Replay[Indexed 50 ms replay frames]
    LocalFull --> Files
    Replay --> Files
    Full --> Files
```

## Components

### Static dashboard

`src/flybrain/static/index.html` defines the UI, `styles.css` defines presentation, and `app.js` calls the API and renders telemetry. There is no React, Node package, bundler, or client-side database. The browser polls capabilities once, starts a run through HTTP, receives snapshots through `/ws/runs/{id}`, and sends pause/resume/stop/environment commands through HTTP.

### API process

`src/flybrain/api.py` creates the FastAPI application, mounts the static directory, enforces the loopback allow-list, validates JSON with Pydantic models, and delegates work to `RunManager` and `OfflineJobManager`. Reduced live state is process-local. Offline job state is durable in `job-manifest.json`: completed/error jobs are reconstructed after restart, identified remote submissions resume polling without resubmission, and an uncertain submission transition becomes `blocked`.

### Live worker

`simulation_worker` in `runtime.py` loads the dataset manifest, evidence registry, selected compressed circuit, encoder, decoder, Brian2 network, FlyGym body, environment, eye sensor, and recorder. Each control window performs this sequence:

```mermaid
sequenceDiagram
    participant W as Live worker
    participant B as FlyGym/MuJoCo
    participant S as Sensor/encoder
    participant N as Brian2
    participant D as Decoder
    participant R as Recorder
    W->>B: Place threat and capture bilateral RGB
    B-->>S: Camera pixels + body telemetry
    S->>S: Reduce pixels, sample odor, derive temperature drives
    S->>N: Evidence-population rates
    N-->>D: Spike events and selected output rates
    D->>B: Forward, turn, stand/walk command
    B->>B: 500 physics steps for a 50 ms window at 0.1 ms
    W->>R: Telemetry, spikes, regions, events
    R-->>W: Bounded backpressure or writer error
    W-->>W: Publish latest telemetry snapshot
```

The worker advances the environment clock only after the brain and body step. It checks combined parent/worker RSS after every window and terminates at the configured soft/hard memory limits. The output queue is “latest value” oriented: if the dashboard consumer is slow, an old status/telemetry message can be replaced, while scientific recording remains lossless.

### Offline workers

The historical local worker remains a neural-only 5/10/25/50 ms Brian2 NumPy smoke. Remote jobs use a canonical request manifest and one of two transports: Kaggle PyGeNN or the authenticated persistent GPU service. Submission occurs once; only status/download transport is retried. Results are rejected until nonce, request/recurrence/data/model hashes, UTC interval, graph counts, Parquet schema, timestamps, spike counters, replay rows, and artifact hashes match.

`EmbodiedBatchRunner` is the shared production loop used by the persistent worker. It executes 500 neural and 500 physics steps per 50 ms window and records real camera hashes/references, environment, sensory state, integer-timestep spikes, DN rates, neuropil activity, motor commands, body state, physics diagnostics, and provenance. Test fakes are injectable only through the test constructor; `production_embodied_runner` always creates `FlyGymVNCProxy` and `CompoundEyeSensor`.

### External integrations

At runtime the local application integrates with Brian2, FlyGym, MuJoCo, NumPy/Pandas/PyArrow, the pinned Shiu source, and optionally Kaggle or an explicitly configured persistent HTTPS GPU runner. Remote credentials remain environment-only and are redacted from errors. No database, AI/LLM service, or user-account provider is used.

### Brain and circuit layer

`CircuitDefinition` loads reduced compressed JSON or the array-backed complete NPZ and validates snapshot, unique neuron IDs, edge arrays, ranges, and evidence-seed retention. `PersistentBrian2Brain` serves the reduced CPU path; `PersistentGeNNBrain` implements the same hashed float64 recurrence for CPU parity and CUDA production. The compact complete artifact stores the full graph plus sparse neuron-to-neuropil weights without expanding millions of Python objects.

### Sensor, adapter, and body layer

- `EnvironmentState` owns odor, temperature, threat trajectory, and elapsed time.
- `FlyGymVNCProxy` owns the MuJoCo model, FlyGym renderer, threat placement, hybrid turning controller, and body telemetry.
- `CompoundEyeSensor` converts bilateral RGB into a fixed 24×32-per-eye feature grid and computes luminance, change, motion, and looming proxies.
- `SensoryEncoder` maps only normalized features to evidence populations; source coordinates never cross the world-to-brain boundary.
- `DescendingDecoder` maps selected DNp09/DNa02 rates to clipped high-level motor commands.
- `RegionActivityAggregator` produces synapse-weighted neuropil activity for display.

## Authentication and authorization

There is no user account, token, session, or role system. The only access control is a server-side client-host check permitting `127.0.0.1`, `::1`, and `testclient`. This is a safety boundary for a local instrument, not authentication. Binding the server to a public interface or placing it behind a proxy requires adding real authentication and authorization first.

## Persistence and data ownership

The repository has no SQL/NoSQL database and no migrations. Dataset inputs, pinned source checkouts, generated circuits, benchmark reports, and run outputs are ordinary files. See [DATABASE.md](DATABASE.md) for the exact layout and retention implications.

## Important design decisions

- Loopback-only API and one active brain worker prevent accidental remote control and memory contention.
- Spawned workers isolate native simulation libraries and make IPC costs measurable.
- Bounded asynchronous Parquet writing preserves the “zero silently lost rows” guarantee by blocking the producer rather than dropping data.
- Live qualification is a data-driven capability gate, not a UI preference.
- The physics timestep is fixed at FlyGym's validated 0.1 ms reference for production; relaxed timesteps are explicitly experimental.
- Visualization labels approximations (neuropil proxy and VNC/leg-pattern proxy) instead of presenting them as measured neural or behavioral systems.
