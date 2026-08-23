# Architecture

## System boundary

This is a single-user local instrument, not a hosted multi-user service. A FastAPI process serves the dashboard and owns lifecycle state. A live or offline brain experiment runs in a separate spawned process so a Brian2/FlyGym failure cannot corrupt the web process. Persistent scientific output is written to the configured data root as Parquet, CSV, and JSON files.

```mermaid
flowchart LR
    Browser[Browser dashboard\nstatic HTML/CSS/JS] -->|HTTP + WebSocket\nloopback only| API[FastAPI / Uvicorn]
    API --> Caps[Capability report\nbenchmarks + toolchain + memory]
    API --> Live[Spawned live worker]
    API --> Offline[Spawned offline worker]
    Live --> Body[FlyGym + MuJoCo\nbody, cameras, physics]
    Body --> Features[Normalized sensory frame]
    Features --> Encode[SensoryEncoder]
    Encode --> Brian[Persistent Brian2\nreduced circuit]
    Brian --> Decode[DNp09/DNa02 decoder]
    Decode --> Body
    Live --> Record[Bounded RunRecorder]
    Record --> Files[(Data-root run folder\nParquet + manifests)]
    Offline --> Full[Shiu complete-v783 model\nBrian2 NumPy]
    Full --> Files
```

## Components

### Static dashboard

`src/flybrain/static/index.html` defines the UI, `styles.css` defines presentation, and `app.js` calls the API and renders telemetry. There is no React, Node package, bundler, or client-side database. The browser polls capabilities once, starts a run through HTTP, receives snapshots through `/ws/runs/{id}`, and sends pause/resume/stop/environment commands through HTTP.

### API process

`src/flybrain/api.py` creates the FastAPI application, mounts the static directory, enforces the loopback allow-list, validates JSON with Pydantic models, and delegates work to `RunManager` and `OfflineJobManager`. State is process memory only; restarting the server forgets active handles, although completed run files remain on disk.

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

### Offline worker

The offline worker imports the pinned `vendor/Drosophila_brain_model` source, reads the complete v783 completeness and connectivity files, forces Brian2's NumPy code generator, stimulates the first FlyWire ID in the completeness file, and runs one of the four permitted durations (5, 10, 25, or 50 ms). It filters the produced spikes to the evidence registry, computes a region summary using the reduced circuit's region weights, removes the raw upstream file, and writes an offline manifest. It never instantiates MuJoCo and cannot produce body movement.

### External integrations

At runtime the application integrates with the locally installed Brian2, FlyGym, MuJoCo, NumPy/Pandas/PyArrow, and the pinned Shiu model source. It does not call a hosted API, database, authentication provider, or AI/LLM service. Internet access is needed during bootstrap to download public/pinned data and source artifacts; normal dashboard operation reads the local data root.

### Brain and circuit layer

`CircuitDefinition` loads a compressed JSON circuit and validates snapshot, unique neuron IDs, edge array lengths, index ranges, and evidence-seed retention. `PersistentBrian2Brain` constructs one Brian2 network and advances it repeatedly. The network contains LIF neurons, signed weighted recurrent synapses, sensory Poisson sources, a background Poisson input, and a spike monitor. Cython requires a working MSVC/Windows SDK environment; NumPy is the portable CPU fallback.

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
