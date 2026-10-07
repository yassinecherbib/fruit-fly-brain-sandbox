# API

The run request additionally accepts `runtime_policy` (`interactive_realtime`, the API default, or `scientific_unbounded`), `motor_timescale_s` (default 0.15), and `background_policy` (`exclude_outputs`, default, or `legacy_uniform`). Science policy requires `recording_policy: "required"` and a duration containing whole control windows, permits all four reduced circuits and `fafb-v783-complete`, and does not require a wall-clock speed gate. Interactive qualification must match the upgraded model identity; historical reports alone do not unlock it. Capability responses include `runtime_policies` with available circuits. See [embodied upgrade](EMBODIED_UPGRADE.md) for model limits and CLI controls. Invalid policy/recording/duration combinations return 409; invalid enum/range fields return 422.

The API is served by `flybrain.api:app` and is intended for the local dashboard and local experiment scripts. All HTTP requests must come from `127.0.0.1`, `::1`, or the test client. Other clients receive `403`. There is no authentication layer.

Interactive OpenAPI docs are available at `/api/docs` while the server is running.

## Common behavior

- JSON request bodies use Pydantic models with `extra="forbid"`; unknown fields result in FastAPI validation errors (`422`).
- Numeric bounds shown below are inclusive.
- Error bodies use FastAPI's normal `{"detail": ...}` shape, except WebSocket errors, which are sent as a snapshot message or a close reason.
- A run or offline job is asynchronous. A successful create request returns `202` with an ID and an initial state.

## UI and static assets

`GET /` returns `src/flybrain/static/index.html`. `/static/*` serves the bundled CSS and JavaScript assets. These routes are subject to the same loopback middleware as the API.

## Capabilities

### `GET /api/capabilities`

Returns the current `CapabilityReport`. No body and no authentication beyond loopback.

Important response fields:

```json
{
  "snapshot": "783",
  "neural_backends": {
    "numpy": {"available": true, "verified": true, "label": "NumPy — slow"},
    "cython": {"available": false, "verified": false, "label": "Cython — unavailable"},
    "cuda": {"available": false, "reason": "CPU-only laptop policy"}
  },
  "compiler": {"cython_compile_verified": false},
  "mujoco": {"available": true, "cpu_only": true},
  "memory": {"soft_limit_gb": 10, "hard_stop_gb": 12},
  "storage": {"runs_root": "D:/fruit-fly-data/runs", "free_gb": 42.0},
  "modalities": {},
  "selected_circuit": null,
  "benchmark_status": "no-qualified-circuit",
  "warnings": ["No circuit has passed the required five-minute full-loop benchmark; live mode is unavailable."]
}
```

The historical `selected_circuit` is derived from `config/benchmarks.json`; it is not selected by the browser. Current interactive admission additionally requires `config/embodied_upgrade_qualification.json` to match the upgraded code, graph, registry and requested settings, with a ≥300 s result, `realtime_ratio >= 1`, peak memory below 10 GB, zero lost records, finite physics, real cameras and descending output spikes. Use `runtime_policies` for current availability.

## Live runs

### `POST /api/runs`

Creates one spawned closed-loop worker for a reduced circuit, or the complete FAFB graph under science policy. Returns `202`:

```json
{"run_id":"20260820T030000Z-a1b2c3d4","state":"initializing"}
```

Request body:

| Field | Type/default | Validation and meaning |
| --- | --- | --- |
| `mode` | string, `live-reduced` | Only `live-reduced` is accepted. |
| `duration_s` | number, `60` | `0.05` to `86400`; science requires whole control windows. |
| `seed` | integer, `0` | Non-negative Brian2 seed. |
| `circuit_version` | string, `fafb-v783-500` | Science accepts available reduced circuits or `fafb-v783-complete`; interactive requires matching upgraded qualification. |
| `backend` | `cython` or `numpy`, `cython` | Cython requires verified MSVC/SDK; NumPy is the fallback. |
| `control_window_ms` | number, `50` | `1` to `1000`; body/brain orchestration interval. |
| `display_fps` | number, `10` | `1` to `20`; telemetry display target, not physics frequency. |
| `recording_policy` | `required` | `required`, `summary`, or `off`; the dashboard always sends `required`. |
| `stimulus` | object | See below. |
| `background_rate_hz` | number, `2` | `0` to `1000`. |
| `lesions` | integer array, `[]` | IDs must belong to the selected circuit. |
| `brain_output_connected` | boolean, `true` | False forces neutral motor output. |
| `runtime_policy` | string, `interactive_realtime` | `interactive_realtime` or `scientific_unbounded`. |
| `motor_timescale_s` | number, `0.15` | `0.001` to `10`; population filter time constant. |
| `background_policy` | string, `exclude_outputs` | `exclude_outputs` or historical `legacy_uniform`. |

`stimulus` fields are `odor_type` (string), `odor_x_mm`, `odor_y_mm`, `odor_radius_mm` (`0.1..1000`), `odor_intensity` (`0..1`), `odor_diffusion` (`0.01..10`), `odor_decay` (`0..1`), `threat_size_deg` (`0.1..170`), `threat_speed_mm_s` (`0..1000`), `threat_trajectory` (`crossing`, `approach`, or `orbit`), and `temperature_c` (`5..45`).

Responses:

- `202` accepted.
- `409` if another worker is active, no circuit has passed the gate, or the requested circuit is not the selected one.
- `422` for invalid JSON or values.
- `403` for a non-loopback client.

### `GET /api/runs/{run_id}`

Returns the in-memory lifecycle snapshot:

```json
{
  "run_id":"...",
  "state":"running",
  "latest": {"run_id":"...","state":"running","time_s":0.05,"sensory":{},"brain":{},"motor":{},"body":{},"environment":{},"simulation_speed":0.2,"render_fps":10,"memory_mb":850,"writer_backlog":0,"events":[]},
  "final": null
}
```

`state` is `initializing`, `running`, `paused`, `stopping`, `completed`, `stopped`, or `error`. The `latest` object is a serialized `TelemetryFrame`. A final object includes performance and, on success, `run_dir`; an error includes `message` and may include a worker traceback. The manager does not reconstruct old runs from disk after a server restart.

- `200` found.
- `404` unknown in-memory run ID.

### `POST /api/runs/{run_id}/pause`
### `POST /api/runs/{run_id}/resume`
### `POST /api/runs/{run_id}/stop`

Send an empty JSON object (the server ignores body fields) to queue a lifecycle command. Returns:

```json
{"run_id":"...","state":"running","accepted":"pause"}
```

`404` means the run handle is unknown; command queue saturation or an invalid lifecycle state is reported as `409`.

### `PATCH /api/runs/{run_id}/environment`

Queues a live environment patch. At least one field is required. Allowed fields are `odor_type`, `odor_x_mm`, `odor_y_mm`, `odor_radius_mm`, `odor_intensity`, `odor_diffusion`, `odor_decay`, `threat_size_deg`, `threat_speed_mm_s`, `threat_trajectory`, and `temperature_c`, with the same bounds as `stimulus`. The worker records a before/after `environment_change` event.

Structural fields cannot be changed mid-run. The command queue is bounded, so a full queue returns `409`; an unknown run returns `404`.

## Offline complete-brain jobs

### `POST /api/offline-jobs`

Queues a durable offline job. Existing callers may omit `backend`, `mode`, and
duration; that remains the 5 ms local Brian2 neural job:

```json
{"duration_ms":5,"seed":7}
```

Remote backends are `kaggle_genn` and `persistent_genn`; their duration is
exactly 10, 60, or 300 seconds. `mode` is `neural` or `embodied`.
Kaggle embodied jobs are rejected until that target can execute the real body;
the persistent target is the implemented embodied fallback. `stimulus` holds
the initial environment and `stimulus_events` is an ordered array of
`{"time_s": number, "patch": object}` changes within the duration.
`duration_ms` is local-Brian2-only and exactly 5, 10, 25, or 50.

```json
{
  "backend": "persistent_genn",
  "mode": "embodied",
  "duration_s": 60,
  "seed": 7,
  "stimulus": {"temperature_c": 25, "odor_intensity": 0.7},
  "stimulus_events": [
    {"time_s": 10, "patch": {"temperature_c": 29}},
    {"time_s": 30, "patch": {"threat_speed_mm_s": 12}}
  ]
}
```

Returns `202`:

```json
{"job_id":"offline-20260820T030000Z-a1b2c3d4","state":"queued","backend":"persistent_genn","mode":"embodied","manifest_id":"..."}
```

Only one live or offline brain worker may be active. `409` covers concurrency or a semantically incompatible backend/mode/duration; Pydantic shape/bound errors return `422`.

### `GET /api/offline-jobs/{job_id}`

Returns:

```json
{"job_id":"...","state":"running","execution_stage":"production_closed_loop","progress":{"kind":"determinate","simulated_s":12.5,"target_s":60}}
```

States are `queued`, `submitting`, `starting`, `running`, `downloading`, `validating`, `completed`, `error`, or `blocked`. Progress is measured simulated time where the worker exposes it; poll-attempt counts are never presented as scientific progress. Output is accepted only after identity, recurrence/data/model/artifact hashes, UTC interval, graph/schema/timestep/counter checks, and—when embodied—real camera/body, physics, gait, motor-causality, neutral-disconnect, replay-spike, and memory gates. Unknown IDs return `404`.

`GET /api/offline-jobs` lists all durable jobs reconstructed from run directories.

### `GET /api/offline-jobs/{job_id}/frames?cursor=<row>&limit=<1..500>`

Returns indexed 50 ms control-window frames with `cursor`, `next_cursor`,
`total_frames`, and `complete`. `limit` is 1..500; optional `seek_s` seeks by
simulated time. Each frame carries manifest/mode/stage/seed identity,
environment, sensory values, losslessly serialized integer-timestep/FlyWire-ID
spikes, DN rates, neuropil activity, motor/body state, and an optional validated
camera reference. Replay is unavailable (`409`) until local validation passes;
it is recorded replay, never a live remote stream.

## Live telemetry WebSocket

### `WS /ws/runs/{run_id}`

The server accepts only loopback clients, then sends a snapshot approximately every 50 ms by polling the same in-memory run handle used by `GET`. Each message is JSON with the same shape as `GET /api/runs/{run_id}`. The connection ends after `completed`, `stopped`, or `error`. An unknown run receives an error message and closes with policy code `1008`; a non-loopback client is closed with `1008` before acceptance.
