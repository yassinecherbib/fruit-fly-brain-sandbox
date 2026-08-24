# Deployment and operations

## Supported deployment

The supported deployment is a Windows local process:

```powershell
.\scripts\start.ps1
```

It launches Uvicorn on `127.0.0.1` and serves the bundled dashboard plus API. The server is not packaged as a container, does not use a managed database, and has no cloud deployment manifest. Run data stays on the configured local data root.

## Why this is not a normal Vercel deployment

The application depends on long-lived native processes, Brian2 code generation, MuJoCo/FlyGym, local filesystem storage, and a spawned worker. A static/serverless host can serve the dashboard but cannot provide the same persistent native simulation worker or data-root semantics. Hosting the UI separately would require a new authenticated service boundary and a durable job/volume design; it would not by itself make the CPU simulation faster.

## Free-compute/offline workflow

The repository includes a generated Kaggle notebook and probe for measuring the complete v783 graph under free GPU/session limits. The gate passed on a free P100: the verified 138,639-neuron/15,091,983-edge graph sustained `3.1346x` real time without recording and `1.9050x` with lossless spike recording in the ten-second trials. This authorizes an exact-recurrence GPU prototype, but the probe remains a neural-only upstream Euler measurement rather than an accepted live or embodied backend. See [FREE_COMPUTE_FEASIBILITY.md](../FREE_COMPUTE_FEASIBILITY.md) and [`config/kaggle_full_graph_feasibility.json`](../config/kaggle_full_graph_feasibility.json).

## Startup and shutdown

- The API starts with no worker loaded.
- `POST /api/runs` or `POST /api/offline-jobs` starts a spawned worker.
- Only one brain worker may run at once.
- Stop requests are cooperative; the worker drains the recorder before writing its final manifest.
- If a worker crashes, the manager exposes `error`; inspect its run manifest and logs/traceback. A server restart loses in-memory handles but not completed files.

## Security posture

The loopback middleware is the only authorization control. There is no TLS, login, CSRF token, audit service, or rate limiter. Keep the server bound to loopback. Do not use port forwarding, reverse-proxy exposure, or `--host 0.0.0.0` without first implementing authentication, authorization, request limits, and a threat model.

## Monitoring and diagnostics

The dashboard exposes current simulation speed, display FPS, memory, recorder backlog, body pose, sensory features, output rates, and recent events. Run manifests include backend, hashes, source commits, calibration, performance, warnings, and produced files. There is no remote metrics or log aggregation integration; Uvicorn access logs are disabled by the launcher.

## Backups and cleanup

Treat the data root as experiment data. Back up completed run directories and their manifests together. There is no automatic cleanup, retention, or database backup process. Remove only explicitly selected old run directories after confirming the manifest and derived analysis have been preserved.
