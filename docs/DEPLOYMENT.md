# Deployment and operations

## Supported deployment

The dashboard/API is a Windows local process:

```powershell
.\scripts\start.ps1
```

It launches Uvicorn on `127.0.0.1` and serves the bundled dashboard plus API. Complete embodied compute runs either through the generated Kaggle batch or the containerized persistent NVIDIA worker. Run/job state remains file-backed; no managed database is required.

## Why this is not a normal Vercel deployment

The application depends on long-lived native processes, Brian2 code generation, MuJoCo/FlyGym, local filesystem storage, and a spawned worker. A static/serverless host can serve the dashboard but cannot provide the same persistent native simulation worker or data-root semantics. Hosting the UI separately would require a new authenticated service boundary and a durable job/volume design; it would not by itself make the CPU simulation faster.

## Kaggle batch target

The generated exact-recurrence notebook consumes the canonical 10/60/300-second request, records submission identity, runs baseline/150 Hz/lossless/decode measurements, and emits strict proof/report/Parquet artifacts. The earlier P100 feasibility result (`3.1346×` without recording; `1.9050×` with recording over ten seconds) is performance evidence only. Kaggle stays product-locked until `config/kaggle_exact_qualification.json` matches the running recurrence.

## Persistent NVIDIA embodied target

`deploy/persistent-runner/Dockerfile` and `compose.yaml` package the same production batch runner behind a single-worker authenticated FastAPI service. The host must provide NVIDIA Container Toolkit, CUDA-compatible hardware with at least 16 GiB VRAM, EGL, a persistent jobs volume, and the complete circuit mounted read-only.

```powershell
$env:FLYBRAIN_RUNNER_TOKEN = '<long random value>'
$env:FLYBRAIN_COMPLETE_CIRCUIT = 'D:\fruit-fly-data\flywire\FAFB_v783\model-ready\circuit_complete_v783.npz'
docker compose -f deploy\persistent-runner\compose.yaml up --build
```

Configure the local client with `FLYBRAIN_PERSISTENT_RUNNER_URL=https://...` and `FLYBRAIN_PERSISTENT_RUNNER_TOKEN`. TLS must terminate before the worker; the client rejects non-HTTPS URLs. The service enforces request-hash idempotency and one active GPU job. After a service restart, an unidentified active child becomes `blocked` rather than being submitted twice.

## Startup and shutdown

- The API starts with no worker loaded.
- `POST /api/runs` or `POST /api/offline-jobs` starts a spawned worker.
- Only one brain worker may run at once.
- Stop requests are cooperative; the worker drains the recorder before writing its final manifest.
- If a worker crashes, the manager exposes `error`; inspect its manifest and redacted log tail. Offline jobs are reconstructed after API restart; identified remote submissions resume polling, while uncertain submissions become `blocked`.

## Security posture

The local API's loopback middleware is its only authorization control. Keep it bound to loopback. The persistent GPU service is a separate bearer-token boundary and must be exposed only through TLS plus network/firewall restrictions; its token is never committed. It is not a multi-tenant service and has no user/role system.

## Monitoring and diagnostics

The dashboard exposes current simulation speed, display FPS, memory, recorder backlog, body pose, sensory features, output rates, and recent events. Run manifests include backend, hashes, source commits, calibration, performance, warnings, and produced files. There is no remote metrics or log aggregation integration; Uvicorn access logs are disabled by the launcher.

## Backups and cleanup

Treat the data root as experiment data. Back up completed run directories and their manifests together. There is no automatic cleanup, retention, or database backup process. Remove only explicitly selected old run directories after confirming the manifest and derived analysis have been preserved.
