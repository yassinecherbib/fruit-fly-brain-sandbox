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

The exact-recurrence notebook is built from the current source on every dashboard submission. It packages an explicit code/configuration allowlist, checks all eight Brian2/CUDA recurrence cases using GeNN 5.4 with compact CSR connectivity, and then runs baseline/150 Hz/lossless/decode measurements on all 138,639 neurons and 15,091,983 edges. Weak edges and signed inhibition are retained. The canonical request supports 10/60/300 simulated seconds; results carry the request identity, proof and lossless spike Parquet.

Sensory inputs are seeded device Poisson events with a predetermined 50 ms rate schedule. Every measurement retains recording integrity instrumentation. Float32 is not measured. These are neural batches and recorded replay; the dashboard's separate local experiment controls execute the FlyGym body on the laptop. Kaggle embodied execution and real-time qualification remain separate gates.

Kaggle is enabled only when `config/kaggle_exact_qualification.json` and `config/kaggle_cuda_equivalence.json` pass and match the current probe, engine, recurrence and complete graph. The original CPU equivalence report remains preserved. A changed probe or engine invalidates the GPU evidence.

To regenerate a manual notebook, run `.\.venv\Scripts\python.exe scripts\build_exact_recurrence_notebook.py` before uploading `.kaggle-exact-submit`; do not reuse an old staged notebook. After downloading an identified successful request's scientific artifacts, promote the metadata with:

```powershell
.\.venv\Scripts\python.exe scripts\import_kaggle_qualification.py --download-dir runs\YOUR_JOB\download --request-manifest runs\YOUR_JOB\request-manifest.json
```

The importer validates the nonce, request and recurrence hashes, graph identity, all stage outcomes, spike timestamps/counts and artifact hash before enabling the backend. Datasets, source archives and spike recordings remain outside Git. In the dashboard, choose **Batch experiment & replay → Compute target → Kaggle PyGeNN · batch**.

The 16 October 2026 repair run passed all eight CUDA equivalence cases and all four complete-graph stages. Its seed-7 ten-second recording contains 7,694,639 spikes (51,375,553-byte spike Parquet), validated locally against the submitted nonce, request and artifact hash. Reports are preserved in `config/kaggle_cuda_equivalence.json` and `config/kaggle_exact_qualification.json`; recordings stay in ignored `runs/`. The measured neural loop including host spike readout ran at about 0.07 simulated seconds per wall second. This is recorded batch evidence, not real-time qualification.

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
