# Reusable skills for coding agents

These are repository-specific playbooks. Use the smallest playbook that covers the task, and follow `rules.md` throughout.

## Skill: repository reconnaissance

**Use when:** starting an unfamiliar task, documenting the project, or reviewing a broad change.

**Procedure:**

1. Read `README.md`, `IMPLEMENTATION.md`, and the relevant files under `docs/`.
2. Inventory `pyproject.toml`, all requirements files, `config/*.json`, scripts, tests, and `src/flybrain/`.
3. Trace the requested behavior from API/UI entrypoint through worker, model, recorder, and output files.
4. Search for environment variables, feature gates, error paths, and tests before making assumptions.
5. Record the actual current status separately from intended future work.

**Acceptance:** the agent can name the entrypoint, data inputs, worker boundary, persistence format, safety gates, and test command before editing.

## Skill: setup and environment verification

**Use when:** installation fails, native dependencies are suspected, or a result must be reproduced.

**Procedure:**

```powershell
.\scripts\bootstrap.ps1
.\scripts\setup-python.ps1
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe -m pytest
```

Then, when Cython or native simulation is involved:

```powershell
.\.venv\Scripts\python.exe scripts\run_brian2_cython_smoke.py
.\.venv\Scripts\python.exe scripts\run_brain_smoke.py
```

Check `config/runtime_manifest.json`, `config/dataset_manifest.json`, and `src/flybrain/toolchain.py`. Do not replace a missing MSVC/SDK with an undocumented compiler workaround; use NumPy only as the documented fallback.

**Acceptance:** data hashes and schema pass, the focused native check passes or its blocker is documented, and the exact Python/package versions are known.

## Skill: evidence and circuit change

**Use when:** changing populations, circuit size, connectivity filtering, side mapping, or model inputs.

**Procedure:**

1. Inspect `config/populations.json`, `src/flybrain/evidence.py`, `src/flybrain/circuit.py`, and `scripts/build_population_registry.py`/`build_circuits.py`.
2. Preserve v783, official side annotations, evidence citations, seed retention, signed edges, and the five-synapse floor.
3. Rebuild generated artifacts from verified downloaded data instead of hand-editing compressed circuit JSON.
4. Run core tests and `scripts/verify_neural_causality.py`.
5. Re-run benchmarks; a circuit change invalidates old performance claims.

**Acceptance:** every enabled evidence seed is retained, IDs/sides/counts validate, sensory conditions still reach descending outputs, and reports identify the new circuit/version.

## Skill: strict incremental performance profile

**Use when:** attributing a slowdown or claiming an optimization.

**Required stages:**

1. brain only with synthetic input directly at the encoder;
2. add real FlyGym bilateral capture and feature extraction into the same encoder;
3. add MuJoCo stepping;
4. add recording.

Keep the same control-window size, warmup policy, worker process, IPC queue, and telemetry schedule as the production path. Record mean, standard deviation, p95, peak memory, queue backlog, and received-message count. Compute each marginal cost as cumulative stage time minus the previous stage.

**Useful commands:**

```powershell
.\.venv\Scripts\python.exe scripts\profile_incremental_loop.py
.\.venv\Scripts\python.exe scripts\benchmark_vision.py
.\.venv\Scripts\python.exe scripts\profile_physics_ceiling.py
```

**Acceptance:** the profile explains interaction costs and does not claim a component is cheap based on an isolated in-process test.

## Skill: vision optimization with fidelity gate

**Use when:** reducing raw compound-eye rendering or feature-extraction cost.

**Procedure:**

1. Measure native FlyGym rendering, sampling, grayscale conversion, and feature extraction separately.
2. Optimize only the pixels consumed by the encoder where possible.
3. Compare feature traces against the native reference using the same scene, seed, body state, and threat trajectory.
4. Reject paths with unacceptable motion/looming/luminance error even if they are faster.
5. Keep experimental resolution or renderer options behind explicit flags.

**Acceptance:** speed, memory, and trace error are reported together; production defaults retain native fidelity.

## Skill: physics timestep or controller change

**Use when:** changing MuJoCo timestep, controller code, contact settings, or body stepping.

**Procedure:**

1. Read FlyGym's pinned configuration and current `src/flybrain/body.py`.
2. Treat 0.1 ms as the reference, not merely a baseline speed setting.
3. Compare candidate settings for finite state, thorax/tarsus trajectories, joint angles/velocities, six-leg contact duty cycles, tripod alternation, forward progress, ground penetration, and contact counts.
4. Profile observation/controller/native `mj_step` costs separately.
5. Only port hot loops to native code after proving Python/controller overhead is the limiting factor and preserving a reference-output test.

**Acceptance:** no candidate is promoted because it merely runs or looks plausible in a short window; it must pass the physical validity gates and improve the measured target.

## Skill: lossless recording change

**Use when:** changing Parquet flushing, schemas, batching, summaries, or manifest contents.

**Procedure:**

1. Read `src/flybrain/recording.py` and the recorder tests.
2. Preserve one producer, one bounded waiting batch, blocking backpressure, writer-error propagation, final drain/join, and manifest status.
3. Add tests for slow writers, full queues, disk/Arrow failures, partial final batches, and exact row counts.
4. Verify Parquet schemas and `summary.csv` after success; verify `status: error` after injected failure.
5. Measure recorder call time and final drain time separately from simulation time.

**Acceptance:** every accepted row is present exactly once, no queue can grow without bound, and failures cannot be reported as successful runs.

## Skill: full-graph/free-compute feasibility

**Use when:** considering PyGeNN, CUDA, Kaggle, 50K neurons, or complete-v783 execution.

**Procedure:**

1. Start with `FREE_COMPUTE_FEASIBILITY.md`, `scripts/kaggle_full_graph_probe.py`, and the generated notebook.
2. Run the step-zero probe on the exact graph before building caching, dashboard integration, or GPU infrastructure.
3. Measure setup/compile time, graph load, no-I/O throughput, recorded throughput, spike rate, compressed bytes per spike, projected five-minute wall time, storage, and session/quota fit.
4. Distinguish the probe's approximate Euler/upstream behavior from the exact application recurrence; a passing probe is not production qualification.
5. Only then prototype the exact sensory input and output path, followed by checkpointing and session recovery.

**Acceptance:** the report contains measured numbers and a go/no-go decision. Do not substitute a published GPU speed claim for an actual graph measurement.

## Skill: API or dashboard change

**Use when:** adding controls, telemetry, routes, or UI state.

**Procedure:**

1. Update Pydantic validation in `src/flybrain/api.py` and dataclass contracts where needed.
2. Preserve loopback-only middleware and explicit `409` safety-gate failures.
3. Ensure UI state reflects initializing/running/paused/stopping/completed/stopped/error.
4. Add API tests for valid requests, `422` validation, `404` unknown IDs, `409` busy/gate failures, and loopback rejection where practical.
5. Update `docs/API.md` with the actual request/response and status behavior.

**Acceptance:** the UI cannot enable an operation the server will reject, and the route has a documented error contract.

## Skill: release and handoff

**Use when:** the user requests a commit, push, or final project handoff.

**Procedure:**

```powershell
git status --short
git diff --check
.\.venv\Scripts\python.exe -m pytest
git diff --stat
git add <intended-files>
git commit -m "<focused message>"
git push origin <current-branch>
git status --short
git rev-parse HEAD
git rev-parse origin/<current-branch>
```

Do not stage downloaded datasets, virtual environments, temporary benchmark output, or unrelated user changes. Report the commit hash, branch, remote, test result, and whether local/remote hashes match.
