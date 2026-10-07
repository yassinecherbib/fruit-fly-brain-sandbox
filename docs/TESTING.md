# Testing, profiling, and acceptance gates

## Automated tests

Run the full suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests cover:

- contract bounds and serialization;
- exact evidence populations, sides, nested circuits, and five-synapse minimum;
- camera blank controls and pixel-exact grid reduction;
- odor coordinate isolation and temperature routing;
- neutral disconnected motor output and test-body stopping;
- persistent Brian2 determinism and multi-hop propagation;
- local API capability gating;
- Parquet contents, manifest completeness, bounded backpressure, and writer-failure handling;
- generated Kaggle probe/notebook consistency.
- durable request/state manifests, restart-safe identities, stable replay cursors, large FlyWire IDs, and timed stimulus schedules;
- stale nonce, malformed JSON/Parquet, timestamp/range, artifact-hash, spike-counter, oversized-download, unsafe-archive, and credential-redaction failures;
- injected recorder backpressure/disk failure and a 200-window embodied losslessness contract;
- persistent capability locking against matching recurrence and embodied qualification reports.

Tests use a test-only `KinematicTestBody` where appropriate. Passing them does not prove that the native FlyGym renderer, MuJoCo contacts, or a five-minute run are fast enough.

## Operational checks

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe scripts\run_smoke.py
.\.venv\Scripts\python.exe scripts\run_brian2_cython_smoke.py
.\.venv\Scripts\python.exe scripts\run_brain_smoke.py
.\.venv\Scripts\python.exe scripts\verify_neural_causality.py
.\scripts\setup_genn_venv.ps1 -NoRepair
.\.venv-genn\Scripts\python.exe scripts\run_genn_equivalence.py
```

`run_brain_smoke.py` is a short complete-model check and requires the downloaded upstream model inputs. It is intentionally not an embodied run.

`run_genn_equivalence.py` compiles eight independent Brian2/PyGeNN cases. The required 500-neuron/one-second case compares exact sorted `(integer timestep, FlyWire ID)` pairs and state after every 50 ms window. A passing report must repeat with the same `report_hash`; any code/recurrence/circuit/input/environment identity change changes that hash.

## Complete embodied qualification

Build the complete artifact outside Git, deploy `deploy/persistent-runner`, and submit three independent 300-second seeds plus a matching repeat for each seed. Then classify the six reports:

```powershell
.\.venv\Scripts\python.exe scripts\classify_embodied_qualification.py `
  --run seed1\exact-recurrence-report.json --run seed2\exact-recurrence-report.json --run seed3\exact-recurrence-report.json `
  --repeat seed1-repeat\exact-recurrence-report.json --repeat seed2-repeat\exact-recurrence-report.json --repeat seed3-repeat\exact-recurrence-report.json
```

The classifier rejects missing/duplicate rows, identity failures, non-reproducible outputs, camera/physics/gait/causality/neutrality failures, host RAM ≥10 GiB, or GPU RAM ≥14 GiB. Passing timing at ≥1× overall and p95 ≤50 ms yields `qualified_embodied_realtime`; otherwise scientific success yields `qualified_embodied_batch_replay`. Only the first enables complete live mode.

## Live qualification policy

`capabilities.py` selects the largest circuit with a benchmark result satisfying all of:

- measured duration ≥300 seconds;
- real-time ratio ≥1.0;
- peak combined memory <10 GB;
- zero lost records;
- a passing result and descending output spikes.

If none qualifies, `/api/runs` returns `409` and the UI disables Start. The checked-in `config/benchmarks.json` contains only one-second preflights (0.124×–0.174×), so this is the expected current state.

## Profiling scripts

- `benchmark_circuits.py` measures complete-loop candidate preflights.
- `profile_incremental_loop.py` adds components cumulatively: brain-only, brain+camera/features, +MuJoCo, then recording. Its spawned process/queue arrangement includes the IPC boundary.
- `benchmark_vision.py` compares native rendering and feature-reduction variants while checking sensory trace fidelity.
- `benchmark_physics_timestep.py` compares relaxed timesteps against the 0.1 ms reference using kinematics, contacts, gait alternation, penetration, and finite-state checks.
- `profile_physics_ceiling.py` separates controller/observation/native MuJoCo timing and records variance.
- `kaggle_full_graph_probe.py` measures compile/load/simulation/I/O/storage feasibility on free Kaggle compute before any application-specific GPU backend is built. The 24 August 2026 P100 execution passed all gates; its checked-in evidence is `config/kaggle_full_graph_feasibility.json`.

The JSON reports in `config/` are evidence snapshots, not live telemetry. Regenerate them when hardware, dependencies, or scientific inputs change.
