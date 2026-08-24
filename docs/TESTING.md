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

Tests use a test-only `KinematicTestBody` where appropriate. Passing them does not prove that the native FlyGym renderer, MuJoCo contacts, or a five-minute run are fast enough.

## Operational checks

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe scripts\run_smoke.py
.\.venv\Scripts\python.exe scripts\run_brian2_cython_smoke.py
.\.venv\Scripts\python.exe scripts\run_brain_smoke.py
.\.venv\Scripts\python.exe scripts\verify_neural_causality.py
```

`run_brain_smoke.py` is a short complete-model check and requires the downloaded upstream model inputs. It is intentionally not an embodied run.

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
