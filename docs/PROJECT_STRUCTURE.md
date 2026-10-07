# Project structure

Only the meaningful runtime and scientific files are listed below. Downloaded data is outside the repository by default.

```text
config/
  dataset_manifest.json       FAFB v783 inputs, paths, hashes, source commits
  runtime_manifest.json       verified versions and CPU/memory policy
  populations.json            evidence-controlled neuron registry
  circuits/circuit_*.json.gz  generated nested reduced circuits
  benchmarks.json              live qualification measurements
  causality_report.json        paired sensory-propagation result
  environment_manifest.json   exact base/GeNN interpreter, package, compiler, source identities
  genn_equivalence_report.json deterministic Brian2/PyGeNN parity gate
  neuropil_layout.json         stable bilateral two-dimensional region layout
  *_benchmark.json             vision, physics, and incremental timing reports
src/flybrain/
  api.py                      FastAPI routes and loopback middleware
  runtime.py                  spawned live/offline workers and managers
  contracts.py                dataclass contracts and validation
  brain.py                    persistent Brian2 LIF backend
  genn_brain.py               persistent float64 PyGeNN recurrence
  circuit.py                  compressed circuit loading/validation
  evidence.py                 population registry loading/validation
  sensors.py                  environment and camera/odor/temperature features
  adapters.py                 sensory encoding and motor decoding
  body.py                     FlyGym/MuJoCo body and camera bridge
  activity.py                 synapse-weighted region proxy
  recording.py                bounded Parquet writer and run manifests
  embodied.py                 production 50 ms real camera/brain/body batch loop
  job_contracts.py            canonical requests and durable state manifests
  kaggle_backend.py           submit-once Kaggle transport and strict validation
  persistent_backend.py       HTTPS persistent-runner client and safe archive transport
  persistent_service.py       authenticated single-GPU worker service
  replay.py                   control-window schema, indexing, paging, and seek
  qualification.py            automatic three-seed product classification
  capabilities.py             toolchain, memory, storage, and benchmark gates
  toolchain.py                MSVC/Windows SDK discovery for Brian2 Cython
  pipeline.py                 reusable typed closed-loop orchestration abstraction
  static/                     bundled dashboard HTML/CSS/JavaScript
scripts/
  bootstrap.ps1               download/hash data and pinned source checkouts
  setup-python.ps1            create venv and install lockfile/FlyGym
  setup_genn_venv.ps1         verify Python 3.12/PyGeNN/MSVC and compile smoke
  start.ps1                   loopback Uvicorn launcher
  verify_setup.py             dataset hash/schema verification
  build_population_registry.py derive evidence registry from downloaded annotations
  build_circuits.py           generate deterministic reduced circuit candidates
  build_complete_circuit.py  generate compact full graph outside Git
  run_genn_equivalence.py    exact shared-recurrence parity report
  run_embodied_batch.py      complete CUDA + real FlyGym production worker
  classify_embodied_qualification.py  lock batch/replay or real-time product mode
  benchmark_*.py              candidate, vision, and physics measurements
  profile_*.py                cumulative and physics-ceiling profiles
  run_smoke.py                pure contract smoke test
  run_brain_smoke.py          short complete-model smoke test
  run_brian2_cython_smoke.py  native compiler smoke test
  verify_neural_causality.py paired deterministic output-propagation check
  kaggle_full_graph_probe.py  zero-cost full-graph feasibility probe
tests/
  test_core.py                contracts, sensor, decoder, and circuit invariants
  test_brain_integration.py   deterministic Brian2 propagation
  test_api_and_recording.py   API gate and lossless recorder behavior
  test_feasibility_tools.py   probe/notebook generation checks
  test_genn_backend.py        native GeNN recurrence, delay, counter, and source tests
  test_finalization_contracts.py durable remote/replay/qualification/embodied gates
vendor/
  Drosophila_brain_model/     pinned upstream source (created by bootstrap)
notebooks/
  kaggle_full_graph_feasibility.ipynb  generated step-zero free-compute probe
README.md                     concise entry point
IMPLEMENTATION.md             detailed historical implementation record
FREE_COMPUTE_FEASIBILITY.md  full-graph/Kaggle feasibility plan and arithmetic
pyproject.toml                package metadata, dependencies, pytest config
requirements-*.txt            broad, CPU, and exact locked dependency sets
deploy/persistent-runner/     CUDA/EGL Docker worker and Compose volume/GPU contract
```

The Python package is installed editable from `src` during setup. Generated benchmark/circuit files are committed because they are part of the reproducible decision state; large downloaded artifacts and run data are not.
