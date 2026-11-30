# FAFB Walking Lab

**An embodied neuroscience sandbox for testing a specific question.** Can activity in a fruit-fly connectome–derived spiking circuit initiate and steer walking in a simulated body?

The lab connects the **FAFB v783** connectome to **Brian2** and a **FlyGym/MuJoCo** body. It keeps the body controller isolated from stimulus coordinates. The controller receives descending neural activity through an explicit ventral nerve cord (VNC) proxy. Disconnect that activity and the forward and turn commands go to zero.

```mermaid
flowchart LR
    S["Visual, odor and thermal inputs"] --> B["Brian2 spiking circuit"]
    B --> D["DNp09 and DNa02"]
    D --> V["VNC motor proxy"]
    V --> M["FlyGym body"]
```

## What runs today

| Experiment | Status |
| --- | --- |
| **Reduced-circuit experiments** | Deterministic 500-, 1,000-, 2,000-, and 5,000-neuron candidates. Paired Brian2 runs recorded changes in descending spike counts when each of four tagged sensory populations was stimulated. [Causality report](config/causality_report.json) |
| **Offline whole-brain jobs** | The local dashboard supports 5, 10, 25, and 50 ms neural-only runs. |
| **Real-time walking** | The capability gate keeps live mode disabled. No candidate has passed the 300-second benchmark at the validated 0.1 ms physics timestep. [Benchmark results](config/benchmarks.json) · [Timestep audit](config/physics_timestep_benchmark.json) |

The causality result describes propagation **inside the model**. The VNC controller approximates locomotion, and the displayed neuropil activity is a synapse-weighted proxy. These distinctions matter when interpreting the recorded data.

## Launch the local dashboard

The reference environment is CPU-only and runs on Windows with PowerShell, **Python 3.14.6**, and a `D:\fruit-fly-data` data directory. Visual Studio Build Tools support Brian2’s Cython backend. NumPy is available as a fallback.

```powershell
.\scripts\bootstrap.ps1
.\scripts\setup-python.ps1
.\scripts\start.ps1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and choose **Complete v783 brain** for an offline job. The dashboard also shows the capability gate, spike raster, activity proxy, and recording status. The [interactive API reference](http://127.0.0.1:8000/api/docs) is available while the server is running.

## Reproduce the evidence

```powershell
.\.venv\Scripts\python.exe scripts\verify_setup.py
.\.venv\Scripts\python.exe scripts\build_population_registry.py
.\.venv\Scripts\python.exe scripts\build_circuits.py
.\.venv\Scripts\python.exe scripts\verify_neural_causality.py
.\.venv\Scripts\python.exe -m pytest
```

The [dataset manifest](config/dataset_manifest.json) pins source artifacts and hashes. Reduced live runs use a bounded Parquet writer with backpressure when disk writes lag. The live qualification benchmark requires at least real-time execution, under 10 GB of combined memory, zero lost records, and observed descending spikes over 300 seconds.

[Implementation](IMPLEMENTATION.md) · [Runtime manifest](config/runtime_manifest.json) · [Sensory and descending populations](config/populations.json) · [Benchmark scripts](scripts)
