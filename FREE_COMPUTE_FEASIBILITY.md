# Zero-cost full-brain feasibility gate

## Measured decision

**The step-zero gate passed on 24 August 2026.** Kaggle kernel version 4 ran
the verified complete graph on a free Tesla P100 (16 GiB):

| Trial | Simulation time | Real-time ratio | Recording |
| --- | ---: | ---: | --- |
| 1 simulated second | 5.444 s | 0.1837x | off |
| 10 simulated seconds | 3.190 s | 3.1346x | off |
| 10 simulated seconds | 5.249 s | 1.9050x | lossless spike Parquet |

The short one-second result is dominated by first-run GPU warm-up and is not
the sustained rate. The recorded ten-second run produced 173,131 spike rows in
a 1,045,761-byte Parquet file. From that measured run, one five-minute neural
experiment projects to 4.23 wall-clock minutes and 0.0292 GiB of spike data;
three seeds project to 0.212 GPU hours. All compile/load, session, weekly quota,
and storage gates passed.

The machine-readable evidence is
[`config/kaggle_full_graph_feasibility.json`](config/kaggle_full_graph_feasibility.json),
and the private executed notebook is
<https://www.kaggle.com/code/yassinepg1/fafb-v783-full-graph-feasibility>.
This result authorizes the exact-recurrence prototype. It does **not** yet
qualify the complete embodied application for live operation.

## Decision being tested

The application has a strict budget of **$0**. Before implementing a new CUDA
backend, the project must prove that the exact FAFB v783 graph can run on free
Kaggle GPU time cheaply enough to support useful experiments.

The available graph is larger than the informal “50K brain” label:

- 138,639 neurons;
- 15,091,983 aggregated directed edges;
- edge weights representing 54,492,922 anatomical synaptic contacts.

The first GPU test is therefore a feasibility measurement, not an application
backend. It uses the public upstream direct-GeNN runner on the same data hashes.
Its Euler update is not accepted as the final scientific implementation; it is
used only to validate compilation, graph loading, throughput, and recording
volume before more engineering time is spent.

## What is known locally

### Recording volume

A fresh one-second, 500-neuron full-loop run using seed 17 produced:

- 9,419 spike rows;
- 48,608 bytes of Zstandard-compressed spike Parquet;
- 5.16 compressed bytes per spike;
- 18.84 spikes per neuron per simulated second on average.

Naively carrying that measured average firing rate to all 138,639 neurons gives
2,611,681 spike rows per simulated second. It is a deliberately conservative
planning estimate, not a claim about the unknown full-network firing rate.

| Simulated duration | Projected spikes | Projected spike Parquet |
| --- | ---: | ---: |
| 60 seconds | 156.7 million | 0.75 GiB |
| 5 minutes | 783.5 million | 3.77 GiB |
| 1 hour | 9.40 billion | 45.19 GiB |

For a five-minute run, reserving 16 GiB of Kaggle's 20 GiB saved workspace for
spikes permits an average whole-network firing rate of approximately 80 Hz.
The other 4 GiB remains available for software, telemetry, video, manifests,
and temporary write overhead. The actual ten-second full-graph recording probe
must replace this extrapolation before a production duration is selected.

### Physics ceiling

The validated physics timestep remains 0.1 ms, meaning each 50 ms control
window contains 500 MuJoCo steps. Three consecutive profiling runs exposed
substantial state/load variance:

- uninstrumented body/controller means ranged from 350.6 to 805.2 ms per
  50 ms window;
- observed body-loop ratios ranged from 0.062x to 0.143x real time;
- restored-state native MuJoCo means ranged from 37.9 to 84.0 ms;
- native MuJoCo measured inside later controlled gait windows ranged from
  approximately 79.0 to 120.5 ms;
- the latest ten-window full-loop standard deviation was 167.1 ms and p95 was
  1.095 seconds;
- observation and Python controller code dominate the remaining time.

The saved repeat is `config/physics_ceiling_profile.json`. Native physics cost
changes with contact state and laptop load. Some early light-contact windows
can finish within 50 ms, but later controlled windows can exceed the complete
budget in native MuJoCo alone. Therefore a C++ controller rewrite may provide a
large speedup, but it cannot be treated as a guaranteed real-time solution. Its
Kaggle/Linux port is deferred until the GPU and integrated Kaggle profiles show
that it is necessary.

## Kaggle wall-clock arithmetic

For a five-minute simulated experiment, ignoring one-time compilation:

| Measured real-time ratio | Wall time for one 5-minute run | Three seeds |
| ---: | ---: | ---: |
| 1.0x | 5 minutes | 15 minutes |
| 0.1x | 50 minutes | 2.5 hours |
| 0.05x | 1 hour 40 minutes | 5 hours |
| 0.02x | 4 hours 10 minutes | 12.5 hours |
| 0.0125x | 6 hours 40 minutes | 20 hours |
| 0.01x | 8 hours 20 minutes | 25 hours |
| 0.00694x | 12 hours | 36 hours |

The project uses stricter limits than Kaggle's advertised maximums:

- no individual projected run may exceed 10 wall-clock hours, leaving a
  two-hour session margin;
- three five-minute seeds, including projected setup and recording cost, may
  consume at most 24 GPU hours, leaving six hours of the typical weekly quota
  for compilation, failures, and validation;
- projected spike output may use at most 16 GiB.

These conditions are calculated from the measured recorded run, rather than
from the published RTX 4070 number.

## Reproducing the step-zero probe

Push `notebooks/kaggle_full_graph_feasibility.ipynb` with the Kaggle CLI or
upload it through Kaggle, enable Internet, and choose a P100 GPU. If P100 is
unavailable, restart on T4 x2; this probe uses only one GPU.

The notebook performs only these actions:

1. records the assigned GPU, CUDA toolkit, compiler, Python, and platform;
2. installs PyGeNN 5.4;
3. checks out upstream commit
   `680b7b3d8d1134bf3cbd289b892cf5d37f097d34`;
4. verifies the exact local neuron and connectivity SHA-256 hashes;
5. runs the full graph for one and ten simulated seconds without spike I/O;
6. runs the full graph for ten seconds with lossless spike recording;
7. calculates projected five-minute wall time, three-seed weekly cost, firing
   rate, bytes per spike, and five-minute storage;
8. writes `full-graph-feasibility-report.json` and the raw benchmark CSV.

Kaggle's August 2026 image required two build accommodations that are automated
by the probe: deriving `CUDA_PATH` from `nvcc`, and creating a user-space
`libcuda.so` linker name pointing to Kaggle's real `libcuda.so.1`. No system
CUDA files are changed. The first successful execution used about 8.1 wall
minutes including PyGeNN installation and compilation.

## Decision after the probe

Every step-zero gate passed, so the next authorized task is an
application-specific exact PyGeNN prototype. Passing does **not** qualify live
mode: the probe still uses the upstream sugar stimulus and approximate Euler
recurrence.

If it passes, the next measurement is a minimal exact-recurrence prototype with
the application's 188 sensory neurons, first using predetermined spike trains
and then a 150 Hz sensory stress case. Only after those measurements will the
project add persistent caching, dashboard integration, checkpointing, or a
Kaggle-side compiled physics controller.

If it fails, do not build those systems. Preserve the complete graph and report
the measured limit. The fallback is slower full-brain session-based execution,
not pruning neurons, changing physics, dropping recordings, or presenting an
unqualified result as real time.

## Sources

- Kaggle notebook hardware, session, and workspace limits:
  <https://www.kaggle.com/docs/notebooks>
- Kaggle GPU quota guidance:
  <https://www.kaggle.com/docs/efficient-gpu-usage>
- Upstream exact-v783 implementation:
  <https://github.com/eonsystemspbc/fly-brain>
- Published upstream raw benchmark results:
  <https://raw.githubusercontent.com/eonsystemspbc/fly-brain/refs/heads/main/data/benchmark-results.csv>
