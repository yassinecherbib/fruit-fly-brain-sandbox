# Embodied upgrade — 5 October 2026

The report supplied by the user is implemented incrementally on top of the existing sandbox. Existing reduced circuits, the complete FAFB graph, pinned datasets, historical scalar encoder, raw-rate decoder and GeNN recurrence remain available. Existing uncommitted work has been preserved; no commit or upload was made.

## Implemented behavior

- Shared `BrainBackend`, `NeuralEncoder`, `SensorFrontend`, `NeuralOutput` and `MotorBackend` contracts. `ReducedFAFBBrain`, `FullFAFBBrain` and optional `MaleCNSBrain` expose persistent stepping, reset, lesions, arbitrary population activity and close.
- Real bilateral camera observations retain 24 spatial tiles, side, normalized pixel-grid azimuth/elevation, luminance/change, signed motion and local expansion. These grid coordinates are not calibrated optical angles. Official LC4 side annotations support bilateral pooling; an encoder can consume explicit verified neuron-to-tile assignments. No such FAFB column mapping is invented.
- `PopulationDecoder` uses a declared 150 ms exponential filter in simulation time. Duplicate reads are idempotent; output lesions zero affected readouts immediately; disconnected windows clear old motor state. DNp09/DNa02 remain the current default populations, while output contracts permit arbitrary named descending/motor populations.
- Scientific FAFB brain adapters exclude descending readouts from direct background stimulation. Explicit sensory/experimental stimulation remains possible. The remaining background is still a strong Poisson stimulation approximation, not a physiological endogenous module. Historical uniform-drive semantics remain available for reference experiments.
- Persistent scientific Brian2 monitors retain one window of spike data while the lossless recorder drains prior windows. Recurrent dynamics and delay queues persist across windows.
- `GaitProxyMotorBackend` explicitly delegates leg trajectories to FlyGym. `VNCMotorBackend` accepts identified motor-neuron outputs only and requires a caller-supplied muscle/body mapping. There is no physiological VNC/body mapping provided or validated.
- `scientific_unbounded` permits reduced and complete FAFB CPU closed loops without real-time qualification, with mandatory recording, whole control windows, unchanged 0.1 ms physics, memory stops and a shared worker lease. Integer window counting prevents an extra window from floating-point accumulation. The dashboard defaults to recorded science. Interactive mode requires new qualification matching code, graph, population registry, backend, background rate/policy, filter and control window.
- Directed degree-preserving swaps retain each source edge's sign/count/type; weighted incoming strength is not preserved. Shuffle metadata records requested/achieved swaps and rejects unchanged graphs. Replay ignores current sensory input and enforces source timing. A constant motor policy is explicitly labeled as an experimental control.
- The control runner defaults to 30 paired test seeds per condition, reserves 10 separate calibration seeds, holds the body/settings/criteria constant, records each episode, and reports distributions for intact, no input, sensory/output/pathway lesions, shuffle, replay and constant control. A short locomotion criterion alone does not establish spatial computation or biological gait.
- Transmitter handling distinguishes excitatory, inhibitory (including histamine), modulatory/uncertain and unknown. Rebuilding circuits requires an explicit policy for unknown labels; existing generated artifacts were not rewritten. Modulatory transmitters retain an explicitly documented legacy sign approximation.

## Measured validation

The final automated suite passed 55 tests with 1 skip in 182.63 seconds. Two warnings concern the existing Starlette/httpx deprecation and an unwritable pytest cache; neither failed a test. Python compilation and `git diff --check` passed. The machine-readable validation record is `config/embodied_upgrade_report.json`. Browser interaction was not verified.

The reduced native integration check ran real FlyGym cameras, 500-neuron Brian2, the new encoder/filter, 0.1 ms MuJoCo and lossless recording for 150 ms. It saved 3 frames and 1,172 spikes, with finite physics and no descending output spikes. This is an integration check, not a behavioral or gait qualification.

The complete native integration check used the verified 138,639-neuron/15,091,983-edge compact graph for two consecutive 50 ms windows. It saved 2 frames and 67,085 spikes, including 7 descending output spikes; physics remained finite. The control windows took 100.327 seconds wall time, with 1.569 GB combined RSS sampled during the episode. Setup/body construction and peak allocation during graph loading are not included in those episode figures. It is a short complete closed-loop demonstration, not a five-minute qualification.

The existing 8-case Brian2/GeNN exact recurrence suite passed again. Its one-second 500-neuron case matched all 61,872 integer-timestep/neuron-ID spikes; maximum aligned boundary error was 1.262e-11 mV. This validates the historical recurrence, not equivalence of the new background/lesion/encoder policies.

An additional three-trial comparison on identical predetermined 500-neuron/50 ms inputs matched all 669 spikes in NumPy, Cython and CPU GeNN, with maximum aligned state error 1.023e-12 mV. It includes setup/compilation/readout: the first Cython trial took 94.506 s, subsequent trials about 0.149 s; CPU GeNN trials took 7.320, 2.205 and 2.900 s. These timings do not select a faster full-graph inner loop or qualify an embodied runtime. No GPU speed claim is inferred from them.

Reports and recordings: `runs/upgrade-native-smoke/`, `runs/upgrade-full-fafb-smoke/`, `runs/upgrade-genn-equivalence.json`, `runs/upgrade-brain-benchmark.json`. These outputs are outside Git.

## Run it

The dashboard's **Recorded science · any speed** policy uses the existing API and worker lifecycle. Alternatively:

```powershell
.\.venv\Scripts\python.exe scripts/run_scientific_episode.py --model reduced-fafb --duration 1 --output D:\fruit-fly-data\runs\reduced-science
.\.venv\Scripts\python.exe scripts/run_scientific_episode.py --model full-fafb --circuit D:\fruit-fly-data\flywire\FAFB_v783\model-ready\circuit_complete_v783.npz --duration 1 --output D:\fruit-fly-data\runs\full-science
.\.venv\Scripts\python.exe scripts/run_causal_controls.py --trials 30 --duration 1 --pathway-ids 720575940635119723 --output D:\fruit-fly-data\runs\causal-controls
.\.venv-genn\Scripts\python.exe scripts/benchmark_brain_models.py --trials 3 --output D:\fruit-fly-data\runs\brain-comparison.json
```

Each run requires a new output directory. The full graph is verified against its `.npz.manifest.json` and pinned source hashes before admission. API runs also retain the existing 10 GB soft/12 GB hard policy; causal/scientific CLI episodes stop at the 10 GB soft limit. Setup allocations are not continuously sampled.

The example pathway lesion targets the retained intermediate neuron on the directed path `720575940610522009 → 720575940635119723 → 720575940635872101` in the 500-neuron circuit. That establishes structural membership, not behavioral importance. Predefine the scientific pathway and success criterion before running the test seeds.

## MaleCNS and remaining research work

`MaleCNSBrain` consumes local fly.ai-format `brain.npz` (body IDs/types/sides/classes) and normalized `weights.npz`. Add `provenance.json` with `dataset: "MaleCNS"`, `version: "1.0"`, source, data license and SHA-256 hashes keyed by those two filenames. Default admission requires 166,700 neurons and 25,582,938 connections; altered expected counts mark a backend test-only. Artifacts are verified before loading.

```powershell
.\.venv\Scripts\python.exe scripts/run_scientific_episode.py --model malecns --malecns-data D:\fruit-fly-data\malecns --duration 1 --output D:\fruit-fly-data\runs\male-science
```

The optional backend uses SciPy's signed normalized sparse matrix, 2 ms LIF steps, declared tonic/noise parameters and Poisson feature stimulation. It is explicitly a different model from Shiu **and** from the fly.ai simulator. Small artifact fixtures test hash validation, metadata, stepping and lesions. Full MaleCNS artifacts are not present here, so a full MaleCNS run is unverified. Do not install the fly.ai distribution into this environment: it uses the same `flybrain` Python namespace. Prepare its artifacts separately. Unsupported olfactory/temperature mappings are disabled in this MaleCNS entry point; reverse/escape/all-DN/MN rates are exposed but the baseline gait decoder still consumes forward/steering roles.

The 30-trial physical control matrix has not been run; it may require substantial CPU time. Retinal-column anatomical input, flyvis optic-lobe dynamics, physiological endogenous activity, long complete-brain/GPU qualification and a real muscle/VNC body mapping remain research tasks. Their interfaces exist; their scientific validity is not claimed.

## Source traceability

- Existing local code and pinned manifests determine current behavior and data identity.
- [comfuture/flylab](https://github.com/comfuture/flylab) motivates continuous full FAFB execution. No source was copied; a compatible license has not been established.
- [alextitonis/fly.ai](https://github.com/alextitonis/fly.ai) motivates reusable population/brain interfaces and a MaleCNS local-artifact format. Its simulator differs from Shiu; this optional adapter differs from both.
- [Lulzx/fly-brain](https://github.com/Lulzx/fly-brain) motivates explicit sensory and gait/VNC boundaries.
- [Recluse/FLY-lab](https://github.com/Recluse/FLY-lab) motivates same-body replay/shuffle/trivial controls.
- [Official MaleCNS portal](https://male-cns.janelia.org/) supplies dataset access and attribution. It confirms the 8 June 2026 data release and 3 September 2026 paper publication. No historical pasted citation index is treated as a usable reference.
