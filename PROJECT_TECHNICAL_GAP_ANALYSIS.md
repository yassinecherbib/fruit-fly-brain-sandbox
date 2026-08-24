# FAFB Walking Lab: Technical Status and Gap Analysis

**Document status:** Technical baseline and completion plan  
**Assessment date:** 24 August 2026  
**Repository baseline:** commit `f3ce466` plus uncommitted PyGeNN/Kaggle prototype work  
**Scientific snapshot:** FAFB v783

## Contents

1. [Executive summary](#1-executive-summary)
2. [Project goal](#2-project-goal)
3. [System architecture](#3-system-architecture)
4. [What is implemented](#4-what-is-implemented)
5. [Current qualification status](#5-current-qualification-status)
6. [What is missing](#6-what-is-missing)
7. [Required tests not yet demonstrated](#7-required-tests-not-yet-demonstrated)
8. [Recommended completion roadmap](#8-recommended-completion-roadmap)
9. [Minimum definition of done](#9-minimum-definition-of-done-for-the-requested-product)
10. [Immediate next actions](#10-immediate-next-actions)
11. [Evidence and source index](#11-evidence-and-source-index)

## 1. Executive summary

The project goal is to simulate a fruit fly whose measured sensory environment drives a spiking neural model, whose descending-neuron output controls a FlyGym/MuJoCo body, while the user changes environmental parameters and observes the fly, spikes, and brain-region activity through a local browser interface.

Most of the local reduced-circuit product has been implemented: sensory feature extraction, evidence-controlled neural populations, Brian2 simulation, descending-neuron decoding, a FlyGym body proxy, live parameter updates, telemetry, a browser dashboard, and lossless recording. The project also proved that the complete 138,639-neuron, 15,091,983-edge graph can run at useful throughput on a free Kaggle P100.

However, these achievements currently belong to two separate execution paths:

1. The **local embodied path** connects sensors, a reduced Brian2 circuit, motor decoding, the fly body, recording, and the live dashboard. It is scientifically and functionally integrated, but it is too slow and therefore intentionally locked by the qualification policy.
2. The **Kaggle complete-brain path** has demonstrated useful neural-only throughput. It has not yet demonstrated the application's exact recurrence, the production sensory encoder, the real FlyGym/MuJoCo loop, or a validated replay product.

The principal missing work is therefore not basic UI construction or basic neural simulation. It is the scientific and operational qualification needed to join the complete brain, embodied fly, parameterized environment, recording, and visualization into one trustworthy workflow.

At present, the correct product claim is:

> The repository contains an implemented local reduced-circuit embodied simulator and a successful complete-graph Kaggle feasibility result. It does not yet contain a qualified complete-brain embodied simulator or an enabled real-time live mode.

## 2. Project goal

### 2.1 Primary goal

Build a reproducible experimental system in which:

1. A fruit-fly body exists in a FlyGym/MuJoCo environment.
2. The environment produces visual, olfactory, thermal, and contact-related observations.
3. These observations are converted into neural drive for identified FAFB v783 populations.
4. A spiking brain model advances at a 0.1 ms neural timestep.
5. Identified descending-neuron activity is decoded into forward and steering commands.
6. The body advances at the validated 0.1 ms MuJoCo timestep.
7. A user can change parameters such as temperature, odor, and threat behavior during an experiment.
8. The browser displays the fly, environment, sensory values, descending activity, spike raster, and brain-region activity.
9. All scientific outputs are recorded without silently dropping rows.
10. The full experiment is reproducible from its seed, source versions, model hashes, configuration, and output manifest.

### 2.2 Desired user experience

The intended interactive workflow is:

```text
Choose experiment parameters
        |
        v
Start fly simulation
        |
        v
Observe fly + environment + neural activity
        |
        +---- change temperature
        +---- change odor intensity or position
        +---- change threat size, speed, or trajectory
        |
        v
Neural output changes motor command
        |
        v
Fly movement and all scientific rows are recorded
```

The current dashboard approximates this experience for the reduced local path. The complete-brain Kaggle path is intended to provide offline batch execution followed by local replay, not low-latency remote control.

### 2.3 Scientific constraints

The current project requirements preserve:

- FAFB v783 provenance and FlyWire identifiers.
- The complete scientific graph of 138,639 neuron rows and 15,091,983 weighted directed edges when running the complete-brain backend.
- Double-precision scientific computation for the exact GeNN backend.
- A 0.1 ms neural timestep.
- A 0.1 ms MuJoCo timestep for qualified embodied runs.
- A 50 ms control window, corresponding to 500 neural steps and 500 physics steps.
- Lossless scientific recording with blocking backpressure.
- Brian2 as the reference and fallback implementation.
- No live-backend claim until a full qualification run passes.

### 2.4 Explicit non-goals and limitations

The current model is not intended to claim:

- A complete biological model of every fly sense or behavior.
- A simulated VNC neural network; the body uses a hybrid VNC/leg-pattern proxy.
- Aerial flight; the current embodied behavior is walking.
- Calcium imaging; displayed neuropil values are synapse-weighted activity proxies.
- A physically moving three-dimensional brain. The dashboard visualizes changing activity values, not tissue motion.
- An autonomous biological predator. The current "predator" is a configurable visual threat object.

## 3. System architecture

### 3.1 Local embodied path

The local path is organized as a deterministic closed loop:

```text
FlyGym camera/environment
        |
        v
Normalized sensory frame
        |
        v
Evidence-controlled sensory encoder
        |
        v
Persistent Brian2 reduced circuit
        |
        v
DNp09/DNa02 decoder
        |
        v
FlyGym VNC/leg-pattern body proxy
        |
        v
MuJoCo physics + next camera observation
```

Telemetry and scientific records are emitted alongside this loop. The FastAPI process owns job state while simulation occurs in a spawned worker. A WebSocket streams recent telemetry to the local dashboard.

Primary implementation files:

- [`src/flybrain/runtime.py`](src/flybrain/runtime.py): worker lifecycle, memory guards, local and offline job managers.
- [`src/flybrain/brain.py`](src/flybrain/brain.py): persistent Brian2 reference backend.
- [`src/flybrain/sensors.py`](src/flybrain/sensors.py): environmental and compound-eye observations.
- [`src/flybrain/adapters.py`](src/flybrain/adapters.py): sensory encoding and descending-neuron decoding.
- [`src/flybrain/body.py`](src/flybrain/body.py): FlyGym/MuJoCo body proxy.
- [`src/flybrain/recording.py`](src/flybrain/recording.py): bounded lossless Parquet recorder.
- [`src/flybrain/api.py`](src/flybrain/api.py): local HTTP and WebSocket API.
- [`src/flybrain/static/app.js`](src/flybrain/static/app.js): browser controls and visualization.

### 3.2 Complete-brain offline path

The original complete-brain offline worker uses the pinned upstream brain model with Brian2 NumPy. It accepts very short 5, 10, 25, or 50 ms experiments, filters output to evidence-registry populations, calculates a region summary, and writes an offline manifest. It is neural-only and is not connected to the fly body.

### 3.3 Kaggle PyGeNN path

The intended Kaggle path is:

```text
Local API request
        |
        v
Spawned offline worker
        |
        v
Private Kaggle notebook submission
        |
        v
Full-graph GeNN batch simulation
        |
        v
Download + strict local validation
        |
        v
Paged local replay
```

The current working tree contains prototype components for this path:

- [`src/flybrain/exact_recurrence.py`](src/flybrain/exact_recurrence.py)
- [`src/flybrain/genn_brain.py`](src/flybrain/genn_brain.py)
- [`src/flybrain/kaggle_backend.py`](src/flybrain/kaggle_backend.py)
- [`scripts/kaggle_exact_recurrence_probe.py`](scripts/kaggle_exact_recurrence_probe.py)
- [`notebooks/kaggle_exact_recurrence.ipynb`](notebooks/kaggle_exact_recurrence.ipynb)
- [`tests/test_genn_backend.py`](tests/test_genn_backend.py)

These files are currently uncommitted prototype work and must not be interpreted as a passed gate.

## 4. What is implemented

### 4.1 Data, provenance, and circuit construction

Implemented capabilities include:

- FAFB v783 snapshot validation.
- Dataset hashes and pinned upstream source commits.
- Deterministic reduced circuits containing 500, 1,000, 2,000, and 5,000 neurons.
- Circuit validation for duplicate IDs, edge-column consistency, index bounds, and required evidence seeds.
- A population registry with FlyWire IDs, side labels, neuron types, confidence, citations, and coupling decisions.
- The verified complete-graph dimensions of 138,639 neurons and 15,091,983 weighted directed edges, representing 54,492,922 anatomical contacts.

### 4.2 Sensory environment

The local environment currently supports:

- Bilateral compound-eye RGB capture.
- Luminance, frame-change, motion, and looming feature reduction.
- A configurable visual threat with size, speed, and `crossing`, `approach`, or `orbit` trajectories.
- An odor field with position, radius, intensity, diffusion, and decay controls.
- Bilateral odor sampling.
- Temperature and warm/cool drive values.
- Contact-related fields in the normalized sensory contract.

The live API can patch environmental values while a run is active. Accepted patch fields include:

- `temperature_c`
- `odor_type`
- `odor_x_mm`, `odor_y_mm`
- `odor_radius_mm`, `odor_intensity`, `odor_diffusion`, `odor_decay`
- `threat_size_deg`, `threat_speed_mm_s`, `threat_trajectory`

Every accepted environment change is recorded as an experiment event.

### 4.3 Neural simulation

The Brian2 reference backend implements:

- Persistent state across control windows.
- A linear leaky integrate-and-fire recurrence.
- A 20 ms membrane time constant.
- A 5 ms synaptic-conductance time constant.
- A -52 mV rest/reset potential.
- A -45 mV threshold.
- A 2.2 ms refractory interval.
- A 1.8 ms recurrent delay.
- Signed weighted recurrent connections.
- Seeded background and sensory drive.
- Outgoing-neuron lesion behavior.
- Per-window spike events and selected-neuron firing rates.

The current PyGeNN prototype adds:

- Shared recurrence constants and a stable recurrence-manifest hash.
- Double-precision model construction.
- A fixed 500-timestep recording allocation for one 50 ms window.
- One recording-buffer drain after each complete control window.
- Immediate copying of GeNN-owned spike arrays.
- Conversion of timestamps to integer simulation timesteps.
- A cumulative `uint32` spike counter in neuron reset code.
- Rejection when recorded rows do not equal the counter increase.
- Boundary-state copying for future equivalence reports.

### 4.4 Neural causality and decoding

The project has a checked-in causality report showing that paired deterministic sensory conditions change identified descending-neuron spike counts through retained FAFB edges.

The decoder uses:

- DNp09 activity for forward command.
- Bilateral DNa02 activity for steering.
- Neutral forward and turn commands when neural output is disconnected.

This is a model-level causal check. It is not evidence that the simulated behavior reproduces measured fly behavior.

### 4.5 Fly body and physics

The local embodied path includes:

- A FlyGym/MuJoCo fly-body proxy.
- A hybrid VNC/leg-pattern controller.
- Body position, heading, height, and speed telemetry.
- A validated 0.1 ms physics timestep.
- Checks for finite state, contact behavior, penetration, gait behavior, and velocity.

Larger physics timesteps were measured but did not pass the complete validation requirements. They are not eligible for promotion.

### 4.6 Recording and reproducibility

The recorder implements:

- Parquet files for spikes, telemetry, regions, and events.
- CSV summary output.
- A run manifest containing configuration, hashes, source commits, calibration, warnings, capabilities, and produced files.
- A bounded one-batch asynchronous writer queue.
- Blocking backpressure rather than row dropping.
- Terminal error behavior when disk or writer operations fail.
- Rotation based on simulated duration or row count.

### 4.7 Local API and worker isolation

Implemented API behavior includes:

- Localhost-only HTTP middleware.
- Capability reporting.
- Asynchronous run creation.
- Pause, resume, stop, and environment-patch commands.
- Run-state polling.
- WebSocket telemetry.
- A separate offline worker boundary.
- A single-active-brain-worker rule.
- Combined parent/worker memory checks.
- 10 GiB soft and 12 GiB hard memory limits for local workers.

### 4.8 Browser visualization

The dashboard currently renders:

- A two-dimensional arena.
- Fly position and heading.
- Odor location and field.
- Threat location and apparent size.
- Gait, forward command, turn command, and pose.
- Sensory luminance/motion/looming/odor/temperature values.
- DNp09 and DNa02 firing-rate summaries.
- A rolling five-second spike raster.
- Up to 20 neuropil regions as an activity heatmap.
- Simulation speed, display rate, memory, and recorder backlog.
- Environment-change and lifecycle events.

The region view represents changing neural activity. It does not contain anatomical meshes, neuron morphologies, or a three-dimensional connectome view.

### 4.9 Kaggle feasibility result

The checked-in P100 feasibility report established:

| Measurement | Result |
|---|---:|
| Full graph | 138,639 neurons / 15,091,983 edges |
| Ten-second neural run without recording | 3.1346x real-time ratio |
| Ten-second neural run with spike recording | 1.9050x real-time ratio |
| Recorded spikes | 173,131 |
| Recorded Parquet size | 1,045,761 bytes |
| Projected five-minute wall time, one seed | approximately 4.23 minutes |
| Projected three-seed GPU time | approximately 0.21 hours |

This result proves that free Kaggle GPU capacity is plausibly sufficient for useful complete-brain offline computation. It used the upstream direct-GeNN Euler model and a neural-only stimulus. It does not prove exact Brian2 equivalence or embodied execution.

## 5. Current qualification status

### 5.1 Local live mode

Live mode is intentionally unavailable. The benchmark policy requires a candidate to complete at least 300 simulated seconds with:

- Overall real-time ratio at or above 1.0x.
- Peak memory below 10 GiB.
- Zero lost records.
- Passing descending-propagation evidence.
- Required sensing, body, and recording components active.

The current reduced-circuit preflight measurements are:

| Circuit | Measured ratio | Peak memory | Lost rows | Result |
|---|---:|---:|---:|---|
| 500 neurons | 0.1742x | 0.816 GiB | 0 | Failed speed preflight |
| 1,000 neurons | 0.1625x | 0.902 GiB | 0 | Failed speed preflight |
| 2,000 neurons | 0.1546x | 0.929 GiB | 0 | Failed speed preflight |
| 5,000 neurons | 0.1242x | 1.000 GiB | 0 | Failed speed preflight |

Because the one-second preflights were below real time, the five-minute soak tests were correctly skipped.

### 5.2 Complete-brain offline mode

The short Brian2 NumPy complete-brain worker exists and can run when the pinned upstream model and downloaded data are present. It is not an embodied simulation and is limited to very short millisecond presets.

### 5.3 Exact Kaggle mode

The current working tree contains a substantial prototype, but there is no checked-in exact-equivalence report and no validated exact P100 result. The capability layer therefore reports the Kaggle backend as unverified.

### 5.4 Embodied Kaggle mode

No real FlyGym/MuJoCo embodied Kaggle qualification report exists. No claim should be made that the complete brain currently controls the fly body on Kaggle.

## 6. What is missing

### 6.1 A reproducible local development and test environment

#### Current problem

The repository's `.venv` and `.venv-genn` environments are currently unusable on this machine. Their configured interpreter targets are missing or inaccessible. The available base Python interpreter can perform syntax checks but does not contain NumPy, Brian2, PyArrow, PyGeNN, FastAPI, FlyGym, or the rest of the project dependencies.

#### Why this blocks progress

Without a working environment, the project cannot reliably:

- Run the full automated test suite.
- Compile and exercise the local PyGeNN backend.
- Compare Brian2 and GeNN output.
- Start the dashboard for end-to-end verification.
- Validate that API changes did not break existing behavior.
- Reproduce physics, vision, and recorder benchmarks.

#### Required completion work

1. Rebuild `.venv` against an installed, supported Python interpreter.
2. Rebuild `.venv-genn` against a PyGeNN-compatible Python version and compiler.
3. Install pinned dependencies from the repository lock/requirements files.
4. Run setup verification and record exact dependency versions.
5. Run the complete test suite from a clean process.
6. Preserve generated environments in `.gitignore`.

#### Exit criterion

Both the normal and GeNN test commands complete reproducibly, with failures attributable to code rather than environment damage.

### 6.2 Exact Brian2-versus-GeNN scientific equivalence

#### Current problem

The shared constants, recording lifecycle, deterministic schedules, and preliminary parity tests exist, but no authoritative equivalence report has been produced.

#### Required tests

The following deterministic cases must run against both Brian2 and GeNN:

1. Rest-state stability.
2. Membrane and conductance decay.
3. One forced threshold crossing producing exactly one spike.
4. Excitatory recurrent transmission.
5. Inhibitory recurrent transmission.
6. Exactly 18 timesteps of recurrent delay.
7. Exactly 22 timesteps of refractory behavior.
8. Input delivery during refractoriness being discarded rather than deferred.
9. Outgoing-neuron lesion behavior.
10. Two consecutive recording windows containing only their own spikes.
11. A real 500-neuron circuit run for one second with identical deterministic sensory and background schedules.

#### Comparison contract

- Spikes must match as exact `(integer timestep, FlyWire ID)` pairs.
- Boundary membrane and conductance state must remain within `1e-9 mV` maximum absolute error.
- Selected descending rates and neuropil proxies must use exact spike counts.
- The schedule, circuit, constants, state results, and report must be hashed.
- Repeated runs with the same inputs must produce the same report hash.
- A mismatch must produce a preserved failed report and must block Kaggle promotion.

#### Known implementation risks requiring verification

- PyGeNN 5.4 custom-model API compatibility has not been demonstrated locally.
- The precise external-input scheduling phase relative to GeNN threshold evaluation must be confirmed against Brian2.
- Refractory decrement and threshold ordering must be confirmed timestep by timestep.
- GeNN spike timestamps must be verified rather than adjusted only from assumed API semantics.
- `uint32` counter behavior must be tested across multiple drains and potential wraparound boundaries.
- Boundary-state reads must be proven to pull current device state.

#### Exit criterion

A checked-in, passing equivalence report binds the current code, constants, circuits, and deterministic schedules to exact spike and state results.

### 6.3 A production-valid exact Kaggle notebook

#### Current problem

The exact Kaggle notebook and submission client are prototypes. Several concrete defects or incomplete behaviors remain:

1. The accepted API duration (`10`, `60`, or `300` seconds) is not yet reliably passed into the probe's simulated schedule. The current probe constructs its baseline from a fixed number of windows.
2. The polling implementation performs only three short status attempts. A GeNN build and P100 run can exceed this period, causing a healthy job to be reported as timed out.
3. The default kernel identifier is not guaranteed to contain the required Kaggle owner/slug form.
4. The Kaggle SDK is not declared and installed as a project dependency or documented optional dependency.
5. Kernel-version identity, private URL, nonce, and job ID are not yet bound into one authoritative simulation report at simulation start.
6. The proof file is appended as a notebook cell rather than being a native input to every stage of the simulation.
7. The current exact probe has not been executed against the targeted PyGeNN 5.4 CUDA environment.
8. No downloaded exact report exists under `config/`.
9. CPU RAM, GPU memory, p50/p95/p99 control-window timing, and three-repetition statistics are not fully implemented in the exact report.
10. The probe does not yet implement the required one-second warm-up followed by three ten-second timed repetitions without recompilation.
11. Background activity and sensory schedules must be deterministic and hashed for scientific equivalence; independent device random-number generators cannot be compared directly.

#### Required completion work

- Parameterize duration and seed through a signed/hashed job-request manifest.
- Use one private kernel slug and capture the resulting kernel version.
- Poll the same submission until a terminal state using bounded exponential backoff and a realistic overall timeout.
- Retry status and download transport operations only; never automatically submit a second GPU run.
- Capture a safe log tail on terminal failure without exposing credentials.
- Run exact equivalence on the P100 before full-graph timing.
- Measure baseline, 150 Hz stress, recording, and DNp09/DNa02 decoding stages.
- Collect distribution statistics, CPU RAM, GPU memory, spike volume, and output size.
- Require counter equality, valid timestamps, graph counts, dataset hashes, recurrence hash, job ID, and nonce.
- Save only the concise validated report in `config/`; keep large Parquet outputs outside Git.

#### Exit criterion

A locally validated report demonstrates that the exact full graph builds and loads in double precision, records losslessly, fits GPU/storage/quota limits, and reports its sustained real-time ratio honestly.

### 6.4 Complete Kaggle batch API and replay product

#### Current problem

The API schema and initial replay endpoint exist, but the feature is not complete as a user-facing product.

#### Missing backend work

- Mocked tests for authentication failure, quota exhaustion, unavailable GPU, submission failure, status interruption, stale output, malformed reports, hash mismatch, invalid schema, oversized output, and download interruption.
- Persistence or recovery behavior for jobs when the local API process restarts.
- A robust terminal error manifest including the safe log tail.
- Accurate measured/projected progress instead of status-attempt-derived estimates.
- Verification that the one-worker rule covers all local and Kaggle states.
- A checked-in exact report that allows `verified: true` only when its recurrence/model hashes match current code.
- A documented SDK installation path using Kaggle's standard credential directory.

#### Missing replay work

- A stable replay-frame schema rather than returning raw Parquet rows directly.
- Per-window rates and neuropil activity in addition to spikes.
- Indexing or row-group-aware paging for large five-minute outputs.
- Replay metadata containing simulated time, stage, seed, and manifest identity.
- UI controls to select the Kaggle backend, submit 10/60/300-second jobs, monitor them, and replay completed results.
- Replay timing controls such as play, pause, speed, seek, and current simulated time.
- Clear UI labeling distinguishing recorded replay from a live simulation.
- Body and camera replay only after an embodied result has passed validation.

#### Exit criterion

A mocked test suite proves all state transitions and validation failures, and a completed real job can be paged and replayed locally without being mistaken for live control.

### 6.5 Real embodied execution on Kaggle

#### Current problem

The preliminary Kaggle result is neural-only. It does not contain the production camera, feature extractor, encoder, decoder, actual FlyGym body, 0.1 ms physics loop, IPC boundary, or production recorder.

#### Required cumulative stages

1. Exact full-graph GeNN brain with deterministic synthetic sensory schedules.
2. Stage 1 plus real bilateral FlyGym compound-eye rendering and feature extraction.
3. Stage 2 plus the production sensory encoder.
4. Stage 3 plus DNp09/DNa02 decoding.
5. Stage 4 plus the actual FlyGym/MuJoCo fly and 500 physics steps per control window.
6. Stage 5 plus the production lossless recorder and production IPC messages.

Each stage must run after warm-up for three ten-second diagnostic repetitions. Marginal component cost should be calculated from cumulative stage differences.

#### Required validation

- Headless MuJoCo EGL works on the target Kaggle image.
- Production camera resolution and frame caching are used.
- Camera features match existing pixel/reference tests.
- Body state remains finite.
- Contact and penetration checks pass.
- Gait alternation remains valid.
- Neural output causally affects motor output.
- Disconnecting neural output produces neutral commands.
- Recorder backpressure blocks rather than drops.
- Host RAM remains below 10 GiB.
- GPU memory remains below 14 GiB.

#### Final qualification

If diagnostic stages pass, run three five-minute seeds. Embodied real-time status requires every seed to satisfy:

- Overall ratio at least 1.0x.
- p95 control-window time at or below 50 ms.
- Zero dropped or duplicated records.
- Valid camera, physics, and motor-causality checks.
- Host RAM below 10 GiB.
- GPU memory below 14 GiB.

If correctness passes but speed fails, the outcome remains **offline embodied batch plus replay**. If real FlyGym rendering or physics cannot run on Kaggle, the embodied stage is **blocked**; a placeholder body or synthetic camera cannot be substituted.

### 6.6 Real-time interaction versus Kaggle batch execution

#### Current problem

Kaggle is a batch notebook service. It is not a persistent low-latency controller for a browser running on the local machine.

Even if the neural kernel executes faster than real time, the following cannot be assumed:

- A local camera frame can be sent to Kaggle every 50 ms.
- Kaggle can return a motor command before the next 50 ms deadline.
- A notebook remains persistently available as a server.
- Submission, startup, compilation, queueing, and download latency are negligible.

#### Supported product interpretation

Kaggle can support:

```text
Submit complete experiment -> run remotely -> download -> validate -> replay locally
```

It cannot support the current definition of:

```text
Local browser changes environment -> remote brain responds within 50 ms -> local body moves
```

If low-latency complete-brain interaction is an absolute requirement, the project will eventually need an attached local GPU or a persistent GPU service with a real streaming protocol. That would change the current zero-cost and Kaggle-only constraints.

### 6.7 Visualization gaps

#### Current implementation

The dashboard already has a useful live spike raster and neuropil activity heatmap.

#### Missing for a richer brain visualization

- A fixed anatomical layout rather than sorting the 20 most active regions each frame.
- Left/right anatomical positioning and stable region identity across frames.
- A full-region legend, scale, and units.
- Absolute versus normalized activity display modes.
- Replay-aware time controls.
- Selection of a region to inspect contributing neurons and spikes.
- Three-dimensional neuropil meshes, if true anatomical visualization is desired.
- Neuron morphology or connectome-edge visualization, if desired.
- Performance limits for rendering the full graph without overwhelming the browser.

The phrase "brain regions moving" should be defined carefully. The present scientifically defensible behavior is **regions changing color or intensity as their activity changes**. Anatomical tissue motion is not part of the model.

### 6.8 Environment and behavior gaps

The current threat object is configurable but limited. A more complete predator experiment would require:

- Multiple threats.
- Independent threat state and trajectories.
- Collision/contact behavior where scientifically justified.
- Policies that respond to the fly rather than only following predefined trajectories.
- Reproducible predator seeds and event manifests.
- Clear separation between visual looming stimulus and physical predator contact.

Additional behavioral limitations include:

- Walking only; no flight implementation.
- A high-level VNC/leg-pattern proxy rather than a VNC neural model.
- No claim that the selected descending-neuron decoder is a complete motor-control model.
- Limited evidence-controlled sensory populations rather than complete peripheral sensory coverage.

### 6.9 Documentation and delivery gaps

The current uncommitted prototype spans many files and is not divided into the planned evidence-gated commits.

Required delivery work:

1. Restore and run the test environments.
2. Review the working-tree diff for accidental or conflicting changes.
3. Commit recording/equivalence only after its report passes.
4. Commit the exact Kaggle report only after local validation.
5. Commit offline submission/replay only after mocked and real API tests pass.
6. Commit embodied qualification only with the final decision report.
7. Update README, architecture, API, testing, deployment, and database documentation to match actual behavior.
8. Remove or clearly label historical claims that refer only to the upstream Euler feasibility probe.

## 7. Required tests not yet demonstrated

### 7.1 GeNN recording tests

- Forced spike produces exactly one recorded row.
- Consecutive windows contain no duplicates or stale rows.
- Counter delta equals rows in every window.
- Wrong control-window size is rejected.
- Invalid timestamps are rejected.
- Counter integrity failure is terminal.

### 7.2 Equivalence tests

- Rest and decay.
- Threshold crossing.
- Excitatory and inhibitory connections.
- Exact recurrent delay.
- Refractory input discard.
- Lesion behavior.
- 500-neuron one-second deterministic schedule.
- State tolerance at every 50 ms boundary.
- Repeatable artifact hashes.

### 7.3 Kaggle client tests

- SDK unavailable.
- Authentication failure.
- GPU/quota unavailable.
- Submission fails before a job is created.
- Status polling experiences transient errors.
- Remote job fails.
- Output download experiences transient errors.
- Job ID or nonce is stale.
- Dataset, graph, or recurrence hash mismatches.
- Parquet schema or row count is malformed.
- Counter equality fails.
- Output exceeds configured storage limits.
- Credentials and full logs are never exposed.

### 7.4 API tests

- Existing Brian2 offline requests remain backward compatible.
- Backend/duration combinations are validated.
- Kaggle states transition correctly.
- Only one brain worker is active.
- Replay pagination is stable at page boundaries.
- Invalid cursor and limit values fail correctly.
- Incomplete jobs do not expose unvalidated replay.
- Large FlyWire IDs remain lossless in JSON.

### 7.5 Embodied and recorder tests

- Production camera reference checks.
- Finite body state.
- Contact and penetration limits.
- Gait alternation.
- Neural motor causality.
- Neutral disconnected output.
- Recorder backpressure blocks.
- Writer failure prevents successful completion.
- No row loss or duplication over five minutes.

## 8. Recommended completion roadmap

### Gate 0: restore reproducibility

**Deliverables**

- Working `.venv` and `.venv-genn` setup scripts.
- Complete dependency/version report.
- Passing existing non-GeNN tests.
- Reproducible PyGeNN import and minimal model build.

**Promotion rule:** No scientific backend work is promoted while the environment prevents tests from running.

### Gate 1: lossless recording and exact equivalence

**Deliverables**

- Verified fixed-window recording implementation.
- Complete deterministic parity suite.
- Passing tiny- and 500-neuron cases.
- Hashed equivalence report, including failures if any.

**Promotion rule:** Any spike mismatch or boundary-state error blocks Kaggle exact execution.

### Gate 2: exact complete-graph Kaggle qualification

**Deliverables**

- Correctly parameterized private notebook.
- Valid P100 exact-equivalence stage.
- Baseline, stress, recording, and decoding measurements.
- Memory, latency-distribution, storage, and quota report.
- Strictly validated local report under `config/`.

**Promotion rule:** Graph, hash, recording, memory, storage, and quota gates must all pass. Real-time neural status requires sustained ratio at least 1.0x.

### Gate 3: offline submission and replay product

**Deliverables**

- Robust Kaggle SDK client.
- Complete mocked failure suite.
- Valid job state machine.
- Stable replay-frame schema.
- Browser submission, monitoring, and neural replay controls.

**Promotion rule:** Unvalidated output can never be replayed as accepted scientific data.

### Gate 4: real embodied Kaggle benchmark

**Deliverables**

- Real EGL camera and FlyGym/MuJoCo execution.
- Production encoder, decoder, IPC, and recorder.
- Cumulative stage timings.
- Three five-minute seeds if diagnostics pass.
- Final qualification decision.

**Promotion rule:** Failure to run the real camera/body is reported as blocked, not replaced with a placeholder.

### Gate 5: product-mode decision

Possible outcomes:

1. **Offline neural batch plus replay:** exact brain passes, embodiment is absent or blocked.
2. **Offline embodied batch plus replay:** scientific and embodied checks pass, but control windows are slower than real time.
3. **Qualified embodied real-time mode:** all five-minute runs pass overall and p95 timing, lossless recording, memory, camera, physics, and causality requirements.
4. **Persistent-service redesign:** selected only if interactive complete-brain remote control is required and Kaggle batch semantics are insufficient.

## 9. Minimum definition of done for the requested product

The user's requested product can be considered complete when all of the following are true:

- A user can launch an experiment from the dashboard.
- A real FlyGym/MuJoCo fly is used.
- The experiment uses either a clearly labeled reduced brain or the validated complete brain.
- Temperature, odor, and threat parameters can change during a supported interactive run, or be scheduled in an offline batch.
- The neural response causally controls forward and steering output.
- The fly and environment are visualized.
- Spikes and stable-layout neuropil activity are visualized.
- Offline results are clearly labeled as replay.
- Every scientific row is recorded without silent loss.
- The exact model, seed, schedules, sources, and hashes are recorded.
- The selected execution mode has passed its documented qualification gate.
- Claims distinguish reduced versus complete brain, live versus replay, neural-only versus embodied, and activity proxy versus biological measurement.

## 10. Immediate next actions

The shortest defensible path from the present repository to a working complete-brain demonstration is:

1. Repair the Python environments and run the current test suite.
2. Fix any PyGeNN 5.4 API or timestep-ordering failures exposed by the parity tests.
3. Produce and check in the exact Brian2-versus-GeNN equivalence report.
4. Correct duration propagation, polling, kernel identity, and measurement collection in the Kaggle batch prototype.
5. Run the exact full-graph P100 gate and validate the downloaded artifacts locally.
6. Finish neural replay in the browser.
7. Add the real FlyGym camera/body stages on Kaggle.
8. Decide from measured evidence whether the deliverable is offline embodied replay or qualified real-time embodiment.

Until steps 1-5 pass, the most important engineering rule is to preserve the current guardrails: keep Brian2 as the reference, keep live mode locked, keep Kaggle labeled offline-only, and reject any output whose identity or scientific hashes cannot be validated.

## 11. Evidence and source index

The principal checked-in evidence and implementation references are:

- [`README.md`](README.md): stated scope, implemented features, and current high-level status.
- [`config/benchmarks.json`](config/benchmarks.json): reduced-circuit live preflight results.
- [`config/kaggle_full_graph_feasibility.json`](config/kaggle_full_graph_feasibility.json): preliminary full-graph P100 feasibility evidence.
- [`config/causality_report.json`](config/causality_report.json): deterministic sensory-to-descending causality result.
- [`config/physics_timestep_benchmark.json`](config/physics_timestep_benchmark.json): physics timestep validation.
- [`config/vision_benchmark.json`](config/vision_benchmark.json): visual-feature validation.
- [`docs/SCIENTIFIC_MODEL.md`](docs/SCIENTIFIC_MODEL.md): scientific model definitions and limitations.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): process and component architecture.
- [`docs/API.md`](docs/API.md): current local API contract.
- [`docs/TESTING.md`](docs/TESTING.md): test and benchmark interpretation.
- [`FREE_COMPUTE_FEASIBILITY.md`](FREE_COMPUTE_FEASIBILITY.md): zero-cost complete-graph feasibility rationale.
- [`src/flybrain/`](src/flybrain): application implementation.
- [`tests/`](tests): automated contract, recording, integration, feasibility, and prototype GeNN tests.

---

**Bottom line:** the project has already built most of the machinery needed for a parameterized fly experiment and has shown that complete-brain GPU computation is affordable on Kaggle. What remains is to prove exact neural equivalence, make the Kaggle batch path operational and testable, run the real embodied loop rather than a neural-only probe, and promote only the execution mode supported by the resulting measurements.
