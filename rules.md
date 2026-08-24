# Rules for coding agents

This repository is a local scientific instrument, not a conventional demo app. Preserve reproducibility, physical validity, and data integrity before optimizing for appearance or throughput.

## 1. Establish the current truth first

- Read the relevant implementation, configuration, tests, and existing reports before changing behavior.
- Treat executable code and committed manifests as the source of truth. Treat prose as a description that may be stale until checked against code.
- Distinguish the following modes in every change and report:
  - reduced live mode: camera + Brian2 reduced circuit + decoder + FlyGym/MuJoCo + recording;
  - complete-v783 offline mode: full neural model, no body coupling;
  - feasibility probes: measurements that are not production backends.
- Never describe a proxy as a biological model. The body is a FlyGym hybrid VNC/leg-pattern proxy, and neuropil values are synapse-weighted activity proxies rather than calcium measurements.

## 2. Preserve scientific boundaries

- Keep the FAFB snapshot at v783 unless a deliberate migration is being performed.
- Preserve the dataset hashes, source commits, official neuron sides, population counts, and circuit metadata. If inputs change, regenerate and review the manifests rather than silently editing hashes.
- The motor bridge may consume neural output only. Never pass threat coordinates, odor-source coordinates, or a scripted policy directly to the decoder or body.
- A disconnected brain must produce neutral forward/turn commands and `stand` gait.
- Do not call a run real time unless it has passed the actual qualification policy: at least 300 simulated seconds, ratio ≥1.0, peak memory below 10 GB, zero lost records, and descending output spikes.
- Do not remove or weaken a guard merely to make the dashboard start.

## 3. Preserve physical validity

- Production MuJoCo timestep is the validated 0.1 ms reference. It is not an arbitrary tuning knob.
- Any relaxed timestep requires an explicit experimental flag, comparison against the 0.1 ms reference, and checks for finite state, contacts, penetration, gait alternation, trajectories, and joint velocities.
- A simulation that runs faster but produces bad contacts, ground penetration, jitter, or implausible gait has failed.
- Keep FlyGym's camera placement, fisheye behavior, scene masking, and threat semantics intact unless a fidelity benchmark proves equivalence.

## 4. Preserve recording integrity

- Scientific rows must never be silently dropped, sampled, overwritten, or coalesced.
- The recorder's bounded queue and producer backpressure are intentional. If the writer cannot keep up, blocking is preferable to loss.
- Writer, Parquet conversion, disk, or manifest errors must make the run fail visibly; do not report success with incomplete data.
- `finish()` must drain and join the writer before writing a successful final manifest.
- Include seeds, dataset/circuit hashes, source commits, calibration, backend, capabilities, performance, warnings, and produced files in new result formats.

## 5. Profile performance honestly

- Use strict cumulative measurements when attributing cost: brain-only → brain + real camera/features → +MuJoCo → +recording.
- Do not use isolated camera or physics tests to claim a full-loop speedup. Preserve the same process boundaries and IPC when the production path has them.
- Record mean, standard deviation, p95, peak memory, and telemetry/recording loss at every stage.
- Do not optimize by changing the scientific timestep, dropping recording, removing sensors, bypassing the decoder, or moving work to a fake in-process path without clearly labeling the experiment.
- The current optimized profile shows physics and Brian2 are the dominant costs; camera extraction and Parquet writing have already received targeted optimizations. Verify before spending effort on a presumed bottleneck.

## 6. Keep resource and concurrency limits

- Only one live or offline brain worker may load at a time.
- Preserve the combined-process 10 GB soft limit and 12 GB hard stop.
- Do not introduce an unbounded queue, unbounded cache, or retry loop that can grow memory against the guard.
- Treat full-graph output volume as a first-class resource. Project spike rows and compressed bytes before starting long experiments.

## 7. Respect the runtime and repository layout

- The verified environment is Windows x86-64 with Python 3.14.6 and the exact lock file. Do not casually change versions or replace the lock with unconstrained installs.
- Brian2 Cython requires a working MSVC/Windows SDK environment. NumPy is the CPU fallback; CUDA is disabled by the current policy.
- Dataset files and run outputs belong under the configured data root, not in Git.
- Preserve the loopback-only server boundary. Do not bind to `0.0.0.0`, add remote access, or expose the API without implementing authentication, authorization, and an explicit security review.
- There is no database, durable job queue, hosted deployment, or LLM integration. Do not document or test one as if it exists.

## 8. Change and verification discipline

- Make the smallest change that proves the intended behavior; avoid broad rewrites of scientific code without a baseline measurement.
- Add or update tests for contracts, invariants, and failure modes before relying on a new behavior.
- For performance or scientific changes, update the corresponding JSON report and explain the acceptance criteria and limitations.
- Run at least the focused tests first, then the full suite. Run native FlyGym/MuJoCo checks when the changed path requires them.
- Use `git diff --check`, inspect the final diff, and report any test that could not run because data, compiler tools, or native dependencies are unavailable.
- Never use destructive Git commands such as `git reset --hard` or `git checkout --` to discard user work without explicit approval.
- Commit and push only when the user requests it or the task explicitly includes release/publishing.

## 9. Communication requirements

Every handoff should state:

1. what changed;
2. what was verified;
3. what remains unavailable or unproven;
4. whether results are reduced, complete offline, proxy, or production-qualified;
5. the commit/remote status if a commit was requested.

When a requested optimization conflicts with correctness or the zero-loss guarantee, explain the trade-off before implementing it.
