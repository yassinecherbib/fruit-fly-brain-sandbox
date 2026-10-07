# Embodied upgrade implementation plan

**Goal:** Implement the supplied report incrementally in the existing sandbox.
**Architecture:** Add contracts and adapters around existing persistent models; preserve historical qualification paths explicitly. Integrate new sensory, population and motor interfaces into scientific runs.
**Tech stack:** Existing Python, NumPy, Brian2, GeNN, FlyGym, PyArrow, FastAPI.
**Spec:** ../specs/2026-10-04-embodied-upgrade-design.md
**Execution:** Native in this session; preserve dirty worktree; do not commit.

## Constraints and review focus

No motor coordinate shortcut; preserve v783 hashes, official sides, reduced circuits, 0.1 ms physics, one worker, memory guards and lossless recording. Verify duplicate-frame decoding, post-filter lesion/disconnect, blank-camera history, incompatible full graphs, and nontrivial degree-preserving shuffles.

## Tasks

- [ ] Contracts and adapters: tests/test_upgrade.py; src/flybrain/backends.py; src/flybrain/contracts.py; src/flybrain/pipeline.py. Test arbitrary output populations, brain lifecycle and neural-only gait inputs, then implement.
- [ ] Vision and filtered output: src/flybrain/sensors.py; src/flybrain/adapters.py. Test bilateral images with equal global mean, explicit spatial assignments, blank reset, filter time constants and idempotence, then implement.
- [ ] Brain background and runtime policy: src/flybrain/brain.py; src/flybrain/runtime.py; src/flybrain/api.py. Test exclusion of output stimulation, lifecycle, policy qualification and mandatory recording, then implement science mode and full-graph factory.
- [ ] Experimental controls: src/flybrain/experiments.py; scripts/run_causal_controls.py. Test degree/attribute preservation, paired seeds, lesion/replay/trivial controls, then implement recorded same-body episodes and distribution summaries.
- [ ] Model extension and benchmarking: separate MaleCNS local-artifact backend; benchmark existing Brian2/GeNN with fixed input schedules where hardware permits. Label distinct models and unsupported VNC coupling explicitly.
- [ ] Verify focused tests then complete suite; real FlyGym smoke when available; inspect diff and document measured results and remaining hardware/data limitations.
