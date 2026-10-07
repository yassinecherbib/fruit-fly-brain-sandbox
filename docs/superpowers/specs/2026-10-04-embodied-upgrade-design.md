# Embodied interface and validation upgrade

User brief: preserve the existing FAFB sandbox and complete pipeline; implement the supplied incremental upgrade report. Existing uncommitted work must be retained. No commits or uploads are requested.

The existing BrainStep remains the recording contract. A richer NeuralOutput wraps it with arbitrary named, descending and motor populations. BrainBackend uses the existing step signature, plus reset, lesion, population_activity and close. ReducedFAFBBrain and FullFAFBBrain wrap the persistent Brian2 recurrence; a separate MaleCNS backend must identify its distinct dynamics and data provenance. MotorBackend consumes NeuralOutput only; the gait implementation is explicitly a FlyGym proxy. A VNC route must require an actual motor-to-body mapping and cannot masquerade as implemented physiology.

SensorFrontend preserves side and spatial bins derived from camera pixels. VisualField describes side, grid coordinates, luminance, change, signed motion and localized expansion. NeuralEncoder can use verified retinotopic assignments when supplied; with only official LC4 side annotations it uses bilateral population pooling and states that limitation. Existing scalar observations remain valid. No invented neuron-column mapping or environment coordinates enter motor decoding.

The new population decoder uses an exponential filter with 150 ms timescale and simulation-window duration. Re-reading one frame is idempotent; disconnect and silencing immediately neutralize affected outputs. Historical DescendingDecoder stays available for existing qualification identities. Background exclusion is explicit and recorded; historical uniform stimulation remains available for recurrence equivalence experiments.

Runtime policies: interactive_realtime retains qualification; scientific_unbounded accepts unqualified reduced or verified complete circuits, with mandatory lossless recording, unchanged 0.1 ms physics, one worker, memory limits, and explicit experimental labels. Every run records encoder/decoder/background identity and invalidates historical live qualification when behavior changes.

Validation: paired seeds (at least 30 by default), separate calibration/test seed sets, intact, no input, sensory/output/pathway lesion, directed degree-preserving edge swaps, replayed output and trivial controller. Controls share the same body and fixed criteria. Structural propagation and behavioral evidence are reported separately. Shuffling preserves edge attributes and directed degree, records achieved swaps, and fails if no nontrivial shuffle is possible. Replay is time-bound and input-independent. Trivial policies are explicit experimental controls, never production neural paths.

Full FAFB uses the compact complete graph already present; existing validated GeNN is the accelerated candidate. Full brain benchmark/qualification and MaleCNS/VNC physiological claims require data and hardware measurements, not placeholders or extrapolation.

References (architecture only; no source copying): https://github.com/comfuture/flylab ; https://github.com/alextitonis/fly.ai ; https://github.com/Lulzx/fly-brain ; https://github.com/Recluse/FLY-lab . No compatible license has been established for comfuture/flylab. The fly.ai distribution also owns the Python namespace flybrain, so it must not be installed over this project.
