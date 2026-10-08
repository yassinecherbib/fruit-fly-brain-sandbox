# Scientific model and evidence boundaries

## Snapshot and evidence registry

The runtime is pinned to the female adult fly FAFB snapshot **v783**. `config/populations.json` is the authoritative registry for sensor and descending-output populations. It records FlyWire IDs, official soma side, type, role, confidence, selection query, source hash, and citations.

| Registry population | Count | Runtime role |
| --- | ---: | --- |
| `visual_walking` | 179 | LC9 bilateral object-contrast proxy input |
| `visual_threat` | 104 | LC4 looming/threat input |
| `attractive_odor` | 68 | bilateral DM1/Or42b odor input |
| `temperature_warm` | 7 | VP2 warming input |
| `temperature_cool` | 9 | VP3 cooling input |
| `descending_forward` | 2 | bilateral DNp09 forward initiation |
| `descending_steering` | 2 | bilateral DNa02 right-minus-left steering |

There are 371 distinct evidence seeds. `EvidenceRegistry.validate()` rejects wrong snapshots, empty enabled populations, duplicate IDs across populations, invalid sides, and wrong counts for required populations.

## Reduced circuit construction

`scripts/build_circuits.py` creates nested deterministic candidates with 500, 1,000, 2,000, and 5,000 neurons. The builder starts with all evidence seeds, retains weighted edges with at least five synapses, preserves signed neurotransmitter direction and recurrent edges, searches sensory-to-DNp09/DNa02 paths up to four hops, then adds strongly connected boundary neurons until the requested size. Weighted degree and root ID provide deterministic tie breaking. Each compressed JSON circuit stores edge arrays, region weights, seed IDs, path metadata, and the snapshot.

These circuits are evidence-preserving research candidates, not a claim that the complete 138,639-neuron v783 graph has been reduced without scientific loss.

### Separate flight experiment

`config/populations_flight.json` preserves the walking populations and adds 22
HS/VS1–8 visual-motion cells, 2 DNp01 giant fibers, and 25 DNg02 cells: 420 seeds.
`circuit_flight_500.json.gz` retains every seed and the same edge/transmitter rules,
with path selection directed toward the flight outputs. Walking artifacts are
unchanged. Flight can also use the complete FAFB graph.

Flight uses native flybody eye cameras and MuJoCo ellipsoid wing aerodynamics,
with explicit analytic wing-pattern motor and pixel-to-rate proxies. DNp01
opens a 0.5 s flight bout; DNg02 modulates power and contralateral wing stroke
amplitude. DNg02 alone cannot initiate. The body is released at 3 mm with zero
velocity; no body trajectory or extra lift force is imposed. This does not
simulate a leg-powered ground launch. Neither sustained stable flight nor
biological VNC/muscle dynamics is qualified. See [flight specification](FLIGHT_MECHANISM.md).

## Sensory pipeline

The world-to-brain boundary accepts normalized `SensoryFrame` values only.

### Vision

The FlyGym body contains a non-colliding dark mocap sphere as a visual threat. Its position is used to place the object in MuJoCo and to render bilateral raw RGB camera frames. `CompoundEyeSensor.observe_camera()` samples a 24×32 grid per eye before grayscale conversion, computes luminance, frame change, centroid motion, and dark-area expansion, and returns normalized values. Threat coordinates are not passed to the encoder.

The v3 encoder additionally supplies LC9 with peak tile pixel contrast pooled by official side. This repairs the missing LC9→DNp09 walking input. The pixel-to-rate transfer is a declared, uncalibrated proxy; see [Walking repair](WALKING_REPAIR.md) for its formula and measured controls. Historical scalar runs retain their original input populations.

### Odor

`EnvironmentState` evaluates a deterministic Gaussian-like field with source type/position, radius, intensity, diffusion, temporal decay, and elapsed time. It samples concentration at two lateral antenna positions. `SensoryEncoder` receives left/right concentration, not source coordinates.

### Temperature

Uniform temperature above 25 °C drives VP2; below 25 °C drives VP3. Temperature is not a direct motor, body, or physics input.

## Shared Brian2/PyGeNN recurrence

`PersistentBrian2Brain` creates a persistent Brian2 network once per worker and advances it in control windows. Its LIF equations are:

```text
dv/dt = (v0 - v + g) / membrane_time_constant
dg/dt = -g / synaptic_time_constant
```

Current defaults are 0.1 ms timestep, 20 ms membrane constant, 5 ms conductance constant, 2.2 ms (22-step) refractory period, 1.8 ms (18-step) recurrent delay, -52 mV reset/rest, -45 mV threshold, signed weight `0.275 mV × synapse_count`, sensory input up to 150 Hz, and 2 Hz background input. Input arriving during refractory is discarded. State comparisons use the explicitly hashed post-integration/pre-synaptic-delivery phase and float64 precision.

`exact_recurrence.py` is the shared parameter manifest. Reduced local work uses Brian2 Cython/NumPy; complete GPU work uses `PersistentGeNNBrain`. `config/genn_equivalence_report.json` covers rest/decay, forced threshold, excitation/inhibition, exact delay/refractory behavior, refractory discard, lesions, consecutive recording windows, and a deterministic 500-neuron/one-second circuit. Exact scientific identity is the multiset of `(integer timestep, FlyWire ID)` pairs plus boundary state within `1e-9 mV`.

## Complete graph and embodied loop

The complete NPZ contains all 138,639 v783 neurons and 15,091,983 weighted directed edges plus compact weights for 79 neuropils. It is not committed to Git. Production advances the real closed loop in 50 ms windows:

```text
FlyGym bilateral camera → feature extraction → evidence encoder
→ complete float64 GeNN brain → DNp09/DNa02 decoder
→ FlyGym hybrid VNC/leg-pattern proxy + MuJoCo → lossless recorder
```

Both neural and physics timesteps remain 0.1 ms (500 each per window). Timed environment patches change temperature, odor, or the configured threat deterministically. Qualification records camera content hashes/references, environment/sensory state, spikes, output rates, neuropil proxies, motor/body state, contacts, gait, resource use, and provenance. No synthetic camera or kinematic body is accepted by the production constructor.

## Motor bridge

The decoder computes:

```text
forward = mean(DNp09 rates) - 2 Hz baseline
turn    = mean(right DNa02 rates) - mean(left DNa02 rates)
```

It applies a 1 Hz deadband, gains (`0.035` forward and `0.025` turn), clipping to `[-1, 1]`, and `walk`/`stand` selection. A disconnected brain returns a neutral command. `FlyGymVNCProxy` converts this high-level signal into left/right locomotion-controller inputs. It does not simulate VNC neurons or individual leg motor neurons.

## Physical validity

Production uses the official/pinned 0.1 ms MuJoCo timestep (500 physics steps per 50 ms control window). The physics validation report found no relaxed timestep from 0.25 to 2 ms that passed all trajectory, contact, gait, penetration, finite-state, and velocity checks. Larger values require an explicit experimental flag and are excluded from live qualification.

## What the measurements mean

- The causality report proves that paired deterministic sensory drives change descending spike counts through retained paths. It is a model connectivity result, not a biological behavior claim.
- Neuropil values are synapse-weighted firing-rate proxies, not calcium imaging.
- Body movement is a hybrid VNC/leg-pattern proxy, not a complete VNC model.
- A real-time ratio is simulated seconds divided by wall seconds. A value below 1 cannot safely drive a real-time body.
