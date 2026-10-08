# Walking repair: LC9 sensory pathway

The checkpoint before these edits is `80c0524`, confirmed on the approved
GitHub branch. The historical GPU recording and its failed walking result are
preserved.

## Diagnosis and repair

Both DNp09 neurons were silent in the historical complete-brain recording.
The original visual encoder drove LC4, while the reduced circuit builder did
not seed any LC9 neurons. All four original reduced circuits contained zero
LC9 cells. P9/DNp09 receives excitatory LC9 inputs, as shown by anatomical
reconstruction and activation experiments in
[Bidaye et al., 2020](https://doi.org/10.1016/j.neuron.2020.07.032).

The pinned FAFB v783 annotation identifies 179 LC9 cells: 87 left and 92 right.
The updated registry seeds every one in the reduced circuits, retaining the
same source annotations, signed connectivity and edge selection policy.
Existing circuits are regenerated deterministically, and their hashes change.
Old performance or qualification reports cannot qualify the new circuits.

The `spatial-bilateral-lc9-v3` encoder adds a declared LC9 sensory proxy:
within each measured camera tile, pixel standard deviation multiplied by four
is clipped to [0, 1]. The peak tile contrast on the neuron's official side
scales the existing 150 Hz maximum Poisson sensory rate. Uniform bright/dark
images and a blanked camera generate zero LC9 drive. This is an uncalibrated
object-contrast proxy. It is not an anatomical receptive-field reconstruction,
an empirically fitted LC9 response, or evidence of object pursuit.

LC4 looming, odor and temperature inputs remain separately encoded. No output
neuron receives direct visual stimulation. Forward and steering outputs remain
excluded from experimental background drive. DNp09 spikes still pass through
the 150 ms population filter and decoder to the FlyGym gait controller; MuJoCo
produces the measured movement. Disconnects and lesions retain neutral output.
The historical scalar encoder excludes LC9 to preserve its original inputs.

## Verification

The failing regression first demonstrated that LC9 was absent from the
registry/circuits and received no camera-derived input. The repaired tests
check anatomical inclusion, excitatory input/output connections, bilateral
pixel-driven rates, blanking, uniform darkness, and absence of direct output
stimulation.

An isolated 181-neuron LC9/DNp09 positive control extracted from the complete
graph, with no background, produced 17/37, 42/65 and 59/84 DNp09 spikes during
0.5 s at LC9 stimulation rates of 25, 75 and 150 Hz. This isolated control omits
the rest of the brain and is not evidence of complete-brain behavior.

The regenerated 500-neuron circuit produced zero DNp09 spikes with no LC9
input, and 33/83 at 25 Hz over one second, with the same 2 Hz experimental
background and no direct output drive. A native camera/brain/FlyGym/MuJoCo
episode then moved 9.52289 mm over one simulated second, recorded 30,311
spikes and 20 frames, and remained finite with minimum contact distance
−0.004271 mm. This standalone smoke took 44.46 s; the matched seed-23
control episode took 39.46 s. Both are slower than real time.

`scripts/verify_walking.py` records matched native intact, no-input, LC9-lesion
and output-lesion episodes across specified seeds. Its fixed acceptance gates
require intact forward spikes, walking frames, ≥1 mm displacement, finite
physics, body height >0.2 mm, penetration <0.03 mm and zero recording loss.
Controls require zero forward spikes/commands and <0.1 mm displacement.
The summary is an exploratory functional regression. Biological walking,
natural object pursuit, full CNS physiology and five-minute real-time
qualification require separate evidence.

Recordings stay under ignored `runs/`; only the compact result summary and
source/configuration changes are committed.

The three paired reduced seeds (23, 24, 25) all passed: intact displacement
was 9.26–9.52 mm, with 284–287 forward-output spikes; no-input, LC9-lesion and
output-lesion controls had zero forward spikes/commands and 0.049–0.090 mm
of settling movement. All 12 recordings had zero loss.

A native one-second complete 138,639-neuron/15,091,983-edge episode at seed
23 also walked 4.47996 mm, with finite physics and minimum contact distance
−0.007197 mm. It took 178.01 s. This one-seed functional result is not a
complete-brain behavioral qualification. `config/walking_repair_report.json`
contains the measured summary and artifact hashes.

The GPU qualification gate now compares the registry, encoder, decoder,
background policy, filter timescale, runner and model source hashes. Each
qualification primary/repeat pair and all three seeds must share one model
identity. The persistent worker explicitly selects the v3 scientific path;
historical encoder qualifications cannot enable it.

Model identities canonicalize registry JSON and normalize source CRLF to LF
so equivalent Windows/Linux checkouts match. Raw recording and artifact
hashes remain unchanged. The GPU runner captures its identity before
simulation and stores it in both calibration and the result.
