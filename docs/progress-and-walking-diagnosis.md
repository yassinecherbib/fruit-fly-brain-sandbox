# Progress repair and walking diagnosis

The pre-edit checkpoint `a4bd5b4` was pushed to the approved repository and branch before this repair. `AGENTS.md` preserves that working agreement.

## Frozen-looking local run

The reported local Cython run `20261007T222147Z-68515413` reached its first 50 ms simulation frame after 318 wall-clock seconds. It recorded 330 spikes. The application had labelled the worker Running before camera setup and deferred compilation finished, discarded startup details, and displayed rendering FPS without visible recording progress.

The repair keeps the worker Initializing until a completed neural and physics window exists, retains named startup stages, reports wall-clock elapsed time, exposes captured frames and spikes, and publishes pause/resume/stop status even when no new frame is generated. Recordings flush after the first frame and periodically in wall time. Refresh recovers an active run and its configuration. NumPy is the browser default to avoid Cython compilation; both use the existing scientific timestep and recurrence.

Compiler discovery also stalled inside setuptools' repeated `vcvarsall`/`vswhere` calls. After verifying the loaded compiler, headers, and library environment, the toolchain now asks distutils to reuse that SDK. The deterministic native Cython integration regression passed with actual `cl.exe` compilation after this change.

Native UI verification run `20261007T224132Z-c3aeebaf` advanced to 1.10 simulated seconds. Pause, refresh recovery, resume, and stop succeeded. Its final manifest reports 22 frames, 7,911 spikes, zero lost records, and 1.03 GB peak memory. Parquet row counts match the final spike count. This was a stopped verification run, not a completed five-second qualification.

Native Cython run `20261007T225650Z-b64d9d0a` completed its requested 0.10 simulated seconds with two frames, 715 spikes, zero lost records, and 1.09 GB peak memory. Execution took 105.97 wall seconds before recording finalization. Startup is still slow; this verifies completion and recording integrity, not real-time performance.

## Full-brain recording visibility

The verified Kaggle v4 recording contains 200 embodied frames and 7,736,917 spikes over ten simulated seconds. The scientific replay remains unchanged:

`e3c370cccbce427852b896cbdd45241f6e4681e42b68c26f7f8d66900b617e7c`

`scripts/prepare_research_preview.py` builds a separate browser derivative. It retains all measured poses and environment fields, preserves original frame and cumulative spike counts, samples only the displayed raster to at most 1,000 spikes per frame, and stores 20-frame Parquet row groups. Regional values are reconstructed from recorded rates using the matching local FAFB outgoing-synapse annotations. The manifest records both file hashes and annotation provenance. These values remain an activity proxy, not calcium measurements.

Measured local 20-frame API reads took 0.20–0.32 seconds, with all 79 annotated regional values present. The maintained anatomical plate displays its selected 20 regions. Playback controls are beside the arena; the scientific spike total is separate from the sampled raster.

## Why the fly still stands

The complete-brain record produced zero spikes in both DNp09 walking outputs; DNa02 steering outputs fired 599 and 52 times. The decoder therefore produces zero forward command and a standing gait. Neither graphics interpolation nor recording progress repairs that scientific result.

A four-cell replay driven exclusively by saved presynaptic spikes reproduces every recorded DNa02 spike timestamp and both silent DNp09 outputs. All 7,736,917 spike-index/ID mappings match the graph; pre/post indices, synapse counts, and signs match the source connectivity. With the configured 18-step axonal delay and one integration boundary, inputs arrive at integration step k+19.

| DNp09 | Peak membrane voltage | Excitatory synapse-count × spikes | Inhibitory synapse-count × spikes |
|---|---:|---:|---:|
| Left | −50.904 mV | 77,981 | 168,212 |
| Right | −50.488 mV | 101,819 | 409,575 |

Both remain below the −45 mV threshold. These are reconstruction diagnostics from recorded inputs, not directly recorded voltages. Inhibitory input dominates; its dependence on background versus sensory stimulation has not yet been isolated.

The encoder applies visual drive to LC4. The graph has zero direct LC4-to-DNp09 connections. LC9 supplies substantial excitatory input to DNp09 but receives no measured visual drive, remaining near the experimental 2 Hz background. LC9 input to P9 is supported by [Bidaye et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC9435592/); LC4 belongs to the giant-fiber looming escape pathway described by [Ache et al., 2019](https://www.sciencedirect.com/science/article/pii/S0960982219301381).

The next scientific step is a separately declared LC9-to-DNp09 positive-control experiment on the complete graph, followed by controlled background/sensory comparisons and an evidence-backed natural visual encoder. Adding LC9 has not yet been shown sufficient for walking. Do not increase background, silence inhibitory cells, or inject forward body commands to obtain a visual pass. Odor seeking, escape, and full-brain real-time operation remain unqualified.
