# 3D observation and full-brain GPU research runs

The arena uses pinned FlyGym 2.1 / MuJoCo 3.9 meshes and each geometry's measured world transform. Drag or use arrow keys to rotate the view, scroll or use +/- to zoom, and choose Oblique, Top or Overview. Rendering never synthesizes a walking cycle. Old recordings without geometry transforms cannot show an animated 3D body.

The display FPS is measured by the browser renderer. Pose updates and simulation speed are separate measurements. Repeated identical websocket snapshots do not count as new simulation frames. Standing, delayed updates and completed/paused runs have explicit status text.

Pursuit follows a persistent world position at the configured speed; approach advances along its original heading. Contact is detected across the whole movement segment, including a fast crossing within a control window. Contact is a recorded visual-stimulus overlap event. The target remains non-colliding in MuJoCo; there is no biological predator or force model.

`scripts/build_kaggle_embodied_notebook.py` packages an explicit source/configuration allowlist for a private Kaggle experiment. The notebook installs pinned FlyGym and GeNN, verifies CUDA recurrence against Brian2, checks the complete 138,639-neuron / 15,091,983-edge graph, and runs the measured sensory/brain/body loop with 0.1 ms neural and physics steps. It keeps weak edges and signed inhibition. This compact graph omits neuropil annotations; its regional activity is unavailable.

The GPU connection layout uses stored CSR offsets and targets, with one kernel weight per original edge. Procedural traversal removes the large padded sparse allocation without pruning, rescaling or approximating the recurrence. It requires CUDA; GeNN's single-threaded CPU backend does not support procedural connectivity. Every uploaded revision runs the eight neural equivalence gates again before the full graph loads.

The scientific adapter filters declared descending populations over 150 ms and excludes them from direct experimental background stimulation. It receives sampled antenna concentrations and pixel-derived visual features. Odor seeking and threat escape are experimental outcomes, not imposed trajectories.

After download, `scripts/import_kaggle_research_recording.py` checks the submitted bundle identity, fresh compact-layout CUDA equivalence, request identity, artifact hashes, integer spike times, complete graph, lossless spike counters and all replay windows. A separate research preview can show a failed gait/physics qualification while preserving the original failed report. This does not enable the qualified production backend. The preview is bounded to 20 frames per page and up to 1,000 displayed spikes per frame; the saved scientific Parquet retains every spike.

In the local app, use **View GPU recording** when the imported result is ready. It is a recorded research replay, not a live connection to Kaggle. Successful GPU computation alone does not establish attractive-odor behavior, escape, validated gait, causal specificity, five-minute reproducibility or real-time physics.

The approved private notebook revision 4 completed the full 10-second experiment. Its eight compact-layout CUDA recurrence checks passed. It saved 7,736,917 spikes and 200 frames with all 69 geometry poses, no missing or duplicate spikes, and valid cameras and physics. Both DNp09 forward neurons emitted zero spikes, forward commands remained zero, and walking qualification failed. DNa02 steering neurons emitted 599 and 52 spikes. Threat contact was recorded at 1.4 seconds. Body displacement between the first and last saved frames was 0.00634 mm, which is not walking.

Computation took 426.3 seconds for 10 simulated seconds (0.0235×), with 3.38 GB peak host and 0.31 GB GPU memory. Browser playback rendered around 60 fps with pause, seeking, camera rotation and recorded contact checked. Display speed does not imply real-time brain/body computation. The original failed gait report remains intact; only the separately verified research recording is enabled in the viewer.
