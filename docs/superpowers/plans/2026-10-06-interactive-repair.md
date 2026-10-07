# Interactive sandbox repair

User goal: a usable 3D fly experiment with understandable movement, odor/threat behavior and performance.

Confirmed failures: threat approach teleports before contact; reported display FPS is a target, not measured arrival rate; arena is a static 2D glyph centered on the fly; headings use direction of displacement instead of body orientation; scientific monitor is replaced every control window; odor does not produce forward spikes in the present reduced circuits.

Preserve neural and physical timesteps, lossless recording, actual joint/body poses and the boundary between sensory features, brain outputs and motor commands. The user selected the complete brain on Kaggle GPU and explicitly approved the selected simulator source upload to a private notebook. Do not introduce a behavioral demonstration shortcut.

- [x] Read actual failed/stopped run and compare odor/no-input neural outputs at all four reduced sizes.
- [x] Reproduce monitor replacement; retain and clear its recording arrays while preserving recurrent state.
- [x] Validate exact NumPy and Cython multi-window spike behavior and retain the same monitor allocation.
- [x] Export pinned MuJoCo geometry and stream real geometry poses to an orbitable browser 3D viewer.
- [x] Repair body heading, first-frame visual history, threat pursuit/contact, measured FPS and stale/quiet states.
- [x] Implement selected scientific input/output policy without direct motor background drive.
- [x] Pass fresh eight-case CPU and GPU sparse-layout neural equivalence (GPU maximum boundary error 1.262e-11 mV).
- [x] Validate compact GPU connection storage and obtain a complete embodied recording.
- [x] Provide a separately labelled research replay with strict identity/hash/lossless-row checks; do not qualify failed behavior as production.
- [x] Exercise browser controls, loading/error/recovery, narrow layout and native recording; save measured report.

Browser checks so far: real FlyGym mesh, camera presets and keyboard orbit work; 390px layout has no horizontal overflow; desktop idle rendering measured 60fps. This does not imply 60 simulation updates per second. Local suite passed 62 tests, with one skip, before the additional research replay checks; targeted integrity tests then passed 18 tests. Strict premium audit has no findings.

Remote attempt 1 passed CUDA equivalence, preserved the complete graph and failed device allocation due to padded sparse storage. Attempt 2 rejected the compact initializer at compilation (`add_synapse` was not the GeNN connectivity API). Attempt 3 compiled the documented `addSynapse` initializer but found a PyGeNN 5.4 loader mismatch: connectivity arrays are named with `SparseConnect` in the C++ runtime but loaded without that suffix by Python. Attempt 4 scopes the naming repair to the compact synapse group and passed all eight CUDA equivalence gates, then completed the full brain/body experiment. Source, requests, outputs and logs remain in ignored local `runs/kaggle-*` folders.

The 10-second GPU experiment recorded 200 native body frames and 7,736,917 spikes without missing or duplicate rows. Physics, camera, causal decoding and disconnected neutrality passed. Gait failed: both DNp09 neurons emitted zero spikes, forward commands stayed zero, and there were no walking windows. Threat contact occurred at 1.4 seconds. The loop took 426.3 seconds, used 3.38 GB host / 0.31 GB GPU memory, and remains far slower than real time. The intact failed behavior recording was imported under research integrity only; the production backend remains unqualified.

Final local suite: 64 passed, one skipped, one dependency warning in 157.8 seconds. The additional initializer naming regression test passed in the eight-test interactive group.

On resumption, all 19 interactive repair / finalization contract tests passed. The imported full-brain replay completed in the browser at about 60 display fps, and seeking to 1.4 seconds displayed the recorded contact. The 0.1-second native Cython run also completed with two recorded frames, all 69 geometry poses, 833 spikes, and zero losses. Native performance includes 137.3 seconds of startup and execution and is not a real-time qualification.
