# Flight mechanism specification

Walking remains the default and its circuit/registry artifacts remain unchanged.
Flight is a separate scientific experiment, using the pinned FAFB v783 LC4
sensory input, DNp01 giant-fiber escape initiation outputs, and the 25 annotated
DNg02 family neurons for flight power/steering. DNg02 is not a takeoff command.
The 22 HS/VS1–8 tangential cells receive a pooled bilateral image-motion rate
proxy. Their graded-potential physiology is not reproduced by the spiking model.
Camera features and external input rates are proxies; spikes are simulated by
the existing Shiu/Brian2 recurrence, never generated for the viewer.

The body uses the Apache-2.0 TuragaLab flybody assets at commit
`d015e9bfe441bd90ae431bac24c55cb74bdbce26`, MuJoCo ellipsoid wing fluid forces,
and a declared 218 Hz analytic wing-pattern proxy. Physics steps at 0.0001 s.
No body position, velocity, external lift force, or viewer wing animation is
prescribed during an episode. Wing actuator targets depend only on decoded
neural output and oscillator phase. An initiation signal gates the oscillator;
DNg02 changes bilateral stroke amplitude. Disconnection or output lesions
stop powered flapping immediately. Gravity and momentum remain physical.

Flight starts in a declared airborne release pose (3 mm, 47.5 degree pitch,
zero velocity). This tests powered flight after release; it does not model a
leg-powered ground launch or establish sustained, natural flight. The initial
pose is experimental setup, not an outcome. Recorded physics determines whether
the body gains height, falls, or lands. Long-term flight stability is not claimed
without measured evidence.

Flight runs require scientific_unbounded and required lossless recordings.
The API/UI expose the mode and scientific limitations. Mesh identity accompanies
poses so the viewer cannot mix walking and flight geometries. Source hashes,
body asset hashes, population membership, calibration, and measured results are
recorded. Downloaded upstream assets and recordings remain ignored.

Sources: [giant fiber takeoff](https://doi.org/10.1016/j.neuron.2017.05.036),
[DNg02 power/steering](https://doi.org/10.1016/j.cub.2022.01.008),
[flight-state restriction](https://pmc.ncbi.nlm.nih.gov/articles/PMC10939832/),
[flybody](https://doi.org/10.1038/s41586-025-09029-4).
