# Flight body attribution

The compressed `src/flybrain/static/flight-model.json.gz` viewer meshes are
derived from [TuragaLab/flybody](https://github.com/TuragaLab/flybody), commit
`d015e9bfe441bd90ae431bac24c55cb74bdbce26`, licensed under Apache-2.0.
The complete upstream license is included in `FLYBODY_LICENSE.txt`.

The model was developed by Google DeepMind and HHMI Janelia Research Campus.
Reference: Vaxenburg et al., *Whole-body physics simulation of fruit fly
locomotion*, Nature 643, 1312–1320 (2025),
https://doi.org/10.1038/s41586-025-09029-4.

Modifications: physical model compiled with fixed appendages, enabled wing
fluid forces and flight servos; visual vertices converted from cm to mm;
unused visual vertices removed and face indices remapped; geometry exported
as compressed JSON. Physics uses the downloaded pinned original assets,
whose hashes are listed in `config/flight_body.json`.
