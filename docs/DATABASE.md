# Database and persistence

## There is no database

The project has no SQL or NoSQL database, ORM, migration tool, schema migration, row-level security policy, or database connection string. Runtime state is held in Python objects and multiprocessing queues. Scientific persistence is file-backed.

This is deliberate: the instrument is local, single-user, reproducibility-oriented, and does not need concurrent user transactions.

## Data root layout

`config/dataset_manifest.json` defines the data root (default `D:\fruit-fly-data`) and relative paths:

```text
<data_root>/
  flywire/FAFB_v783/model-ready/
    Completeness_783.csv
    Connectivity_783.parquet
  flywire/FAFB_v783/codex-annotations/
    consolidated_cell_types.csv.gz
    connections_princeton.csv.gz
    Supplemental_file1_neuron_annotations.tsv
  flywire/FAFB_v783/manifests/
    retrieved_artifacts.json
    source_versions.json
  flygym/source/                pinned FlyGym checkout
  runs/<run-id>/                 live and offline outputs
```

The manifest stores expected snapshot, byte count, SHA-256, source URL, and role for each downloaded artifact. `scripts/verify_setup.py` checks these fields and basic file structure.

## Live run schema

Each live run creates a unique directory under `<data_root>/runs/` and may contain:

- `spikes-00000.parquet`, … — one row per recorded reduced-circuit spike (`run_id`, `time_s`, `flywire_id`, `backend`);
- `telemetry-*.parquet` — sensory features, motor command, body pose/speed, simulation speed, memory, and writer backlog;
- `regions-*.parquet` — neuropil proxy values and measurement label;
- `events-*.parquet` — environment changes and errors;
- `summary.csv` — concatenated telemetry, when telemetry parts exist;
- `run-manifest.json` — status, config, hashes, source commits, citations, calibration, performance, warnings, capabilities, and produced files.

The recorder rotates when five simulated seconds have elapsed or 50,000 buffered rows are reached. It uses a single writer thread and a queue with exactly one waiting batch. If the writer cannot keep up, the simulation blocks. If Parquet conversion, writing, or verification fails, the run is marked `error`; accepted rows are never silently discarded. `finish()` drains and joins the writer before writing the final manifest.

## Offline job schema

An offline job writes:

- `selected-neuron-spikes.parquet` — rows for the evidence-registry neuron IDs only;
- `region-summary.parquet` — synapse-weighted proxy values for selected regions;
- `offline-manifest.json` — mode, duration, seed, stimulated ID, selected spike count, hashes, source commits, wall time, and produced files.

The upstream raw full-model spike file is deleted after filtering to the selected output file. This is an intentional storage decision recorded in the manifest.

## Retention, recovery, and concurrency

There is no automatic retention or cleanup policy. Run directories remain until a user removes them. A completed run can be analyzed without the web process because its Parquet and manifest files are self-describing. Active run handles are not recoverable after an API-process restart, so operators should treat a restart during simulation as an interrupted experiment and inspect the run directory/manifest.

Only one live or offline brain worker may load at a time. This protects RAM and avoids two native simulation processes competing for the same laptop. The worker also enforces a 10 GB soft and 12 GB hard combined-memory policy.
