# Execution ledger — embodied upgrade

Plan: 2026-10-04-embodied-upgrade.md. Started 4 October; validation finished 5 October 2026.

Ruling: use the user's detailed pasted report as the authorized design/implementation brief, and preserve the existing dirty checkout. Do not commit or clone away its uncommitted complete-pipeline work.

Ruling: keep historical low-level Brian2, scalar encoder and raw-rate decoder semantics for the validated GeNN path. The new scientific adapters identify their stronger lesion policy, output-excluded background and bounded monitor explicitly. Historical performance reports do not qualify these changes.

Ruling: use the existing validated GeNN implementation as the equivalent accelerated candidate, rather than adding a third unvalidated Shiu engine. Fresh equivalence and fixed-input timings passed; full-graph GPU performance still requires a supported host.

Ruling: MaleCNS uses a separately identified normalized LIF/Poisson model and verified local artifacts. Do not install a conflicting `flybrain` distribution or claim simulator equivalence. Full MaleCNS data and physiological VNC/body mappings are absent; those experiments remain unverified.

Completed: contracts/lifecycle adapters; spatial bilateral sensing and explicit retinotopy assignments; population filter with duplicate/lesion/disconnect checks; output background policy; science API/dashboard policy; full FAFB CPU loop; replay/shuffle/lesion/trivial trial runner; transmitter policy; optional MaleCNS local-artifact model; VNC adapter requiring explicit muscle mapping; shared cross-process worker lease.

Native checks: reduced 150 ms, 3 frames/1,172 spikes; complete 100 ms, 2 frames/67,085 spikes/7 descending spikes, finite physics. Exact GeNN suite: 8 cases pass, 61,872 spikes match in its one-second reference case. Fixed-input benchmark: all 9 trials match spikes, maximum boundary error 1.023e-12 mV. Timing includes setup/compilation; no real-time or full-GPU speed claim.

Fresh reviewer identified episode error cleanup, MaleCNS recording identity, qualification input binding, full artifact provenance and stale filter after disconnect. Each was reproduced with a regression test and fixed. Final audit additionally fixed compact NumPy telemetry JSON serialization and floating-point extra control windows. Science duration now requires whole control windows. Final suite: 55 passed, 1 skipped, 2 warnings (existing Starlette/httpx deprecation and an unwritable pytest cache), 182.63 seconds. Compilation and diff checks passed. Results, current code hashes, measured native runs and research limitations are recorded in config/embodied_upgrade_report.json.

Remaining research: run the 30-trial native control matrix with predefined behavior criteria; anatomical retinal-column/flyvis encoding; physiological endogenous activity; optimized complete GPU closed loop and five-minute qualification; full MaleCNS execution; validated VNC-to-muscle coupling. No placeholders claim those results.
