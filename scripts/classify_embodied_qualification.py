from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.exact_recurrence import manifest_hash  # noqa: E402
from flybrain.job_contracts import canonical_hash, write_json_atomic  # noqa: E402
from flybrain.qualification import classify_embodied_runs  # noqa: E402


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("mode") != "embodied":
        raise ValueError(f"{path} is not an embodied report")
    return data


def _summary(primary: dict[str, Any], repeat: dict[str, Any]) -> dict[str, Any]:
    performance = dict(
        primary.get("stages", {}).get("production_closed_loop", {})
    )
    validation = primary.get("validation", {})
    recurrence_valid = (
        primary.get("exact_recurrence_hash") == manifest_hash()
        and repeat.get("exact_recurrence_hash") == manifest_hash()
    )
    graph_valid = primary.get("graph", {}).get("neurons") == 138_639 and primary.get(
        "graph", {}
    ).get("aggregated_directed_edges") == 15_091_983
    performance.update(
        {
            "seed": primary.get("seed"),
            "lost_records": performance.get("missing_rows", 1),
            "duplicate_records": performance.get("duplicate_rows", 1),
            "hashes_valid": bool(
                primary.get("result") == "pass"
                and repeat.get("result") == "pass"
                and recurrence_valid
                and graph_valid
                and primary.get("model_identity")
                and primary.get("model_identity") == repeat.get("model_identity")
                and all(value is True for value in validation.values())
            ),
            "output_reproducible": bool(
                primary.get("scientific_input_hash")
                and primary.get("scientific_input_hash")
                == repeat.get("scientific_input_hash")
                and primary.get("output_identity")
                and primary.get("output_identity") == repeat.get("output_identity")
            ),
            "p95_control_window_ms": performance.get("p95_control_window_ms"),
        }
    )
    return performance


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify three independently seeded, repeated five-minute embodied runs"
    )
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--repeat", type=Path, action="append", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "config" / "embodied_qualification_report.json",
    )
    args = parser.parse_args()
    if len(args.run) != 3 or len(args.repeat) != 3:
        parser.error("exactly three --run and three matching --repeat reports are required")

    primaries = [_load(path) for path in args.run]
    repeats = [_load(path) for path in args.repeat]
    rows = [_summary(primary, repeat) for primary, repeat in zip(primaries, repeats)]
    result = classify_embodied_runs(rows)
    identities = {canonical_hash(report.get("model_identity")) for report in primaries if report.get("model_identity")}
    if len(identities) != 1 or any(not report.get("model_identity") for report in primaries):
        result.update(result="fail", classification="blocked", qualified=False, live_enabled=False)
        result.setdefault("failures", []).append("qualification runs do not share one declared embodied model identity")
    circuit_hashes = {
        str(value)
        for report in primaries
        if (value := report.get("graph", {}).get("circuit_sha256"))
    }
    if len(circuit_hashes) != 1:
        result["result"] = "fail"
        result["classification"] = "blocked"
        result["qualified"] = False
        result["live_enabled"] = False
        result.setdefault("failures", []).append(
            "qualification runs do not share one complete-circuit identity"
        )
    result.update(
        {
            "exact_recurrence_hash": manifest_hash(),
            "graph": {
                "neurons": 138_639,
                "aggregated_directed_edges": 15_091_983,
            },
            "circuit_sha256": next(iter(circuit_hashes), None),
            "model_identity": primaries[0].get("model_identity"),
            "runs": rows,
        }
    )
    result["qualification_hash"] = canonical_hash(result)
    write_json_atomic(args.output, result)
    print(json.dumps(result, indent=2))
    return 0 if result["result"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
