"""Build a separate flight registry without changing walking artifacts."""
import json
from pathlib import Path
import subprocess
import sys
import build_population_registry as builder

ROOT = Path(__file__).resolve().parents[1]


def main():
    builder.OUTPUT = ROOT / "config/populations_flight.json"
    builder.POPULATIONS["visual_flight_motion"] = dict(
        selection_query="cell_type in HSE,HSS,HSN,VS1..VS8", role="bilateral camera-motion proxy into optic-flow tangential cells",
        confidence="anatomical visual motion evidence; graded potentials represented by uncalibrated rate proxy",
        predicate=lambda df: df.cell_type.fillna("").str.fullmatch(r"HS[ENS]|VS[1-8]"), expected_count=22,
        citations=["https://doi.org/10.1038/s41593-025-01948-9", "https://github.com/flyconnectome/flywire_annotations"],
    )
    for name, cell_type, count, role, citation in (
        ("descending_flight_initiation", "DNp01", 2, "giant-fiber escape initiation; release assay proxy, no leg jump model", "https://doi.org/10.1016/j.neuron.2017.05.036"),
        ("descending_flight_power", "DNg02", 25, "population flight stroke-amplitude and bilateral steering readout; not an initiation command", "https://doi.org/10.1016/j.cub.2022.01.008"),
    ):
        builder.POPULATIONS[name] = dict(
            selection_query=f"cell_type {'starts_with' if cell_type == 'DNg02' else '=='} {cell_type}",
            role=role, confidence="anatomical and activation evidence; rate-to-wing mapping is an uncalibrated motor proxy",
            predicate=(lambda df: df.cell_type.fillna("").str.startswith("DNg02")) if cell_type == "DNg02" else (lambda df: df.cell_type.eq("DNp01")),
            expected_count=count, citations=[citation, "https://github.com/flyconnectome/flywire_annotations"],
        )
    builder.main()
    registry = json.loads(builder.OUTPUT.read_text())
    registry["registry_version"] = "fafb-v783-flight-evidence-2026-10-08"
    builder.OUTPUT.write_text(json.dumps(registry, indent=2) + "\n")
    subprocess.run([sys.executable, str(ROOT / "scripts/build_circuits.py"), "--sizes", "500", "--registry", str(builder.OUTPUT), "--variant", "flight"], check=True)


if __name__ == "__main__":
    main()
