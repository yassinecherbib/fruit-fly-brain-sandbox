from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "dataset_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    root = Path(manifest["data_root"])
    if not root.exists():
        print(f"ERROR: data root does not exist: {root}")
        return 1
    failures = []
    for artifact in manifest["artifacts"]:
        if artifact.get("snapshot") != manifest.get("snapshot"):
            print(f"SNAPSHOT ERROR: {artifact['id']} is not FAFB v{manifest['snapshot']}")
            failures.append(artifact["id"])
            continue
        path = root / Path(artifact["relative_path"])
        if not path.exists():
            print(f"MISSING: {path}")
            failures.append(artifact["id"])
            continue
        actual_hash = sha256(path)
        print(f"OK: {artifact['id']} {path.name} {path.stat().st_size} bytes sha256={actual_hash}")
        if artifact.get("bytes") and artifact["bytes"] != path.stat().st_size:
            print(f"SIZE MISMATCH: {artifact['id']}")
            failures.append(artifact["id"])
        if artifact.get("sha256") and artifact["sha256"] != actual_hash:
            print(f"HASH MISMATCH: {artifact['id']}")
            failures.append(artifact["id"])
        if path.suffix.lower() == ".parquet":
            with path.open("rb") as handle:
                header = handle.read(4)
                handle.seek(-4, 2)
                footer = handle.read(4)
            if header != b"PAR1" or footer != b"PAR1":
                print(f"SCHEMA ERROR: invalid Parquet magic bytes {path}")
                failures.append(artifact["id"])
        elif path.suffix.lower() == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as handle:
                rows = csv.reader(handle)
                header = next(rows, [])
                first_data = next(rows, [])
            if not header or not first_data:
                print(f"SCHEMA ERROR: empty CSV {path}")
                failures.append(artifact["id"])
            if artifact["id"] == "completeness_783":
                try:
                    if int(first_data[0]) <= 0:
                        raise ValueError
                except (ValueError, IndexError):
                    print(f"SCHEMA ERROR: first completeness ID is invalid in {path}")
                    failures.append(artifact["id"])
        elif path.name.endswith(".csv.gz"):
            try:
                with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
                    rows = csv.reader(handle)
                    header = next(rows, [])
                    first_data = next(rows, [])
                if not header or not first_data:
                    raise ValueError("empty gzip CSV")
            except (OSError, ValueError) as exc:
                print(f"SCHEMA ERROR: {path}: {exc}")
                failures.append(artifact["id"])
    if failures:
        print("Verification incomplete; run scripts\\bootstrap.ps1 and resolve the listed artifacts.")
        return 1
    print("PASS: all manifest artifacts are present and consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
