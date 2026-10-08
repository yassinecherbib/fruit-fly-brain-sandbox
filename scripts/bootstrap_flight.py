"""Reproduce hash-pinned official flybody assets; no ML runtime is installed."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d015e9bfe441bd90ae431bac24c55cb74bdbce26"
DEST = ROOT / "vendor/flybody-assets"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.source:
        source = args.source / "flybody/fruitfly/assets"
        shutil.copytree(source, DEST, dirs_exist_ok=True)
        shutil.copy2(args.source / "LICENSE", DEST / "LICENSE")
    else:
        url = f"https://codeload.github.com/TuragaLab/flybody/zip/{COMMIT}"
        with urllib.request.urlopen(url, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        prefix = f"flybody-{COMMIT}/flybody/fruitfly/assets/"
        for entry in archive.infolist():
            name = entry.filename
            if entry.is_dir():
                continue
            if name.startswith(prefix):
                relative = Path(name[len(prefix):])
            elif name == f"flybody-{COMMIT}/LICENSE":
                relative = Path("LICENSE")
            else:
                continue
            target = (DEST / relative).resolve()
            if not target.is_relative_to(DEST.resolve()):
                raise ValueError("archive path escapes asset directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(entry))
    hashes = {p.relative_to(DEST).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(DEST.rglob("*")) if p.is_file()}
    manifest_path = ROOT / "config/flight_body.json"
    if manifest_path.exists():
        expected = json.loads(manifest_path.read_text())["files"]
        if hashes != expected:
            raise RuntimeError("pinned flight asset hashes do not match manifest")
    else:
        manifest_path.write_text(json.dumps(dict(source="https://github.com/TuragaLab/flybody", commit=COMMIT,
            license="Apache-2.0", directory="vendor/flybody-assets", units="cm, g, s", files=hashes), indent=2) + "\n")
    print(f"Verified {len(hashes)} pinned flight body files")


if __name__ == "__main__":
    main()
