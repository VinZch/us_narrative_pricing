"""Verify the published code and browsable results with Python 3.11+."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check(stream, size, expected, name):
    if size != expected["bytes"] or file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
        raise ValueError(f"Snapshot mismatch: {name}")


def verify_git_snapshot():
    manifest = json.loads((RESULTS / "cpu_manifest.json").read_text(encoding="utf-8"))
    files = {
        RESULTS / name: info
        for name, info in manifest["artifacts"].items()
        if Path(name).suffix in {".csv", ".pdf", ".png"}
    }
    files.update({ROOT / name: info for name, info in manifest["source"].items()})
    for path, info in files.items():
        with path.open("rb") as stream:
            check(stream, path.stat().st_size, info, path.relative_to(ROOT))
    print(f"PASS: {len(files)} source, table and figure files")
    return manifest


def verify_result_archive(path, frozen):
    with ZipFile(path) as archive:
        public = json.loads(archive.read("public_manifest.json"))
        files = public["files"]
        expected_names = set(files) | {"public_manifest.json"}
        if len(archive.namelist()) != len(expected_names) or set(archive.namelist()) != expected_names:
            raise ValueError("Unexpected archive contents")
        if json.loads(archive.read("cpu_manifest.json")) != frozen:
            raise ValueError("Archive is from a different run")
        for name, expected in frozen["artifacts"].items():
            if name in public["redacted_columns"]:
                public_name = name.removesuffix(".parquet") + ".public.parquet"
                if name in files or public_name not in files:
                    raise ValueError(f"Unexpected public export: {name}")
            elif files.get(name) != expected:
                raise ValueError(f"Archive differs from original result: {name}")
        for name, info in files.items():
            with archive.open(name) as stream:
                check(stream, archive.getinfo(name).file_size, info, name)
    print(f"PASS: {len(files)} result archive files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Also verify the downloaded rebuild-results.zip")
    args = parser.parse_args()
    frozen = verify_git_snapshot()
    if args.archive:
        verify_result_archive(args.archive, frozen)


if __name__ == "__main__":
    main()
