"""Verify the current public course snapshot using Python's standard library."""

from hashlib import file_digest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results" / "SHA256SUMS.json"


def main():
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"Missing published file: {name}")
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise SystemExit(f"Checksum mismatch: {name}")
    print(f"PASS: {len(expected)} published course files")


if __name__ == "__main__":
    main()
