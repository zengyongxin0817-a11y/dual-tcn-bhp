"""Check this checkout without installing simulation or learning dependencies."""
import argparse
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(manifest):
    count = 0
    for line in (ROOT / manifest).read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"Missing {name}. Check the repository checkout.")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
        count += 1
    print(f"{manifest}: {count} files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", action="store_true", help="also check the five study inputs against the frozen reference hashes")
    args = parser.parse_args()
    check("SHA256SUMS")
    if args.inputs:
        check("design/STUDY_INPUTS.sha256")
