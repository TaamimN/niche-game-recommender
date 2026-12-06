"""Compare the six selected metadata reproduction files with archived originals."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "metadata_baseline_01/summary.csv",
    "multi_interest_01/summary.csv",
    "feedback_01/summary.csv",
    "multi_interest_01/config.json",
    "feedback_01/config.json",
    "multi_interest_01/profiles.csv",
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduction", type=Path)
    args = parser.parse_args()
    archived = ROOT / "artifacts/experiments/recommendation"
    failures = 0
    for name in FILES:
        original, regenerated = archived / name, args.reproduction / name
        if not original.is_file() or not regenerated.is_file():
            print(f"MISSING: {name}")
            failures += 1
            continue
        a, b = original.read_bytes(), regenerated.read_bytes()
        if a == b:
            print(f"PASS: {name} {hashlib.sha256(a).hexdigest()}")
        else:
            print(f"REVIEW: {name} differs in bytes (inspect numeric differences before interpreting)")
            failures += 1
    print(f"{len(FILES)-failures}/{len(FILES)} exact file matches")
    return int(failures != 0)

if __name__ == "__main__":
    raise SystemExit(main())
