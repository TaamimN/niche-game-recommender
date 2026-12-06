"""Check the exact media-free distribution inventory without loading model files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "handoff/distribution_manifest.json"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true", help="Stage only verified files into the enclosing Git checkout; no commit or push")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {row["path"]: row for row in manifest["files"]}
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    actual.remove(MANIFEST.relative_to(ROOT).as_posix())
    if actual != set(expected):
        raise SystemExit(f"Inventory mismatch: missing={sorted(set(expected)-actual)} extra={sorted(actual-set(expected))}")
    for name, row in expected.items():
        p = ROOT / name
        if p.is_symlink() or p.stat().st_size != row["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"File verification failed: {name}")
    print(f"PASS: {len(expected)} manifest files; exact bytes verified (plus manifest).")
    if args.stage:
        repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, text=True).strip()).resolve()
        if ROOT.relative_to(repo).as_posix() != "research/gameplay-analysis":
            raise SystemExit("Unexpected repository layout")
        if subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=repo, text=True).strip():
            raise SystemExit("Index already contains staged files; refusing to mix changes")
        # Stage the exact verified inventory. No --force and no recursive git add.
        files = sorted(actual | {MANIFEST.relative_to(ROOT).as_posix()})
        for start in range(0, len(files), 40):
            subprocess.run(["git", "add", "--", *files[start:start+40]], cwd=ROOT, check=True)
        prefix = ROOT.relative_to(repo).as_posix() + "/"
        staged = set(subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z"], cwd=repo).decode().rstrip("\0").split("\0"))
        if staged != {prefix + f for f in files}:
            raise SystemExit("Unexpected staged inventory; review Git index before committing")
        for name in files:
            data = subprocess.check_output(["git", "show", ":"+prefix+name], cwd=repo)
            if data != (ROOT/name).read_bytes():
                raise SystemExit(f"Git changed bytes: {name}")
        print(f"PASS: {len(files)} exact files staged; no commit or push performed.")

if __name__ == "__main__":
    main()
