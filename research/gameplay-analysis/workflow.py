"""Portable entry point; delegates to existing implementations without changing algorithms."""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ROUTES={"prepare": ["experiments/visual/gameplay_workflow.py", "prepare"], "merge": ["pipeline/merge_annotation_batch.py"], "encode": ["pipeline/extract_features.py"], "train": ["pipeline/train_classifier.py"], "evaluate": ["pipeline/evaluate.py"], "predict": ["pipeline/predict.py"], "profile": ["pipeline/aggregate.py"], "benchmark": ["experiments/recommendation/benchmark_metadata_baselines.py"], "status": ["handoff/validate_cached_inputs.py"], "compare": ["handoff/compare_cached.py"]}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=ROUTES); p.add_argument('args',nargs=argparse.REMAINDER); a=p.parse_args()
    return subprocess.call([sys.executable, *ROUTES[a.command], *a.args],cwd=ROOT)
if __name__=='__main__': raise SystemExit(main())
