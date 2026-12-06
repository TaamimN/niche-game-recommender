"""Compatibility entry point; implementation: experiments/recommendation/benchmark_missing_metadata_v2.py."""
import importlib as _importlib
import runpy as _runpy
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
if __name__ == '__main__':
    _runpy.run_module('experiments.recommendation.benchmark_missing_metadata_v2', run_name='__main__')
else:
    _target = _importlib.import_module('experiments.recommendation.benchmark_missing_metadata_v2')
    globals().update({k: v for k, v in vars(_target).items() if not k.startswith('__')})
    if __name__ in _sys.modules:
        _sys.modules[__name__] = _target
