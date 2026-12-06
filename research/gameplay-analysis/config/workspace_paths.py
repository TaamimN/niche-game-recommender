"""Single project-root and artifact resolver. Stage 1 indexes the existing layout.
No implicit catalog substitution and no mutation of historical configurations.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / 'config' / 'artifact_index.json'


def inside(relative):
    p = (ROOT / relative).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError(f'Path escapes project: {relative}')
    return p


def index():
    return json.loads(INDEX.read_text(encoding='utf-8'))


def artifact(identity, category=None):
    idx = index()
    if identity not in idx['artifacts']:
        if category is None or category not in idx['output_roots']:
            raise ValueError(f'Unknown artifact identity: {identity}')
        valid_name(identity)
        p = inside(Path(idx['output_roots'][category]) / identity)
        if not p.is_dir():
            raise FileNotFoundError(p)
        return p
    entry = idx['artifacts'][identity]
    if category is not None and category != entry['category']:
        raise ValueError(f'Artifact {identity} is not {category}')
    return inside(entry['current_path'])


def catalog(identity):
    if identity not in ('xavier', 'alex'):
        raise ValueError('Explicit catalog identity required: xavier or alex')
    return inside(index()['catalogs'][identity])


def source(identity):
    return inside(index()['sources'][identity]['current_path'])


def manifest(identity):
    return inside(index()['manifests'][identity])


def video_root():
    p = Path(os.environ.get('GAMEPLAY_VIDEO_DIR', index()['video_root'])).expanduser()
    return p if p.is_absolute() else ROOT / p


def valid_name(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', name):
        raise ValueError('Invalid artifact directory name')
    return name


def output(name, category):
    valid_name(name)
    idx = index()
    if name in idx['artifacts']:
        raise FileExistsError(name)
    base = idx['output_roots'][category]
    p = inside(Path(base) / name)
    if p.exists():
        raise FileExistsError(p)
    return p
