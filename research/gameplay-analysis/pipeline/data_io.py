"""Strict, pickle-free feature and annotation input/output."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

from pathlib import Path
import numpy as np
import pandas as pd
from schema import LABELS, KEYS, SCHEMA_ID


def save_cache(path, table, embeddings, margins, model_name):
    path = Path(path)
    if path.suffix.lower() != '.npz': raise ValueError('Output must end in .npz')
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: table[k].astype(str).to_numpy(dtype=str) for k in KEYS},
        timestamp_s=table.timestamp_s.to_numpy(dtype=int), embeddings=embeddings, margins=margins,
        labels=np.array(list(LABELS)), model_name=np.array(model_name), schema_id=np.array(SCHEMA_ID))


def read_cache(path, legacy=False):
    with np.load(path, allow_pickle=False) as d:
        if not legacy and ('schema_id' not in d or str(d['schema_id'].item()) != SCHEMA_ID or list(d['labels']) != list(LABELS)):
            raise ValueError(f'Schema mismatch: {path}. Use refresh_prompts.py for legacy caches.')
        table = pd.DataFrame({k: d[k] for k in KEYS+['timestamp_s']})
        x = d['embeddings'].astype(np.float32)
        m = d['margins'].astype(np.float32) if not legacy else None
        name = str(d['model_name'].item())
    if table.empty or table.duplicated(KEYS).any() or x.ndim != 2 or len(x)!=len(table) or not np.isfinite(x).all():
        raise ValueError(f'Invalid embeddings or duplicate keys: {path}')
    if not np.allclose(np.linalg.norm(x,axis=1),1,atol=.005): raise ValueError(f'Expected unit-normalized CLIP embeddings: {path}')
    if m is not None and (m.shape!=(len(x),len(LABELS)) or not np.isfinite(m).all()): raise ValueError(f'Invalid prompt margins: {path}')
    if any(table[k].astype(str).str.strip().eq('').any() for k in KEYS): raise ValueError('Blank frame identifiers')
    if not np.isfinite(table.timestamp_s).all() or (table.timestamp_s<0).any(): raise ValueError('Invalid timestamps')
    return table,x,m,name


def load_features(paths):
    parts=[read_cache(p) for p in paths]
    names={p[3] for p in parts}; dims={p[1].shape[1] for p in parts}
    if len(names)!=1 or len(dims)!=1: raise ValueError('Mixing different CLIP encoders/dimensions is not supported.')
    table=pd.concat([p[0] for p in parts],ignore_index=True)
    if table.duplicated(KEYS).any(): raise ValueError('Duplicate frame keys across caches.')
    return table,np.concatenate([p[1] for p in parts]),np.concatenate([p[2] for p in parts]),names.pop()


def load_annotations(paths):
    ann=pd.concat([pd.read_csv(p,dtype=str,keep_default_na=False) for p in paths],ignore_index=True)
    required=KEYS+['timestamp_s','include','review_status']+list(LABELS)
    if set(required)-set(ann): raise ValueError(f'Missing columns: {set(required)-set(ann)}')
    if ann.duplicated(KEYS).any(): raise ValueError('Duplicate annotation keys.')
    for k in ['include']+list(LABELS):
        valid=['0','1'] if k=='include' else ['','0','1']
        if not ann[k].isin(valid).all(): raise ValueError(f'{k}: expected {valid}')
        ann[k]=pd.to_numeric(ann[k],errors='coerce')
    if not ann.review_status.isin(['provisional','reviewed','unreviewed']).all(): raise ValueError('Invalid review_status')
    ann.timestamp_s=pd.to_numeric(ann.timestamp_s,errors='raise')
    return ann


def align(table,ann,reviewed_only=False):
    eligible=ann[(ann.include==1)&(ann.review_status!='unreviewed')]
    if reviewed_only: eligible=eligible[eligible.review_status=='reviewed']
    table=table.assign(_idx=np.arange(len(table)))
    d=eligible.merge(table,on=KEYS,how='left',validate='one_to_one',suffixes=('_ann',''))
    if d.empty: raise ValueError('No eligible annotations.')
    if d._idx.isna().any(): raise ValueError('Missing feature rows: '+str(d.loc[d._idx.isna(),KEYS].head().to_dict('records')))
    if not (d.timestamp_s_ann==d.timestamp_s).all(): raise ValueError('Mismatching timestamps')
    return d,d._idx.to_numpy(dtype=int)
