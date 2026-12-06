"""Resume game processing at stage boundaries; export annotation-free profiles.
Run with the v2 pipeline and trusted locally trained classifier. No training.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from data_io import read_cache, save_cache
from schema import LABELS, SCHEMA_ID


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.full_like(x, np.nan, dtype=float), where=n>1e-12)


def atomic_csv(df, path, **kwargs):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.batch_write_') as tmp:
        p = Path(tmp)/path.name
        df.to_csv(p, **kwargs)
        os.replace(p, path)


def write_json(data, path):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.batch_write_') as tmp:
        p = Path(tmp)/path.name
        p.write_text(json.dumps(data, indent=2), encoding='utf-8')
        os.replace(p, path)


def frames_in(folder):
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    if not files or any(not re.fullmatch(r'frame_\d+',p.stem) for p in files):
        raise ValueError(f'No valid timestamped frames in {folder}')
    if len({int(p.stem.split('_')[-1]) for p in files}) != len(files):
        raise ValueError(f'Duplicate frame timestamps in {folder}')
    return files


def sample_interval(video, min_interval, target):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not math.isfinite(fps) or not math.isfinite(count) or fps <= 0 or count <= 0:
            raise ValueError('Cannot determine video duration; check download')
        return max(min_interval, math.ceil(count/fps/target))
    finally:
        cap.release()


def manifest_rows(path, catalog):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {'game_id','video_filename','steam_app_id','role','notes'}
    if not need <= set(d) or d.empty: raise ValueError('Invalid manifest columns or empty manifest')
    if d.game_id.duplicated().any(): raise ValueError('Duplicate game IDs')
    if not d.game_id.str.fullmatch(r'[a-z][a-z0-9_]*').all(): raise ValueError('Invalid game ID')
    videos = d.loc[d.video_filename.ne(''),'video_filename']
    if videos.str.lower().duplicated().any() or any(not re.fullmatch(r'[A-Za-z0-9_ -]+\.mp4',v,re.I) for v in videos):
        raise ValueError('Duplicate or invalid video filename')
    ids = d.loc[d.steam_app_id.ne(''),'steam_app_id']
    if ids.duplicated().any() or not ids.str.fullmatch(r'[1-9]\d*').all(): raise ValueError('Duplicate/invalid Steam app ID')
    if not d.role.isin(['development','holdout','training_candidate','inference_only']).all(): raise ValueError('Invalid role')
    c = pd.read_csv(catalog,dtype={'steam_app_id':str},keep_default_na=False)
    if c.steam_app_id.duplicated().any(): raise ValueError('Catalog has duplicate Steam IDs')
    lookup = c.set_index('steam_app_id').name.to_dict()
    if set(ids)-set(lookup): raise ValueError(f'Mapped Steam IDs absent from catalog: {set(ids)-set(lookup)}')
    d['steam_name'] = d.steam_app_id.map(lookup).fillna('')
    return d


def validate_cache(path,g,model,dim):
    t,x,m,name = read_cache(path)
    if set(t.game_id)!={g} or name!=model or x.shape[1]!=dim:
        raise ValueError(f'Cache ID/encoder/dimension mismatch: {path}')
    return t,x,m


def encode(files, game, cache, model, dim, encoder, batch_size):
    xs=[]
    for start in range(0,len(files),batch_size):
        images=[]
        for p in files[start:start+batch_size]:
            with Image.open(p) as im: images.append(im.convert('RGB'))
        xs.append(encoder.images(images))
        print(f'{game}: {min(start+len(images),len(files))}/{len(files)} embeddings',flush=True)
    x=np.concatenate(xs)
    t=pd.DataFrame(dict(game_id=game,session_id='run01',frame_id=[p.name for p in files],timestamp_s=[int(p.stem.split('_')[-1]) for p in files]))
    with tempfile.TemporaryDirectory(dir=cache.parent,prefix='.batch_cache_') as tmp:
        p=Path(tmp)/cache.name
        save_cache(p,t,x,encoder.margins(x),model)
        validate_cache(p,game,model,dim)
        if cache.exists(): raise FileExistsError(cache)
        os.replace(p,cache)


def profile(t,x,m,b,ref,meta):
    # Equal weight per recording session, as in compare_annotation_free.py.
    groups=t.groupby('session_id').indices.values()
    def pool(a): return np.mean([a[idx].mean(axis=0,dtype=np.float64) for idx in groups],axis=0)
    raw=pool(x); centered=unit(raw)-ref
    row=dict(game_id=meta.game_id,steam_app_id=meta.steam_app_id,steam_name=meta.steam_name,role=meta.role,notes=meta.notes,n_frames=len(t),n_sessions=t.session_id.nunique(),trained_on_game=meta.game_id in set(b['training_games']))
    row.update({f'embedding_{j:03d}':v for j,v in enumerate(raw)})
    row.update({f'centered_embedding_{j:03d}':v for j,v in enumerate(unit(centered))})
    row.update({f'clip_margin_{label}':v for label,v in zip(LABELS,pool(m))})
    for l in LABELS:
        row['student_score_'+l]=float(pool(b['models'][l].predict_proba(x)[:,1])) if l in b['models'] else np.nan
    return row


def exports(profiles,status,out,b):
    atomic_csv(pd.DataFrame(status),out/'processing_status.csv',index=False)
    if not profiles: return
    d=pd.DataFrame(profiles)
    atomic_csv(d,out/'inference_profiles.csv',index=False)
    atomic_csv(d[d.steam_app_id.ne('')],out/'steam_visual_profiles.csv',index=False)
    labels=[l for l in LABELS if l in b['models']]
    cols={ 'raw_clip':[c for c in d if c.startswith('embedding_')], 'centered_clip':[c for c in d if c.startswith('centered_embedding_')], 'zero_shot':['clip_margin_'+l for l in labels], 'logistic':['student_score_'+l for l in labels] }
    for method,keys in cols.items():
        v=d[keys].to_numpy(dtype=float)
        if method=='logistic':v=2*v-1
        v=unit(v)
        s=pd.DataFrame(np.clip(v@v.T,-1,1),index=d.game_id,columns=d.game_id)
        atomic_csv(s,out/f'{method}_cosine.csv',index_label='game_id')
    print(f'Exported {len(d)} profiles; {d.steam_app_id.ne("").sum()} mapped to Steam.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['manifest','videos','catalog','classifier','reference','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--target-frames',type=int,default=150)
    p.add_argument('--min-interval',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--games',nargs='+',help='Process only selected IDs; use a separate output directory for subsets.')
    p.add_argument('--plan',action='store_true',help='Show available files; no extraction, inference or writes.')
    a=p.parse_args()
    if min(a.target_frames,a.min_interval,a.batch_size)<1:p.error('Numeric options must be positive')
    if Path.cwd().resolve()!=ROOT:p.error(f'Run from {ROOT}')
    if not a.videos.is_dir():p.error('Video directory not found')
    rows=manifest_rows(a.manifest,a.catalog)
    if a.games:
        if len(set(a.games))!=len(a.games) or set(a.games)-set(rows.game_id):p.error('Unknown/duplicate selected games')
        rows=rows[rows.game_id.isin(a.games)]
    if a.plan:
        for r in rows.itertuples(index=False):
            cache=Path('features')/(r.game_id+'.npz'); video=a.videos/r.video_filename
            frames=Path('samples')/(Path(r.video_filename).stem+'_analysis')/'frames'
            action='reuse cache' if cache.is_file() else 'reuse existing frames' if r.video_filename and frames.is_dir() else 'extract and encode' if r.video_filename and video.is_file() else 'skip: missing video/cache'
            print(f'{r.game_id:26} {action:26} {r.steam_app_id or "unmapped":10} {r.role}')
        return 0
    b=joblib.load(a.classifier) # trusted local artifact only
    if b.get('schema_id')!=SCHEMA_ID or not b.get('models'):raise ValueError('Invalid classifier/schema')
    model,dim=b['model_name'],b['embedding_dim']
    ref=np.load(a.reference,allow_pickle=False)
    if ref.shape!=(dim,) or not np.isfinite(ref).all():raise ValueError('Invalid reference mean')
    cfg=dict(classifier_sha256=sha(a.classifier),reference_sha256=sha(a.reference),model=model,schema_id=SCHEMA_ID,selected_games=sorted(a.games) if a.games else None,target_frames=a.target_frames,min_interval=a.min_interval)
    if a.output.exists():
        config=a.output/'batch_config.json'
        if not config.is_file() or json.loads(config.read_text(encoding='utf-8'))!=cfg:
            raise ValueError('Output directory already exists with different or unknown settings; choose another output directory')
    else:
        a.output.mkdir(parents=True);write_json(cfg,a.output/'batch_config.json')
    Path('features').mkdir(exist_ok=True);Path('samples').mkdir(exist_ok=True)
    status=[];profiles=[];encoder=None;failures=0
    for r in rows.itertuples(index=False):
        g=r.game_id;cache=Path('features')/(g+'.npz'); interval=None; action='reuse_cache'; frames_source='existing cache (sampling not verified)'
        print(f'\n=== {g} ({r.steam_name or "unmapped"}) ===',flush=True)
        try:
            if r.role=='holdout' and g in set(b['training_games']):raise ValueError('Holdout is in classifier training games')
            if not cache.is_file():
                if not r.video_filename:
                    status.append(dict(game_id=g,status='missing',detail='No cache and no video filename'));continue
                video=a.videos/r.video_filename; dest=Path('samples')/(Path(r.video_filename).stem+'_analysis')
                if dest.exists():
                    files=frames_in(dest/'frames');frames_source='existing frames (sampling not verified)';action='encoded_existing_frames'
                elif not video.is_file():
                    status.append(dict(game_id=g,status='missing',detail='Video not downloaded yet'));continue
                else:
                    interval=sample_interval(video,a.min_interval,a.target_frames)
                    with tempfile.TemporaryDirectory(dir='samples',prefix='.batch_frames_') as tmp:
                        stage=Path(tmp)/'extracted'
                        subprocess.run([sys.executable,str(ROOT/'extract_frames.py'),'--video',str(video),'--interval',str(interval),'--output',str(stage)],check=True)
                        frames_in(stage/'frames')
                        if dest.exists():raise FileExistsError(dest)
                        stage.rename(dest)
                    files=frames_in(dest/'frames');frames_source='new extraction';action='extracted_and_encoded'
                if encoder is None:
                    from clip_backend import Encoder
                    encoder=Encoder(model)
                encode(files,g,cache,model,dim,encoder,a.batch_size)
            t,x,m=validate_cache(cache,g,model,dim)
            if r.video_filename and (Path('samples')/(Path(r.video_filename).stem+'_analysis')/'frames').is_dir():
                local_files=frames_in(Path('samples')/(Path(r.video_filename).stem+'_analysis')/'frames')
                if set(t.session_id)!={'run01'} or set(t.frame_id)!={f.name for f in local_files}:
                    raise ValueError('Existing cache does not match local frame IDs; inspect rather than overwrite')
            profiles.append(profile(t,x,m,b,ref,r))
            status.append(dict(game_id=g,status='ok',detail=action,frames=len(t),interval_s=interval,source=frames_source,steam_app_id=r.steam_app_id))
        except Exception as e:
            failures+=1;status.append(dict(game_id=g,status='error',detail=str(e)))
            print(f'ERROR {g}: {e}',file=sys.stderr,flush=True)
        finally:
            # Persist completed work even if a later game fails or the run is interrupted.
            exports(profiles,status,a.output,b)
    if not profiles:
        print('No completed games; inspect processing_status.csv',file=sys.stderr);return 1
    print('Finished. Missing videos can be added later; rerun the same command. Errors:',failures)
    return int(failures>0)

if __name__=='__main__': raise SystemExit(main())
