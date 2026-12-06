"""Paired, equal-size screening test on existing inspected Portal 2 frames.
No new inference, annotations, training or modifications to existing artifacts.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

from config.workspace_paths import artifact
import argparse
import hashlib
import json
from pathlib import Path
import sys
from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from data_io import load_features, load_annotations
from schema import KEYS, LABELS, SCHEMA_ID


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(v):
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n<=1e-12:
        raise ValueError('Invalid or zero profile norm')
    return v/n


def run(a):
    if a.output.exists(): raise FileExistsError(a.output)
    if min(a.frames,a.repeats,a.block_seconds)<1: raise ValueError('Positive settings required')
    fp=Path('features/portal_2.npz'); ap=Path('annotations/portal_2.csv')
    t,x,m,name=load_features([fp]); ann=load_annotations([ap])
    if set(t.game_id)!={'portal_2'} or set(ann.game_id)!={'portal_2'}: raise ValueError('Wrong game')
    r=ann[ann.review_status.ne('unreviewed')].merge(t.assign(idx=np.arange(len(t))),on=KEYS,how='left',validate='one_to_one',suffixes=('_ann',''))
    if r.idx.isna().any() or not r.timestamp_s.eq(r.timestamp_s_ann).all(): raise ValueError('Annotation/cache mismatch')
    if r.session_id.nunique()!=1: raise ValueError('This matched test expects one recording session')
    r=r.sort_values(['timestamp_s','frame_id']).reset_index(drop=True)
    r['block']=r.timestamp_s.astype(int)//a.block_seconds
    indices=r.idx.to_numpy(dtype=int); good=r.include.eq(1).to_numpy(); ts=r.timestamp_s.to_numpy()
    if good.sum()<2*a.frames or (~good).sum()==0: raise ValueError('Insufficient reviewed included or excluded frames')
    b=joblib.load(a.classifier)
    if b['schema_id']!=SCHEMA_ID or b['model_name']!=name or b['embedding_dim']!=x.shape[1]: raise ValueError('Classifier/cache mismatch')
    if 'portal_2' in b['training_games']: raise ValueError('Holdout in training')
    labels=[l for l in LABELS if l in b['models']]
    if not labels: raise ValueError('No trained labels')
    ref=np.load(a.reference,allow_pickle=False).astype(float)
    if ref.shape!=(x.shape[1],) or not np.isfinite(ref).all(): raise ValueError('Invalid centering reference')
    xx=x[indices].astype(float); mm=m[indices][:,[list(LABELS).index(l) for l in labels]].astype(float)
    ss=np.column_stack([2*b['models'][l].predict_proba(x[indices])[:,1]-1 for l in labels])
    def profiles(ids):
        raw=unit(xx[ids].mean(axis=0))
        return {'raw_clip':raw,'centered_clip':unit(raw-ref),'zero_shot':unit(mm[ids].mean(axis=0)),'logistic':unit(ss[ids].mean(axis=0))}
    rng=np.random.default_rng(a.seed); blocks=np.unique(r.block); block=r.block.to_numpy(); rows=[]; samples=[]; attempts=0
    while len(rows)<4*a.repeats and attempts<100*a.repeats:
        attempts+=1
        refblocks=rng.permutation(blocks)[:len(blocks)//2]
        isref=np.isin(block,refblocks)
        rp=np.flatnonzero(isref&good); pool=np.flatnonzero(~isref); gp=np.flatnonzero(~isref&good)
        if min(len(rp),len(gp))<a.frames: continue
        ri=rng.choice(rp,a.frames,replace=False); ui=rng.choice(pool,a.frames,replace=False)
        si=ui.copy(); available=set(gp)-set(ui); distances=[]
        for j in np.flatnonzero(~good[ui]):
            old=ui[j]; new=min(available,key=lambda k:(abs(ts[k]-ts[old]),k)); available.remove(new); si[j]=new; distances.append(abs(int(ts[new])-int(ts[old])))
        assert len(set(si))==a.frames and good[si].all() and not set(ri)&set(ui) and not set(ri)&set(si)
        pr,pu,ps=map(profiles,(ri,ui,si)); repeat=len(rows)//4
        for method in pr:
            u=float(pr[method]@pu[method]); s=float(pr[method]@ps[method]); rows.append(dict(repeat=repeat,method=method,rejected_in_unscreened=len(distances),mean_replacement_gap_s=np.mean(distances) if distances else 0,unscreened_reference_cosine=u,screened_reference_cosine=s,screened_minus_unscreened=s-u,screened_unscreened_cosine=float(ps[method]@pu[method])))
        for role,ids in [('reference',ri),('unscreened',ui),('screened',si)]:
            for i in ids: samples.append(dict(repeat=repeat,role=role,frame_id=r.frame_id.iloc[i],session_id=r.session_id.iloc[i],timestamp_s=int(ts[i]),block=int(block[i]),include=int(good[i])))
    if len(rows)!=4*a.repeats: raise ValueError('Unable to construct enough disjoint block splits; try a smaller --frames')
    d=pd.DataFrame(rows); summary=d.groupby('method').agg(repeats=('repeat','size'),mean_rejected=('rejected_in_unscreened','mean'),mean_unscreened_cosine=('unscreened_reference_cosine','mean'),mean_screened_cosine=('screened_reference_cosine','mean'),mean_difference=('screened_minus_unscreened','mean'),p05_difference=('screened_minus_unscreened',lambda v:v.quantile(.05)),p95_difference=('screened_minus_unscreened',lambda v:v.quantile(.95)),mean_screened_unscreened_cosine=('screened_unscreened_cosine','mean')).reset_index()
    a.output.mkdir(parents=True); d.to_csv(a.output/'paired_repeats.csv',index=False); summary.to_csv(a.output/'summary.csv',index=False); pd.DataFrame(samples).to_csv(a.output/'sample_membership.csv',index=False)
    config=dict(game='portal_2',encoder=name,schema_id=SCHEMA_ID,matched_labels=labels,frames=a.frames,repeats=a.repeats,seed=a.seed,block_seconds=a.block_seconds,reviewed=int(len(r)),included=int(good.sum()),excluded=int((~good).sum()),attempts=attempts,training_games=list(map(str,b['training_games'])),hashes={str(p):sha(p) for p in [fp,ap,a.classifier,a.reference,Path(__file__)]},scope='Equal-size paired within-recording test using only inspected frames. Reference and candidate pools use disjoint time blocks. Unscreened sample includes eligible and rejected frames; screened sample replaces rejected frames with closest-time unused included frames. Measures agreement with screened reference, not gameplay truth or recommendation relevance. Resampling quantiles are descriptive; repeats are dependent.')
    (a.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8'); print(summary.round(4).to_string(index=False)); print('Saved',a.output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); p.add_argument('--classifier',type=Path,default=artifact('iteration_03','models')/'classifier.joblib'); p.add_argument('--reference',type=Path,default=artifact('annotation_free_iteration_03','references')/'reference_mean.npy'); p.add_argument('--frames',type=int,default=40); p.add_argument('--repeats',type=int,default=100); p.add_argument('--seed',type=int,default=42); p.add_argument('--block-seconds',type=int,default=300); run(p.parse_args())
