"""Compare screened vs unscreened cached footage; export annotation-free profiles.
Run from gameplay_pipeline_v2. No new CLIP inference, no training.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import sys
import itertools
from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import joblib
from schema import KEYS, LABELS, SCHEMA_ID
from data_io import load_features, load_annotations


def unit(x):
    x=np.asarray(x,dtype=float)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,n,out=np.full_like(x,np.nan),where=n>1e-12)


def pool(table, x, mask):
    d=pd.DataFrame(x[mask]); cols=list(d.columns)
    d['game_id']=table.loc[mask,'game_id'].to_numpy()
    d['session_id']=table.loc[mask,'session_id'].to_numpy()
    return d.groupby(['game_id','session_id'])[cols].mean().groupby('game_id').mean()


def matrix(v, games):
    a=unit(v.loc[games].to_numpy()); return pd.DataFrame(np.clip(a@a.T,-1,1),index=games,columns=games)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',nargs='+',required=True)
    p.add_argument('--classifier',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if len(a.games)<2 or len(set(a.games))!=len(a.games):p.error('Supply at least two unique games')
    if a.output.exists():p.error('Use a fresh output directory')
    t,x,m,name=load_features([Path('features')/(g+'.npz') for g in a.games])
    if set(t.game_id)!=set(a.games):raise ValueError('Cache game IDs do not match requested IDs')
    paths=[Path('annotations')/(g+'.csv') for g in a.games if (Path('annotations')/(g+'.csv')).exists()]
    t=t.assign(_order=np.arange(len(t)))
    if paths:
        ann=load_annotations(paths)
        d=t.merge(ann[KEYS+['timestamp_s','include','review_status']],on=KEYS,how='left',validate='one_to_one',suffixes=('','_ann')).sort_values('_order').reset_index(drop=True)
        if not (d.timestamp_s_ann.isna()|d.timestamp_s.eq(d.timestamp_s_ann)).all():raise ValueError('Timestamp mismatch')
    else:
        d=t.copy();d['review_status']='unreviewed';d['include']=1
    status=d.review_status.fillna('unreviewed')
    screened=(status.ne('unreviewed')&d.include.eq(1)).to_numpy()
    rejected=(status.ne('unreviewed')&d.include.eq(0)).to_numpy()
    # Primary experiment uses truly unscreened footage, including known bad frames.
    # Secondary diagnostic removes known exclusions, but still includes all unknowns.
    masks={'screened':screened,'all_frames':np.ones(len(t),dtype=bool),'known_exclusions_removed':~rejected}
    b=joblib.load(a.classifier)
    if b.get('schema_id')!=SCHEMA_ID or b['model_name']!=name or b['embedding_dim']!=x.shape[1]:raise ValueError('Classifier/cache mismatch')
    labels=[l for l in LABELS if l in b['models']]
    if not labels:raise ValueError('No trained classifiers')
    student=np.column_stack([b['models'][l].predict_proba(x)[:,1] for l in labels])
    values={'raw_clip':x,'zero_shot':m[:,[list(LABELS).index(l) for l in labels]],'logistic':2*student-1}
    profiles={key:{method:pool(t,v,mask) for method,v in values.items()} for key,mask in masks.items()}
    shared=[g for g in a.games if g in profiles['screened']['raw_clip'].index]
    if len(shared)<2:raise ValueError('Need screened frames from at least two games for comparison')
    # Freeze one equal-game reference mean from screened profiles, apply unchanged to all sets.
    reference=unit(profiles['screened']['raw_clip'].loc[shared].to_numpy()).mean(axis=0)
    for pset in profiles.values():
        pset['centered_clip']=pd.DataFrame(unit(pset['raw_clip'].to_numpy())-reference,index=pset['raw_clip'].index)
    coverage=[]
    for g in a.games:
        idx=t.game_id.eq(g).to_numpy()
        coverage.append(dict(game_id=g,cached_frames=int(idx.sum()),screened_included=int((idx&screened).sum()),screened_excluded=int((idx&rejected).sum()),unreviewed=int((idx&~screened&~rejected).sum()),trained_on_game=g in set(b['training_games'])))
    rows=[]; pairrows=[]
    for method in profiles['screened']:
        base=matrix(profiles['screened'][method],shared)
        for mode in ['all_frames','known_exclusions_removed']:
            new=matrix(profiles[mode][method],shared)
            aa=unit(profiles['screened'][method].loc[shared].to_numpy());bb=unit(profiles[mode][method].loc[shared].to_numpy())
            for i,g in enumerate(shared):
                others=[h for h in shared if h!=g]
                def top(s):
                    s=s.loc[g,others].dropna()
                    if s.empty:return ''
                    matches=s.index[np.isclose(s,s.max(),atol=1e-9,rtol=0)]
                    return str(matches[0]) if len(matches)==1 else ''
                oldtop,newtop=top(base),top(new)
                rows.append(dict(method=method,mode=mode,game_id=g,profile_cosine=float(aa[i]@bb[i]),screened_top=oldtop,unscreened_top=newtop,top_agreement=(oldtop==newtop) if oldtop and newtop else np.nan))
            for g,h in itertools.combinations(shared,2):
                v1,v2=base.loc[g,h],new.loc[g,h]
                pairrows.append(dict(method=method,mode=mode,game_a=g,game_b=h,screened_cosine=v1,unscreened_cosine=v2,absolute_change=abs(v1-v2)))
    changes=pd.DataFrame(rows); pairs=pd.DataFrame(pairrows)
    summary=changes.groupby(['method','mode']).agg(mean_profile_cosine=('profile_cosine','mean'),top_agreement=('top_agreement','mean'),valid_top_comparisons=('top_agreement','count')).join(pairs.groupby(['method','mode']).absolute_change.mean().rename('mean_absolute_pair_change')).reset_index()
    a.output.mkdir(parents=True)
    for filename,df in [('coverage',pd.DataFrame(coverage)),('game_changes',changes),('pair_changes',pairs),('summary',summary)]:df.to_csv(a.output/(filename+'.csv'),index=False)
    for mode,pset in profiles.items():
        gs=[g for g in a.games if g in pset['raw_clip'].index]
        for method,v in pset.items():
            matrix(v,gs).to_csv(a.output/f'{mode}_{method}_cosine.csv',index_label='game_id')
    raw=profiles['all_frames']['raw_clip']; clip=profiles['all_frames']['zero_shot']; stu=profiles['all_frames']['logistic']
    pd.concat([raw.set_axis([f'embedding_{j:03d}' for j in range(x.shape[1])],axis=1),clip.set_axis(['clip_margin_'+l for l in labels],axis=1),((stu+1)/2).set_axis(['student_score_'+l for l in labels],axis=1)],axis=1).to_csv(a.output/'inference_profiles.csv',index_label='game_id')
    np.save(a.output/'reference_mean.npy',reference,allow_pickle=False)
    (a.output/'experiment.json').write_text(json.dumps(dict(games=a.games,comparison_games=shared,model_name=name,classifier=str(a.classifier),training_games=list(map(str,b['training_games'])),labels=labels,primary='all cached frames, no screening; comparison to overlapping screened frames; equal session weights',secondary='remove known exclusions only',centering='equal-game mean of unit-normalized screened pooled embeddings, fixed for all modes',limits='Screened and unscreened samples overlap, and footage may be targeted or unrepresentative. Not independent recommendation relevance or accuracy. Unscreened may include non-gameplay. Internal doom_eternal identifier is legacy; no Steam mapping attempted.'),indent=2),encoding='utf-8')
    print(pd.DataFrame(coverage).to_string(index=False)); print(summary.to_string(index=False));print('Saved',a.output)

if __name__=='__main__':main()
