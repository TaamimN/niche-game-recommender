"""Aggregate screened representative recordings, weighting sessions equally."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from schema import KEYS,LABELS
from data_io import load_features,load_annotations

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--screening',type=Path,nargs='+',required=True,help='Annotation/screening CSVs with include and reviewed/provisional status for every selected frame');p.add_argument('--features',type=Path,nargs='+',help='Optional matching v2 caches for raw mean embeddings');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Use a new output file.')
    pred=pd.read_csv(a.predictions,dtype={k:str for k in KEYS});man=pd.read_csv(a.manifest,dtype=str,keep_default_na=False)
    if man.duplicated(['game_id','session_id']).any():raise ValueError('Duplicate manifest session keys')
    if not man.role.isin(['representative','targeted','unspecified']).all():raise ValueError('Unknown manifest role')
    pred=pred.merge(man[['game_id','session_id','role']],on=['game_id','session_id'],how='left',validate='many_to_one')
    if pred.role.isna().any():raise ValueError('Missing manifest sessions.')
    pred=pred[pred.role=='representative'].copy()
    if pred.empty:raise ValueError('No representative sessions. Do not use targeted boss compilations to estimate whole-game behavior.')
    ann=load_annotations(a.screening)
    d=pred.merge(ann[KEYS+['timestamp_s','include','review_status']],on=KEYS,how='left',validate='one_to_one',suffixes=('','_ann'))
    if d.include.isna().any() or d.review_status.eq('unreviewed').any():raise ValueError('Screen every representative frame before aggregation.')
    if not (d.timestamp_s==d.timestamp_s_ann).all():raise ValueError('Timestamp mismatch')
    d=d[d.include==1].copy()
    if d.empty:raise ValueError('No included frames.')
    score_cols=[f'{prefix}{label}' for prefix in ('clip_margin_','student_score_') for label in LABELS]
    if a.features:
        table,x,_,_=load_features(a.features);emb_cols=[f'embedding_{i:03d}' for i in range(x.shape[1])];table=pd.concat([table,pd.DataFrame(x,columns=emb_cols)],axis=1)
        d=d.merge(table[KEYS+emb_cols],on=KEYS,how='left',validate='one_to_one')
        if d[emb_cols].isna().any().any():raise ValueError('Missing embeddings for representative frames')
        score_cols+=emb_cols
    session=d.groupby(['game_id','session_id'])[score_cols].mean()
    result=session.groupby('game_id').mean().add_prefix('mean_')
    result['n_frames']=d.groupby('game_id').size();result['n_sessions']=session.groupby('game_id').size()
    a.output.parent.mkdir(parents=True,exist_ok=True);result.reset_index().to_csv(a.output,index=False,mode='x')
    print('Saved',a.output,'; scores describe sampled footage, not calibrated activity prevalence.')
if __name__=='__main__':main()
