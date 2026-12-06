"""Score predictions against known annotations; report coverage and per-game metrics."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,confusion_matrix
from schema import LABELS,KEYS
from data_io import load_annotations


def metric(y,s,threshold):
    valid=np.isfinite(y)&np.isfinite(s); y=y[valid].astype(int);s=s[valid]
    pos=int(sum(y));neg=len(y)-pos
    pred=s>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel() if len(y) else (0,0,0,0)
    return dict(n=len(y),positive=pos,negative=neg,auc=roc_auc_score(y,s) if pos and neg else np.nan,
        balanced_accuracy=balanced_accuracy_score(y,pred) if pos and neg else np.nan,
        sensitivity=tp/pos if pos else np.nan,specificity=tn/neg if neg else np.nan,
        predicted_positive_fraction=pred.mean() if len(y) else np.nan,tn=tn,fp=fp,fn=fn,tp=tp)


def report(df):
    rows=[]
    for game,d in df.groupby('game_id',sort=True):
        for label in LABELS:
            for method,prefix,threshold in [('clip','clip_margin_',0),('student','student_score_',.5)]:
                y=d[label].to_numpy(float);s=d[prefix+label].to_numpy(float)
                rows.append(dict(game_id=game,label=label,method=method,known_annotations=int(np.isfinite(y).sum()),**metric(y,s,threshold)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--annotations',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reviewed-only',action='store_true');a=p.parse_args()
    pred=pd.read_csv(a.predictions,dtype={k:str for k in KEYS});ann=load_annotations(a.annotations)
    ann=ann[(ann.include==1)&(ann.review_status!='unreviewed')]
    if a.reviewed_only:ann=ann[ann.review_status=='reviewed']
    d=ann.merge(pred,on=KEYS,how='left',validate='one_to_one',indicator=True,suffixes=('_ann',''))
    if d.empty or (d._merge!='both').any():raise ValueError('Missing prediction rows or no eligible annotations.')
    if not (d.timestamp_s_ann==d.timestamp_s).all():raise ValueError('Timestamp mismatch')
    out=report(d);a.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.output,index=False,mode='x');print(out.to_string(index=False));print('Saved',a.output)
if __name__=='__main__':main()
