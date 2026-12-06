"""Generate per-frame CLIP and student scores without altering any trained weights."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
import joblib
import numpy as np
from schema import LABELS,SCHEMA_ID
from data_io import load_features

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--features',nargs='+',required=True,type=Path);p.add_argument('--classifier',type=Path,help='Optional trusted v2 joblib artifact');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Use a new output path.')
    table,x,m,name=load_features(a.features);models={}
    if a.classifier:
        b=joblib.load(a.classifier) # only load artifacts created locally by you
        if b.get('schema_id')!=SCHEMA_ID or b['model_name']!=name or b['embedding_dim']!=x.shape[1]:raise ValueError('Classifier/cache mismatch; do not load v1 classifiers.')
        models=b['models'];print('Training games:',b['training_games'])
    for j,label in enumerate(LABELS):
        table['clip_margin_'+label]=m[:,j];model=models.get(label);table['student_score_'+label]=model.predict_proba(x)[:,1] if model is not None else np.nan
    a.output.parent.mkdir(parents=True,exist_ok=True);table.to_csv(a.output,index=False,mode='x');print('Saved',a.output)
if __name__=='__main__':main()
