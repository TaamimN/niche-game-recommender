"""Offline end-to-end smoke test; synthetic embeddings do not validate CLIP performance."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import tempfile,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
from data_io import save_cache,read_cache,load_annotations
from schema import LABELS,KEYS

from config.workspace_paths import ROOT

def run(script,*args):
    result=subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stdout+'\n'+result.stderr)
    print('PASS',script)

def main():
    rng=np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder);n=48;g=np.repeat(['a','b','c','d'],12);t=np.tile(np.arange(12)*30,4);y=np.tile([0,1],24)
        table=pd.DataFrame(dict(game_id=g,session_id='run01',frame_id=[f'frame_{i:05d}.jpg' for i in t],timestamp_s=t))
        x=rng.normal(size=(n,512)).astype('float32');x[:,0]+=y*3;x/=np.linalg.norm(x,axis=1,keepdims=True)
        m=rng.normal(size=(n,len(LABELS))).astype('float32');cache=p/'features.npz';save_cache(cache,table,x,m,'synthetic')
        read_cache(cache);ann=table.copy();ann['include']=1;ann['review_status']='reviewed'
        for label in LABELS:ann[label]=''
        ann['combat_present']=y;ann['notes']='synthetic';annpath=p/'annotations.csv';ann.to_csv(annpath,index=False)
        load_annotations([annpath]);out=p/'trained'
        run('train_classifier.py','--features',cache,'--annotations',annpath,'--holdout-games','d','--output',out)
        cov=pd.read_csv(out/'coverage.csv');assert cov.loc[cov.label=='combat_present','trained'].item();assert cov.trained.sum()==1
        assert set(pd.read_csv(out/'cv_predictions.csv').game_id)=={'a','b','c'}
        assert set(pd.read_csv(out/'holdout_predictions.csv').game_id)=={'d'}
        pred=p/'pred.csv';run('predict.py','--features',cache,'--classifier',out/'classifier.joblib','--output',pred)
        run('evaluate.py','--predictions',pred,'--annotations',annpath,'--output',p/'eval.csv')
        manifest=p/'manifest.csv';pd.DataFrame(dict(game_id=['a','b','c','d'],session_id='run01',role=['representative','targeted','unspecified','representative'])).to_csv(manifest,index=False)
        agg=p/'agg.csv';run('aggregate.py','--predictions',pred,'--manifest',manifest,'--screening',annpath,'--features',cache,'--output',agg)
        a=pd.read_csv(agg);assert set(a.game_id)=={'a','d'};assert len([c for c in a if c.startswith('mean_embedding_')])==512
        assert a['mean_student_score_camera_first_person'].isna().all()
    print('All synthetic end-to-end assertions passed.')
if __name__=='__main__':main()
