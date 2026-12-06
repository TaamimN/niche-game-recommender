"""Offline regression tests for the sampling, merging and MLP update."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import csv,io,subprocess,sys,tempfile,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from schema import LABELS,KEYS
from data_io import save_cache
from pack_annotation_batches import ordered_pool, timestamp
from merge_annotation_batch import merge
from config.workspace_paths import ROOT

def run(script,*args):
    p=subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stdout+'\n'+p.stderr)

def main():
    rng=np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);frames=p/'frames';frames.mkdir()
        t=np.arange(36)*30
        for i in t:Image.new('RGB',(640,360),(int(i)%255,80,180)).save(frames/f'frame_{i:05d}.jpg')
        table=pd.DataFrame(dict(game_id='a',session_id='run01',frame_id=[f'frame_{i:05d}.jpg' for i in t],timestamp_s=t))
        x=rng.normal(size=(len(t),512)).astype('float32');x/=np.linalg.norm(x,axis=1,keepdims=True)
        cache=p/'cache.npz';save_cache(cache,table,x,np.zeros((len(t),len(LABELS)),dtype='float32'),'synthetic')
        base=p/'base.csv';run('annotation_template.py','--frames',frames,'--game','a','--session','run01','--output',base)
        d=pd.read_csv(base,keep_default_na=False,dtype=str);d.loc[0,'review_status']='provisional';d.loc[0,'combat_present']='0';d.to_csv(base,index=False)
        args=['--frames',frames,'--game','a','--exclude-annotation',base,'--max-mib','0.1','--max-frames','9','--block-seconds','300','--features',cache,'--clusters','4']
        for out in [p/'one',p/'two']:run('pack_annotation_batches.py',*args,'--output',out)
        plan=pd.read_csv(p/'one'/'batch_plan.csv');assert plan.equals(pd.read_csv(p/'two'/'batch_plan.csv'))
        assert len(plan)==35 and plan.frame_id.nunique()==35 and 'frame_00000.jpg' not in set(plan.frame_id)
        assert len(set(plan.iloc[:4].time_block))==4
        for f in (p/'one').glob('*.zip'):
            assert f.stat().st_size<=int(.1*1024**2)
            with zipfile.ZipFile(f) as z:assert z.testzip() is None
        batch=p/'one'/'batch_001.zip';updates=p/'updates.csv'
        with zipfile.ZipFile(batch) as z: r=pd.read_csv(io.BytesIO(z.read('annotation_template.csv')),dtype=str,keep_default_na=False)
        r['review_status']='provisional';r['combat_present']='0';r.to_csv(updates,index=False)
        output=p/'merged.csv';before=base.read_bytes();merge(base,updates,batch,output);assert base.read_bytes()==before
        merged=pd.read_csv(output,keep_default_na=False);assert len(merged)==36 and (merged.review_status=='provisional').sum()==len(r)+1
        try:merge(output,updates,batch,p/'bad.csv')
        except ValueError:pass
        else:raise AssertionError('Duplicate annotation accepted')
        print('PASS deterministic, time-balanced, size-limited batches and safe merge')
        n=48;g=np.repeat(['a','b','c','d'],12);t=np.tile(np.arange(12)*30,4);y=np.tile([0,1],24)
        table=pd.DataFrame(dict(game_id=g,session_id='run01',frame_id=[f'frame_{i:05d}.jpg' for i in t],timestamp_s=t))
        x=rng.normal(size=(n,512)).astype('float32');x[:,0]+=y*3;x/=np.linalg.norm(x,axis=1,keepdims=True)
        f=p/'mlp.npz';save_cache(f,table,x,np.zeros((n,len(LABELS)),dtype='float32'),'synthetic')
        a=table.copy();a['include']=1;a['review_status']='reviewed'
        for l in LABELS:a[l]=''
        a['combat_present']=y;a['notes']='';ap=p/'mlp.csv';a.to_csv(ap,index=False)
        out=p/'mlp';run('train_classifier.py','--model','mlp','--features',f,'--annotations',ap,'--holdout-games','d','--output',out)
        cov=pd.read_csv(out/'coverage.csv');assert cov.trained.sum()==1
        assert set(pd.read_csv(out/'cv_predictions.csv').game_id)=={'a','b','c'}
        assert set(pd.read_csv(out/'holdout_predictions.csv').game_id)=={'d'}
        run('predict.py','--features',f,'--classifier',out/'classifier.joblib','--output',p/'pred.csv')
        run('evaluate.py','--predictions',p/'pred.csv','--annotations',ap,'--output',p/'eval.csv')
        print('PASS weighted MLP training, held-out game evaluation, saved-model inference')

if __name__=='__main__':main()
