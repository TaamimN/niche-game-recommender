"""Synthetic-only smoke test; uses no real images, embeddings or trained weights."""
import run as f
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
rng=np.random.default_rng(42)
y=np.array([0,0,1,1,1,0,0,0,0,1,1,0]); g=np.array(['a']*6+['b']*6)
for a in f.ALPHAS:
 w=f.weights(y,g,a); assert np.allclose([w[y==i].sum() for i in [0,1]],len(y)/2)
assert np.allclose(f.weights(y,g,1),f.base.class_game_weights(y,g))
games=sorted(f.base.TRAIN); n=20
rows=[]
for game in games:
 for i in range(n):
  row=dict(game_id=game,session_id='run01',frame_id=f'{i}.jpg',timestamp_s=i,new_campaign=False)
  row.update({l:i%2 for l in f.LABELS}); rows.append(row)
d=pd.DataFrame(rows); d.loc[0,f.LABELS[0]]=np.nan
c=rng.normal(size=(len(d),512)).astype('float32'); c/=np.linalg.norm(c,axis=1,keepdims=True)
r=rng.normal(size=c.shape).astype('float32'); r/=np.linalg.norm(r,axis=1,keepdims=True)
assert np.allclose(np.linalg.norm(f.fused(c,r),axis=1),1)
m=rng.normal(size=(len(d),23)); pairs=pd.DataFrame([dict(scope='development_logo',game_id=game,label=l) for game in games for l in f.LABELS[:2]])
with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=2):
 out=Path(td); s=f.experiment(d,c,r,m,pairs,out); assert len(s)==16 and set(s.pairs)=={12}; p=pd.read_csv(out/'predictions.csv.gz'); assert len(p)==len(d)*8 and not p.duplicated(['alpha','encoder']+f.KEYS).any()
 for a in f.ALPHAS:
  q=p[p.alpha==a].set_index(['encoder']+f.KEYS); cols=['score_'+l for l in f.LABELS]; assert np.allclose(q.loc['late_mean',cols],(q.loc['clip',cols]+q.loc['resnet18',cols])/2)
print('PASS: synthetic LOGO pipeline, matched metrics, class normalization, alpha=1 parity, feature norm, exact late fusion, unique predictions.')
