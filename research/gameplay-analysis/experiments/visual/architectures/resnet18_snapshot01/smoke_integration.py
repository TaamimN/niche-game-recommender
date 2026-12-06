"""Synthetic local filesystem integration test; no real images/weights or predictions."""
import tempfile, os
from pathlib import Path
import run as r
import pandas as pd,numpy as np
from PIL import Image
conf,tr,ev,pairs=r.read_reference()
with tempfile.TemporaryDirectory() as td:
 root=Path(td); (root/'annotations').mkdir();(root/'features').mkdir();out=root/'artifacts';out.mkdir(); src=root/'test.jpg';Image.new('RGB',(16,9),'red').save(src)
 rng=np.random.default_rng(123)
 for game in r.GAMES:
  a=(tr if game in r.TRAIN else ev).query('game_id==@game').copy().reset_index(drop=True)
  a=a[r.KEYS+['timestamp_s']+([] if game in r.TRAIN else r.LABELS)]
  if game in r.TRAIN:
   for label in r.LABELS:a[label]=rng.integers(0,2,len(a))
  for label in r.LABELS: a[label]=a[label].map(lambda v: '' if pd.isna(v) else str(int(v)))
  a['include']='1';a['review_status']='provisional'
  p=root/'annotations'/f'{game}.csv';a.to_csv(p,index=False);conf['master_hashes'][game]=r.sha(p)
  p=root/'features'/f'{game}.npz'; x=rng.normal(size=(len(a),512)).astype('float32');x/=np.linalg.norm(x,axis=1,keepdims=True)
  np.savez(p,**{k:a[k].to_numpy(dtype=str) for k in r.KEYS},timestamp_s=a.timestamp_s.to_numpy(int),embeddings=x,margins=rng.normal(size=(len(a),23)).astype('float32'),schema_id=r.SCHEMA_ID,labels=r.LABELS,model_name='synthetic-test');conf['protected']['features\\'+p.name]=r.sha(p)
  folder=root/'samples'/(r.image_path.__globals__['STEMS'][game]+'_analysis')/'frames';folder.mkdir(parents=True)
  for frame in a.frame_id:os.link(src,folder/frame)
 r.read_reference=lambda:(conf,tr,ev,pairs)
 d,x,m,paths,h,pairs,name=r.load_snapshot(root,out); assert len(d)==4373 and x.shape==(4373,512)
 (root/'annotations'/'minecraft.csv').write_text('changed');d2,*_=r.load_snapshot(root,out);assert d.equals(d2)
 paths[0].unlink();Image.new('RGB',(16,9),'blue').save(paths[0])
 try:r.load_snapshot(root,out)
 except ValueError as e:assert 'Image identity or bytes changed' in str(e)
 else:raise AssertionError('Changed image not rejected')
 s=np.full_like(d[r.LABELS].to_numpy(float),.5); rows,disc=r.evaluate(d,m,s,'historical',dict(encoder='test',model='logistic',seed=42,split='historical'));df=pd.DataFrame(rows);fixed=df.merge(pairs,on=['scope','game_id','label']);v=fixed[(fixed.scope=='new_clean')&(fixed['mode']=='direct')];assert len(v)==8 and v.auc.notna().all() and np.allclose(v.auc,.5)
 print('PASS: 4,373-row synthetic local integration, real membership/evaluation manifest checks, frozen copy on restart, changed-image rejection and all 8 primary pairs.')
