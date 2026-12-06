"""Paired frozen/partial ResNet development pilot; no historical scoring."""
import argparse, hashlib, io, json, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'resnet18_snapshot01'
sys.path.insert(0,str(BASE))
import run as base
from dataset_adapter import TRAIN
FOLDS=('minecraft','doom_eternal')
SEED=42; EPOCHS=3; BATCH=16


def model(weights):
    m=resnet18(weights=weights)
    prefix=nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool,m.layer1,m.layer2,m.layer3).eval().requires_grad_(False)
    return prefix,m.layer4.eval()

class Head(nn.Module):
    def __init__(self,tail,partial):
        super().__init__(); self.tail=tail.requires_grad_(partial); self.fc=nn.Linear(512,len(base.LABELS)); self.partial=partial
    def forward(self,x):
        # BN affine params may learn in partial model, running stats never change.
        self.tail.eval()
        if self.partial: x=self.tail(x)
        else:
            with torch.no_grad(): x=self.tail(x)
        x=nn.functional.normalize(x.mean((2,3)),dim=1)
        return self.fc(x)

def weights(y,g):
    w=np.zeros(y.shape,np.float32); eligible=np.zeros(y.shape[1],bool)
    for j in range(y.shape[1]):
        k=np.isfinite(y[:,j]); yy=y[k,j]; gg=g[k]
        if not base.coverage(yy,gg): continue
        eligible[j]=True
        # Equal total mass per eligible label; within label equal class and game mass.
        w[k,j]=base.class_game_weights(yy,gg)/len(yy)
    base.require(eligible.any(),'No eligible training labels')
    w*=len(y)/eligible.sum()
    return w,eligible

def loss_fn(logits,y,w):
    # Unknowns are replaced before BCE, and have exactly zero weight.
    return (nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')*w).sum()/len(y)

def state_hash(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items(): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def atomic_torch(path,obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def cache_prefix(prefix,paths,hashes,out):
    p=out/'prefix_features.npy'; manifest=out/'prefix_cache.json'
    provenance={'prefix_sha256':state_hash(prefix),'image_hashes_sha256':hashlib.sha256('\n'.join(hashes).encode()).hexdigest(),'shape':[len(paths),256,14,14],'dtype':'float32','preprocess':'same as frozen ResNet runner','base_run_sha256':base.sha(BASE/'run.py')}
    if p.exists():
        base.require(manifest.exists() and json.loads(manifest.read_text())==dict(provenance,cache_sha256=base.sha(p)),'Prefix provenance mismatch')
        x=np.load(p,mmap_mode='r'); base.require(x.shape==tuple(provenance['shape']) and x.dtype==np.float32,'Invalid cache shape'); return x
    tmp=out/'prefix_features.tmp.npy'; x=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=tuple(provenance['shape']))
    t=time.perf_counter()
    for i in range(0,len(paths),32):
        inp=[]
        for path,digest in zip(paths[i:i+32],hashes[i:i+32]):
            data=path.read_bytes(); base.require(hashlib.sha256(data).hexdigest()==digest,f'Image changed: {path}')
            with Image.open(io.BytesIO(data)) as im: inp.append(base.preprocess(im))
        with torch.no_grad(): a=prefix(torch.from_numpy(np.stack(inp))).numpy()
        base.require(np.isfinite(a).all(),'Nonfinite features'); x[i:i+len(a)]=a
        if i%256==0: print(f'Prefix cache {i+len(a)}/{len(paths)}',flush=True)
    x.flush(); del x; base.atomic_json(manifest,dict(provenance,cache_sha256=base.sha(tmp))); os.replace(tmp,p)
    base.atomic_json(out/'prefix_timing.json',{'seconds':time.perf_counter()-t,'frames':len(paths),'bytes':p.stat().st_size})
    return np.load(p,mmap_mode='r')

def train_one(x,y,g,tail_state,fold,partial,out,epochs=EPOCHS):
    tr=np.flatnonzero(g!=fold); te=np.flatnonzero(g==fold)
    base.require(len(tr)>0 and len(te)>0,'Empty fold')
    torch.manual_seed(SEED); _,tail=model(None); tail.load_state_dict(tail_state); torch.manual_seed(SEED)
    net=Head(tail,partial); initial_head=state_hash(net.fc); initial_tail=state_hash(net.tail)
    params=[{'params':net.fc.parameters(),'lr':1e-3}]
    if partial: params.append({'params':net.tail.parameters(),'lr':1e-5})
    opt=torch.optim.AdamW(params,weight_decay=1e-4)
    w,eligible=weights(y[tr],g[tr]); y0=np.nan_to_num(y[tr],nan=0).astype(np.float32)
    tag=f'{fold}_{"partial" if partial else "frozen"}'; ck=out/f'{tag}.pt'
    history=[]; start=0
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=True); net.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); history=saved['history']; start=saved['epoch']; base.require(0<=start<=epochs,'Invalid checkpoint')
    for epoch in range(start,epochs):
        t=time.perf_counter(); order=np.random.default_rng(SEED+epoch).permutation(len(tr)); total=0.
        net.train(); net.tail.eval()
        for i in range(0,len(order),BATCH):
            ix=order[i:i+BATCH]; inp=torch.from_numpy(np.array(x[tr[ix]],copy=True)); yy=torch.from_numpy(y0[ix]); ww=torch.from_numpy(w[ix]); opt.zero_grad(set_to_none=True)
            loss=loss_fn(net(inp),yy,ww); base.require(torch.isfinite(loss).item(),'Nonfinite loss'); loss.backward(); opt.step(); total+=float(loss.detach())*len(ix)
        history.append({'epoch':epoch+1,'train_loss':total/len(tr),'seconds':time.perf_counter()-t})
        atomic_torch(ck,{'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'history':history})
        print(tag,history[-1],flush=True)
    net.eval(); preds=[]; t=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(te),32): preds.append(torch.sigmoid(net(torch.from_numpy(np.array(x[te[i:i+32]],copy=True)))).numpy())
    s=np.concatenate(preds); s[:,~eligible]=np.nan
    final_tail=state_hash(net.tail)
    base.require(partial or initial_tail==final_tail,'Frozen encoder changed')
    return te,s,eligible,history,{'fold':fold,'model':'partial' if partial else 'frozen','initial_head':initial_head,'initial_tail':initial_tail,'final_tail':final_tail,'trainable_parameters':sum(p.numel() for p in net.parameters() if p.requires_grad),'prediction_seconds':time.perf_counter()-t}

def smoke():
    torch.set_num_threads(2); rng=np.random.default_rng(42); n=24
    x=rng.normal(size=(n,256,14,14)).astype(np.float32); g=np.repeat(['a','b','c'],8); y=np.tile(np.arange(n)%2,(23,1)).T.astype(float); y[:,2:]=np.nan
    prefix,tail=model(None); import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp); ip=out/'input.jpg'; Image.new('RGB',(128,72),'red').save(ip); h=[base.sha(ip)]; c0=cache_prefix(prefix,[ip],h,out); c1=cache_prefix(prefix,[ip],h,out); assert np.array_equal(c0,c1) and c0.shape==(1,256,14,14); del c0,c1
        a=train_one(x,y,g,tail.state_dict(),'c',False,out,1); b=train_one(x,y,g,tail.state_dict(),'c',True,out,1); c=train_one(x,y,g,tail.state_dict(),'c',True,out,1)
        assert a[4]['initial_head']==b[4]['initial_head'] and a[4]['initial_tail']==b[4]['initial_tail']; assert b[4]['final_tail']!=b[4]['initial_tail']; assert np.array_equal(b[1],c[1],equal_nan=True); assert np.isnan(b[1][:,2:]).all()
        z=torch.zeros((1,2),requires_grad=True); loss_fn(z,torch.tensor([[1.,0.]]),torch.tensor([[1.,0.]])).backward(); assert z.grad[0,1]==0
    print('Smoke passed: paired initialization, gradients, frozen tail, masked labels, checkpoint reload. Synthetic random weights only.')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['self-test','preflight','run','package']); ap.add_argument('--root',type=Path); a=ap.parse_args()
    if a.stage=='self-test': smoke(); return
    root=a.root.resolve(); prior=root/'artifacts/experiments/visual/resnet18_snapshot01'; out=prior.parent/'resnet18_finetune01'; out.mkdir(exist_ok=True,parents=True)
    target=out.parent/'resnet18_finetune01_results.zip'
    if a.stage=='package':
        base.require((out/'COMPLETE.json').exists(),'Experiment not complete')
        tmp=target.with_suffix('.tmp');
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.suffix in ('.json','.csv','.gz'): z.write(p,p.name)
        with zipfile.ZipFile(tmp) as z: base.require(z.testzip() is None,'ZIP integrity failure')
        os.replace(tmp,target); print('Upload:',target); return
    base.require((prior/'COMPLETE.json').exists() and (prior/'snapshot/image_manifest.csv').exists(),'Completed frozen ResNet snapshot required')
    # Use the exact preserved snapshot; base loader verifies the nine historical games, but only development rows enter pilot cache/models/scoring.
    old=json.loads((prior/'run_config.json').read_text()); base.require(base.sha(prior/'snapshot/image_manifest.csv')==old['image_manifest_sha256'],'Snapshot fingerprint mismatch')
    for name,digest in old['code_sha256'].items(): base.require(base.sha(BASE/name)==digest,f'Baseline source changed: {name}')
    for name,digest in old['reference_sha256'].items(): base.require(base.sha(BASE/'reference'/name)==digest,f'Baseline reference changed: {name}')
    d,_,_,paths,hashes,_,_=base.load_snapshot(root,prior)
    k=np.flatnonzero(d.game_id.isin(TRAIN).to_numpy()); d=d.iloc[k].reset_index(drop=True); paths=[paths[i] for i in k]; hashes=[hashes[i] for i in k]
    base.require(len(d)==3579 and set(d.game_id)==TRAIN,'Development membership mismatch')
    config={'snapshot_manifest_sha256':base.sha(prior/'snapshot/image_manifest.csv'),'baseline_code_sha256':base.sha(BASE/'run.py'),'pilot_code_sha256':base.sha(__file__),'folds':FOLDS,'seed':SEED,'epochs':EPOCHS,'batch':BATCH,'threads':2,'head_lr':.001,'tail_lr':.00001,'weight_decay':.0001,'weights':'IMAGENET1K_V1','torch':torch.__version__,'torchvision':__import__('torchvision').__version__,'protocol':'fixed epoch paired development pilot; no historical predictions; frozen BN running stats; no augmentation'}
    cp=out/'config.json'
    if cp.exists(): base.require(json.loads(cp.read_text())==json.loads(json.dumps(config)),'Configuration changed; preserve old run and use a new ID')
    else: base.atomic_json(cp,config)
    print('Preflight passed: 3579 development frames; pilot scores only Minecraft and DOOM held-out folds.',flush=True)
    if a.stage=='preflight': return
    if (out/'COMPLETE.json').exists(): print('Already complete; package results.'); return
    torch.set_num_threads(2); torch.set_num_interop_threads(1); prefix,tail=model(ResNet18_Weights.IMAGENET1K_V1)
    # Verify exact official encoder weights against prior benchmark, not only enum name.
    whole=base.encoder(torch,ResNet18_Weights.IMAGENET1K_V1); expected=json.loads((prior/'resnet_encoder.json').read_text())['encoder_state_sha256']; base.require(state_hash(whole)==expected,'Pretrained weights differ from frozen baseline'); del whole
    x=cache_prefix(prefix,paths,hashes,out); del prefix
    y=d[base.LABELS].to_numpy(float); g=d.game_id.to_numpy(str); metrics=[]; histories=[]; meta=[]; preds=[]; supports=[]
    for fold in FOLDS:
        tr=g!=fold
        for partial in (False,True):
            te,s,eligible,h,m=train_one(x,y,g,tail.state_dict(),fold,partial,out); meta.append(m); kind=m['model']; histories.extend(dict(fold=fold,model=kind,**r) for r in h)
            rows=d.iloc[te][base.KEYS+['timestamp_s']].copy(); rows['model']=kind
            for j,label in enumerate(base.LABELS):
                yy=y[tr,j]; gg=g[tr]; supports.append(dict(fold=fold,model=kind,label=label,eligible=bool(eligible[j]),positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])))); metrics.append(dict(fold=fold,model=kind,label=label,eligible=bool(eligible[j]),**base.metric(y[te,j],s[:,j],.5))); rows['score_'+label]=s[:,j]
            preds.append(rows)
        base.require(meta[-1]['initial_head']==meta[-2]['initial_head'] and meta[-1]['initial_tail']==meta[-2]['initial_tail'],'Paired initialization mismatch')
    df=pd.DataFrame(metrics); df.to_csv(out/'metrics.csv',index=False); pd.DataFrame(histories).to_csv(out/'history.csv',index=False); pd.DataFrame(meta).to_csv(out/'model_info.csv',index=False); pd.DataFrame(supports).to_csv(out/'support.csv',index=False); pd.concat(preds).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    paired=df[df.eligible & (df.label_positive>=5)&(df.label_negative>=5)].copy(); counts=paired.groupby(['fold','label']).model.nunique(); base.require(len(counts)>0 and (counts==2).all() and set(paired.fold)==set(FOLDS),'Missing or unmatched tasks'); summary=paired.groupby(['fold','model']).agg(pairs=('auc','count'),auc=('auc','mean'),ap=('ap','mean'),balanced_accuracy=('balanced_accuracy','mean')).reset_index(); summary.to_csv(out/'summary.csv',index=False); print(summary.to_string(index=False),flush=True)
    base.atomic_json(out/'COMPLETE.json',{'status':'complete','pilot_only':True,'folds':FOLDS,'seed':SEED,'epochs':EPOCHS})
if __name__=='__main__': main()
