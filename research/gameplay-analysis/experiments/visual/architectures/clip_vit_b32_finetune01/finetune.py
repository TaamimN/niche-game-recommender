"""Paired frozen/partial CLIP development pilot; no historical scoring."""
import argparse, copy, hashlib, inspect, io, json, os, sys, time, zipfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from importlib.metadata import version
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'resnet18_snapshot01'
sys.path.insert(0,str(BASE))
import run as base
from dataset_adapter import TRAIN
FOLDS=('minecraft','doom_eternal')
SEED=42; EPOCHS=3; BATCH=16


MODEL_ID='openai/clip-vit-base-patch32'
CHUNK=16

class Tail(nn.Module):
    """One vision encoder layer, CLS readout, frozen post-LN and projection."""
    def __init__(self,block,norm,projection):
        super().__init__(); self.block=block; self.norm=norm; self.projection=projection
        self.kw={k:None for k in ('attention_mask','causal_attention_mask') if k in inspect.signature(block.forward).parameters}
        if 'output_attentions' in inspect.signature(block.forward).parameters: self.kw['output_attentions']=False
    def forward(self,x):
        h=self.block(x,**self.kw)
        if isinstance(h,(tuple,list)): h=h[0]
        base.require(isinstance(h,torch.Tensor) and h.ndim==3,'Unsupported CLIP block output')
        return nn.functional.normalize(self.projection(self.norm(h[:,0,:])),dim=1)

class Head(nn.Module):
    def __init__(self,tail,partial):
        super().__init__(); self.tail=tail.requires_grad_(False); self.tail.block.requires_grad_(partial); self.fc=nn.Linear(512,len(base.LABELS)); self.partial=partial
    def forward(self,x):
        # Same deterministic encoder behavior in both arms. No dropout/BN updates.
        self.tail.eval()
        if self.partial: x=self.tail(x)
        else:
            with torch.no_grad(): x=self.tail(x)
        return self.fc(x)

def load_model():
    from transformers import CLIPModel, CLIPProcessor
    processor=CLIPProcessor.from_pretrained(MODEL_ID,local_files_only=True)
    model=CLIPModel.from_pretrained(MODEL_ID,local_files_only=True).cpu().float().eval().requires_grad_(False)
    vision=model.vision_model
    if not hasattr(vision,'encoder'): vision=vision.vision_model
    base.require(len(vision.encoder.layers)==12 and model.config.vision_config.hidden_size==768 and model.config.projection_dim==512,'Unexpected CLIP architecture')
    tail=Tail(vision.encoder.layers[-1],vision.post_layernorm,model.visual_projection).eval()
    return model,vision,tail,processor

def capture(vision,tail,pixels):
    captured=[]
    def prehook(module,args,kwargs):
        bound=inspect.signature(module.forward).bind_partial(*args,**kwargs); h=bound.arguments['hidden_states']
        for key in ('attention_mask','causal_attention_mask'):
            base.require(bound.arguments.get(key) is None,'Unexpected attention mask in vision block')
        captured.append(h.detach().clone())
    hook=tail.block.register_forward_pre_hook(prehook,with_kwargs=True)
    try:
        with torch.no_grad():
            full=vision(pixel_values=pixels,return_dict=True)
            expected=nn.functional.normalize(tail.projection(full.pooler_output),dim=1)
            base.require(len(captured)==1,'Final block hook did not fire exactly once')
            split=tail(captured[0]); torch.testing.assert_close(split,expected,rtol=1e-4,atol=2e-6)
    finally: hook.remove()
    return captured[0].cpu().numpy(),expected.cpu().numpy()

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

def cache_prefix(vision,tail,processor,paths,hashes,reference,out,provenance):
    p=out/'prefix_features.npy'; manifest=out/'prefix_cache.json'; shape=(len(paths),50,768)
    provenance=dict(provenance,shape=list(shape),dtype='float32',image_hashes_sha256=hashlib.sha256('\n'.join(hashes).encode()).hexdigest(),reference_embeddings_sha256=hashlib.sha256(reference.tobytes()).hexdigest())
    if p.exists():
        saved=json.loads(manifest.read_text()); base.require(saved['provenance']==provenance and saved['cache_sha256']==base.sha(p),'Prefix provenance mismatch')
        x=np.load(p,mmap_mode='r'); base.require(x.shape==shape and x.dtype==np.float32,'Invalid cache shape'); return x
    chunks=out/'prefix_chunks'; chunks.mkdir(exist_ok=True)
    spec=chunks/'provenance.json'
    if spec.exists(): base.require(json.loads(spec.read_text())==provenance,'Chunk provenance mismatch')
    else: base.atomic_json(spec,provenance)
    t=time.perf_counter(); cos=[]; new=0
    for i in range(0,len(paths),CHUNK):
        h=hashes[i:i+CHUNK]; q=chunks/f'{i:05d}.npz'; receipt=q.with_suffix('.json')
        if q.exists() and receipt.exists():
            base.require(json.loads(receipt.read_text())['sha256']==base.sha(q),'Chunk hash mismatch')
            with np.load(q,allow_pickle=False) as c:
                base.require(list(c['hashes'])==h,'Chunk identities mismatch'); a=c['features']; e=c['embedding']
        else:
            imgs=[]
            for path,digest in zip(paths[i:i+CHUNK],h):
                data=path.read_bytes(); base.require(hashlib.sha256(data).hexdigest()==digest,f'Image changed: {path}')
                with Image.open(io.BytesIO(data)) as im: imgs.append(im.convert('RGB'))
            pixels=processor(images=imgs,return_tensors='pt')['pixel_values'].float()
            a,e=capture(vision,tail,pixels); new+=len(h)
            base.atomic_npz(q,hashes=np.array(h),features=a,embedding=e); base.atomic_json(receipt,{'sha256':base.sha(q)})
        base.require(a.shape==(len(h),50,768) and a.dtype==np.float32 and np.isfinite(a).all() and e.shape==(len(h),512) and np.isfinite(e).all(),'Invalid cached features')
        c=np.sum(e*reference[i:i+len(h)],axis=1)/np.linalg.norm(reference[i:i+len(h)],axis=1)
        base.require(np.isfinite(c).all() and c.min()>=.995,f'Original CLIP embedding parity failed at row {i}: min cosine {c.min():.6f}. Do not substitute a different processor/model.')
        cos.extend(c.tolist())
        if i%128==0 or i+CHUNK>=len(paths): print(f'CLIP prefix {i+len(h)}/{len(paths)}; min cosine {min(cos):.6f}',flush=True)
    base.require(np.mean(cos)>=.999,'Mean CLIP embedding parity below .999')
    tmp=out/'prefix_features.tmp.npy'; x=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=shape)
    for i in range(0,len(paths),CHUNK):
        q=chunks/f'{i:05d}.npz'; base.require(json.loads(q.with_suffix('.json').read_text())['sha256']==base.sha(q),'Chunk changed')
        with np.load(q,allow_pickle=False) as c: x[i:i+len(c['features'])]=c['features']
    x.flush(); del x
    base.atomic_json(manifest,{'provenance':provenance,'cache_sha256':base.sha(tmp),'min_cosine':float(min(cos)),'mean_cosine':float(np.mean(cos))})
    os.replace(tmp,p)
    base.atomic_json(out/'prefix_timing.json',{'seconds_this_invocation':time.perf_counter()-t,'frames':len(paths),'new_frames':new,'bytes':p.stat().st_size})
    # Keep chunks for explicit resumability and audit; no deletion of user data.
    return np.load(p,mmap_mode='r')

def train_one(x,y,g,tail_template,fold,partial,out,epochs=EPOCHS):
    tr=np.flatnonzero(g!=fold); te=np.flatnonzero(g==fold)
    base.require(len(tr)>0 and len(te)>0,'Empty fold')
    tail=copy.deepcopy(tail_template); torch.manual_seed(SEED)
    net=Head(tail,partial); initial_head=state_hash(net.fc); initial_tail=state_hash(net.tail); initial_projection=state_hash(net.tail.projection); initial_norm=state_hash(net.tail.norm)
    params=[{'params':net.fc.parameters(),'lr':1e-3}]
    if partial: params.append({'params':net.tail.block.parameters(),'lr':1e-5})
    opt=torch.optim.AdamW(params,weight_decay=1e-4)
    w,eligible=weights(y[tr],g[tr]); y0=np.nan_to_num(y[tr],nan=0).astype(np.float32)
    tag=f'{fold}_{"partial" if partial else "frozen"}'; ck=out/f'{tag}.pt'
    history=[]; start=0
    signature={'fold':fold,'partial':partial,'epochs':epochs,'initial_head':initial_head,'initial_tail':initial_tail,'dataset_sha256':hashlib.sha256(np.nan_to_num(y,nan=-1).tobytes()+g.tobytes()).hexdigest()}
    if (out/'config.json').exists(): signature['config_sha256']=base.sha(out/'config.json')
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=True); base.require(saved['signature']==signature,'Checkpoint provenance mismatch'); net.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); history=saved['history']; start=saved['epoch']; base.require(0<=start<=epochs,'Invalid checkpoint')
    for epoch in range(start,epochs):
        t=time.perf_counter(); order=np.random.default_rng(SEED+epoch).permutation(len(tr)); total=0.
        net.train(); net.tail.eval()
        for i in range(0,len(order),BATCH):
            ix=order[i:i+BATCH]; inp=torch.from_numpy(np.array(x[tr[ix]],copy=True)); yy=torch.from_numpy(y0[ix]); ww=torch.from_numpy(w[ix]); opt.zero_grad(set_to_none=True)
            loss=loss_fn(net(inp),yy,ww); base.require(torch.isfinite(loss).item(),'Nonfinite loss'); loss.backward(); opt.step(); total+=float(loss.detach())*len(ix)
        history.append({'epoch':epoch+1,'train_loss':total/len(tr),'seconds':time.perf_counter()-t})
        atomic_torch(ck,{'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'history':history,'signature':signature})
        print(tag,history[-1],flush=True)
    net.eval(); preds=[]; t=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(te),32): preds.append(torch.sigmoid(net(torch.from_numpy(np.array(x[te[i:i+32]],copy=True)))).numpy())
    s=np.concatenate(preds); base.require(np.isfinite(s).all(),'Nonfinite predictions'); s[:,~eligible]=np.nan
    final_tail=state_hash(net.tail)
    base.require(partial or initial_tail==final_tail,'Frozen encoder changed'); base.require(not partial or initial_tail!=final_tail,'Partial encoder did not update'); base.require(initial_projection==state_hash(net.tail.projection) and initial_norm==state_hash(net.tail.norm),'Frozen projection or norm changed')
    return te,s,eligible,history,{'fold':fold,'model':'partial' if partial else 'frozen','initial_head':initial_head,'initial_tail':initial_tail,'final_tail':final_tail,'trainable_parameters':sum(p.numel() for p in net.parameters() if p.requires_grad),'prediction_seconds':time.perf_counter()-t}

def smoke():
    # HF dependency is optional for synthetic tests. Exercise both known layer output conventions.
    from types import SimpleNamespace
    import tempfile
    class Block(nn.Module):
        def __init__(self,tuple_output): super().__init__(); self.linear=nn.Linear(32,32); self.tuple_output=tuple_output
        def forward(self,hidden_states,attention_mask=None,causal_attention_mask=None,output_attentions=False):
            h=hidden_states+self.linear(hidden_states); return (h,) if self.tuple_output else h
    class Vision(nn.Module):
        def __init__(self,tail): super().__init__(); self.tail=tail
        def forward(self,pixel_values,return_dict=True):
            h=self.tail.block(pixel_values); h=h[0] if isinstance(h,tuple) else h; return SimpleNamespace(pooler_output=self.tail.norm(h[:,0,:]))
    torch.set_num_threads(2); torch.manual_seed(42); rng=np.random.default_rng(42); n=24
    x=rng.normal(size=(n,5,32)).astype(np.float32); g=np.repeat(['a','b','c'],8); y=np.tile(np.arange(n)%2,(23,1)).T.astype(float); y[:,2:]=np.nan
    for mode in (True,False):
        tail=Tail(Block(mode),nn.LayerNorm(32),nn.Linear(32,512,bias=False)).eval(); vision=Vision(tail)
        a,e=capture(vision,tail,torch.from_numpy(x)); assert np.array_equal(a,x) and e.shape==(n,512)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); a=train_one(x,y,g,tail,'c',False,out,1); b=train_one(x,y,g,tail,'c',True,out,1); c=train_one(x,y,g,tail,'c',True,out,1)
            assert a[4]['initial_head']==b[4]['initial_head'] and a[4]['initial_tail']==b[4]['initial_tail']; assert b[4]['final_tail']!=b[4]['initial_tail']; assert np.array_equal(b[1],c[1],equal_nan=True); assert np.isnan(b[1][:,2:]).all()
    z=torch.zeros((1,2),requires_grad=True); loss_fn(z,torch.tensor([[1.,0.]]),torch.tensor([[1.,0.]])).backward(); assert z.grad[0,1]==0
    print('Synthetic smoke passed: tuple/tensor block, split parity, paired initialization, gradients, frozen tail, masked labels, checkpoint reload.')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['self-test','preflight','run','package']); ap.add_argument('--root',type=Path); a=ap.parse_args()
    if a.stage=='self-test': smoke(); return
    root=a.root.resolve(); prior=root/'artifacts/experiments/visual/resnet18_snapshot01'; out=prior.parent/'clip_vit_b32_finetune01'; out.mkdir(exist_ok=True,parents=True)
    target=out.parent/'clip_vit_b32_finetune01_results.zip'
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
    old=json.loads((prior/'run_config.json').read_text()); base.require(base.sha(prior/'snapshot/image_manifest.csv')==old['image_manifest_sha256']=='b9c9d25c4ae96d146999ae2510a609357bc7fc09292feabe51c2f5fd943a3190','Snapshot fingerprint mismatch')
    base.require(old['code_sha256']['run.py']=='fb16129149c5e43e4d2fb21b46a617482130ec120842f8aca8ceeaa9eff2e0f6','Baseline runner differs from approved experiment')
    for name,digest in old['code_sha256'].items(): base.require(base.sha(BASE/name)==digest,f'Baseline source changed: {name}')
    for name,digest in old['reference_sha256'].items(): base.require(base.sha(BASE/'reference'/name)==digest,f'Baseline reference changed: {name}')
    d,ref_embeddings,_,paths,hashes,_,model_name=base.load_snapshot(root,prior); base.require(model_name==MODEL_ID,'Baseline CLIP name mismatch')
    k=np.flatnonzero(d.game_id.isin(TRAIN).to_numpy()); d=d.iloc[k].reset_index(drop=True); ref_embeddings=np.ascontiguousarray(ref_embeddings[k]); paths=[paths[i] for i in k]; hashes=[hashes[i] for i in k]
    base.require(len(d)==3579 and set(d.game_id)==TRAIN,'Development membership mismatch')
    config={'snapshot_manifest_sha256':base.sha(prior/'snapshot/image_manifest.csv'),'baseline_code_sha256':base.sha(BASE/'run.py'),'pilot_code_sha256':base.sha(__file__),'folds':FOLDS,'seed':SEED,'epochs':EPOCHS,'batch':BATCH,'threads':2,'head_lr':.001,'tail_lr':.00001,'weight_decay':.0001,'weights':MODEL_ID,'torch':str(torch.__version__),'transformers':version('transformers'),'pillow':version('Pillow'),'protocol':'fixed epoch paired development pilot; no historical predictions; frozen post-LN and projection; only final vision block trainable; historical CLIP processor; no augmentation'}
    cp=out/'config.json'
    if cp.exists(): base.require(json.loads(cp.read_text())==json.loads(json.dumps(config)),'Configuration changed; preserve old run and use a new ID')
    else: base.atomic_json(cp,config)
    if (out/'COMPLETE.json').exists(): print('Already complete; package results.'); return
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    model,vision,tail,processor=load_model()
    provenance={'vision_sha256':state_hash(vision),'projection_sha256':state_hash(tail.projection),'processor_sha256':hashlib.sha256(json.dumps(processor.image_processor.to_dict(),sort_keys=True,default=str).encode()).hexdigest(),'model_id':MODEL_ID,'pilot_code_sha256':base.sha(__file__),'torch':str(torch.__version__),'transformers':version('transformers'),'pillow':version('Pillow')}
    pp=out/'encoder_provenance.json'
    if pp.exists(): base.require(json.loads(pp.read_text())==provenance,'CLIP weights or processor changed')
    else: base.atomic_json(pp,provenance)
    # Real local compatibility smoke, only original development images; no historical scoring.
    imgs=[]
    for ip,digest in zip(paths[:2],hashes[:2]):
        data=ip.read_bytes(); base.require(hashlib.sha256(data).hexdigest()==digest,'Image changed')
        with Image.open(io.BytesIO(data)) as im: imgs.append(im.convert('RGB'))
    a0,e0=capture(vision,tail,processor(images=imgs,return_tensors='pt')['pixel_values'].float())
    cos=np.sum(e0*ref_embeddings[:2],axis=1)/np.linalg.norm(ref_embeddings[:2],axis=1)
    base.require(a0.shape==(2,50,768) and min(cos)>=.995,'Local CLIP compatibility/embedding parity failed')
    print(f'Preflight passed: 3579 development frames; local CLIP split parity and original embedding cosine {cos.tolist()}. Scores only Minecraft and DOOM folds.',flush=True)
    if a.stage=='preflight': return
    if not (out/'prefix_features.npy').exists(): base.require(shutil.disk_usage(out).free>=2*1024**3,'Allow at least 2 GiB free for cache/checkpoints')
    x=cache_prefix(vision,tail,processor,paths,hashes,ref_embeddings,out,provenance); tail=copy.deepcopy(tail); del model,vision,processor
    y=d[base.LABELS].to_numpy(float); g=d.game_id.to_numpy(str); metrics=[]; histories=[]; meta=[]; preds=[]; supports=[]
    for fold in FOLDS:
        tr=g!=fold
        for partial in (False,True):
            te,s,eligible,h,m=train_one(x,y,g,tail,fold,partial,out); meta.append(m); kind=m['model']; histories.extend(dict(fold=fold,model=kind,**r) for r in h)
            rows=d.iloc[te][base.KEYS+['timestamp_s']].copy(); rows['model']=kind
            for j,label in enumerate(base.LABELS):
                yy=y[tr,j]; gg=g[tr]; supports.append(dict(fold=fold,model=kind,label=label,eligible=bool(eligible[j]),positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])))); metrics.append(dict(fold=fold,model=kind,label=label,eligible=bool(eligible[j]),**base.metric(y[te,j],s[:,j],.5))); rows['score_'+label]=s[:,j]
            preds.append(rows)
        base.require(meta[-1]['initial_head']==meta[-2]['initial_head'] and meta[-1]['initial_tail']==meta[-2]['initial_tail'],'Paired initialization mismatch')
    df=pd.DataFrame(metrics); df.to_csv(out/'metrics.csv',index=False); pd.DataFrame(histories).to_csv(out/'history.csv',index=False); pd.DataFrame(meta).to_csv(out/'model_info.csv',index=False); pd.DataFrame(supports).to_csv(out/'support.csv',index=False); pd.concat(preds).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    paired=df[df.eligible & (df.label_positive>=5)&(df.label_negative>=5)].copy(); counts=paired.groupby(['fold','label']).model.nunique(); base.require(len(counts)==16 and (counts==2).all() and set(paired.fold)==set(FOLDS),'Missing or unmatched tasks'); summary=paired.groupby(['fold','model']).agg(pairs=('auc','count'),auc=('auc','mean'),ap=('ap','mean'),balanced_accuracy=('balanced_accuracy','mean')).reset_index(); summary.to_csv(out/'summary.csv',index=False); print(summary.to_string(index=False),flush=True)
    base.atomic_json(out/'COMPLETE.json',{'status':'complete','pilot_only':True,'folds':FOLDS,'seed':SEED,'epochs':EPOCHS})
if __name__=='__main__': main()
