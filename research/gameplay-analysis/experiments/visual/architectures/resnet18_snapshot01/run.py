"""Read-only historical architecture comparison. No newly acquired games are read."""
import argparse, hashlib, inspect, json, os, platform, time, warnings, zipfile
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits
import joblib
from schema import LABELS, KEYS, SCHEMA_ID
from dataset_adapter import TRAIN, HOLDOUT, image_path

HERE=Path(__file__).resolve().parent
REF=HERE/'reference'
LABELS=list(LABELS)
GAMES=sorted(TRAIN|HOLDOUT)
SEEDS=(42,43,44)
MEAN=(.485,.456,.406); STD=(.229,.224,.225)
CHUNK=32

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def atomic_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True),encoding='utf-8'); os.replace(tmp,p)

def atomic_npz(p,**kwargs):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**kwargs)
    os.replace(tmp,p)

def identity(d): return list(map(tuple,d[KEYS].astype(str).to_numpy()))

def read_reference():
    conf=json.loads((REF/'config.json').read_text(encoding='utf-8'))
    require(set(conf['train_games'])==TRAIN and set(conf['holdout_games'])==HOLDOUT,'Reference split mismatch')
    require(conf['schema_id']==SCHEMA_ID,'Schema mismatch')
    m=pd.read_csv(REF/'training_membership.csv.gz',dtype={'budget':str})
    m=m[m.budget=='all_plus_minecraft']; first=m[m.seed==42].copy()
    require(len(first)==3579 and not first.duplicated(KEYS).any() and set(first.game_id)==TRAIN,'Invalid reference training membership')
    for seed in SEEDS:
        other=m[m.seed==seed]
        require(len(other)==3579 and set(map(tuple,other[KEYS+['timestamp_s']].to_numpy()))==set(map(tuple,first[KEYS+['timestamp_s']].to_numpy())),f'Full budget differs for seed {seed}')
    ev=pd.read_csv(REF/'evaluation_frames.csv')
    require(len(ev)==794 and not ev.duplicated(KEYS).any() and set(ev.game_id)==HOLDOUT,'Invalid reference evaluation membership')
    pairs=pd.read_csv(REF/'matched_pairs.csv'); pairs=pairs[pairs.comparison=='primary_matched'].copy()
    require(len(pairs[pairs.scope=='new_clean'])==8 and not pairs.duplicated(['scope','game_id','label']).any(),'Invalid fixed pairs')
    return conf,first,ev,pairs

def load_snapshot(root,out):
    conf,tr,ev,pairs=read_reference(); snap=out/'snapshot'; snap.mkdir(exist_ok=True)
    parts=[]; features=[]; margins=[]; paths=[]; hashes=[]; model_names=set()
    for game in GAMES:
        # Copy exact approved annotation bytes once; later additions to the active master cannot change this run.
        src=root/'annotations'/f'{game}.csv'; dst=snap/src.name
        if not dst.exists():
            require(sha(src)==conf['master_hashes'][game],f'Active master changed: {src}. Ask Chat 2 for archived snapshot, do not substitute.')
            data=src.read_bytes(); require(hashlib.sha256(data).hexdigest()==conf['master_hashes'][game],'Master changed during read')
            tmp=dst.with_suffix('.tmp'); tmp.write_bytes(data); os.replace(tmp,dst)
        require(sha(dst)==conf['master_hashes'][game],f'Snapshot master mismatch: {dst}')
        a=pd.read_csv(dst,dtype=str,keep_default_na=False)
        require(not a.duplicated(KEYS).any() and set(a.game_id)=={game},f'Invalid annotation identities: {game}')
        require(a['include'].isin(['0','1']).all() and a.review_status.isin(['provisional','reviewed','unreviewed']).all(),'Invalid annotation status')
        for label in LABELS: require(a[label].isin(['','0','1']).all(),f'Invalid label {label}')
        a=a[(a['include']=='1')&a.review_status.isin(['provisional','reviewed'])].copy()
        a['timestamp_s']=pd.to_numeric(a.timestamp_s,errors='raise')
        for label in LABELS: a[label]=pd.to_numeric(a[label],errors='coerce')
        ref=(tr if game in TRAIN else ev); ref=ref[ref.game_id==game]
        require(set(map(tuple,a[KEYS+['timestamp_s']].to_numpy()))==set(map(tuple,ref[KEYS+['timestamp_s']].to_numpy())),f'Exact membership mismatch {game}')
        a=a.sort_values(KEYS).reset_index(drop=True)
        if game in HOLDOUT:
            v=a.merge(ref,on=KEYS+['timestamp_s'],validate='one_to_one',suffixes=('','_ref'))
            require(np.array_equal(v[LABELS].to_numpy(float),v[[l+'_ref' for l in LABELS]].to_numpy(float),equal_nan=True),f'Evaluation labels mismatch {game}')
            a=a.merge(ref[KEYS+['new_campaign']],on=KEYS,validate='one_to_one')
        else: a['new_campaign']=False
        p=root/'features'/f'{game}.npz'; expected=conf['protected']['features\\'+p.name]
        require(sha(p)==expected,f'Frozen CLIP cache mismatch: {p}')
        with np.load(p,allow_pickle=False) as cache:
            require(str(cache['schema_id'].item())==SCHEMA_ID and list(cache['labels'])==LABELS,'Cache schema mismatch')
            table=pd.DataFrame({k:cache[k] for k in KEYS+['timestamp_s']}); table['_idx']=np.arange(len(table))
            require(not table.duplicated(KEYS).any(),'Duplicate cache keys')
            merged=a.merge(table,on=KEYS+['timestamp_s'],how='left',validate='one_to_one'); require(merged._idx.notna().all(),'Missing cache frames')
            ix=merged._idx.to_numpy(int); x=cache['embeddings'][ix].astype(np.float32); m=cache['margins'][ix].astype(np.float32)
            model_names.add(str(cache['model_name'].item()))
        require(x.shape==(len(a),512) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=.005),'Invalid CLIP features')
        require(m.shape==(len(a),23) and np.isfinite(m).all(),'Invalid CLIP margins')
        for key in identity(a):
            ip=image_path(root,*key); paths.append(ip); hashes.append(sha(ip))
        parts.append(a); features.append(x); margins.append(m)
    require(len(model_names)==1,'Mixed CLIP encoders')
    d=pd.concat(parts,ignore_index=True); require(len(d)==4373 and not d.duplicated(KEYS).any(),'Invalid dataset size')
    manifest=d[KEYS+['timestamp_s']].copy(); manifest['image_sha256']=hashes; manifest['relative_path']=[str(p.relative_to(root)) for p in paths]
    mp=snap/'image_manifest.csv'
    if mp.exists():
        old=pd.read_csv(mp,dtype=str); require(old.equals(manifest.astype(str)),'Image identity or bytes changed since first preflight')
    else:
        tmp=mp.with_suffix('.tmp'); manifest.to_csv(tmp,index=False); os.replace(tmp,mp)
    return d,np.concatenate(features),np.concatenate(margins),paths,hashes,pairs,model_names.pop()

def preprocess(image):
    # Preserve full HUD and aspect ratio; mean-color padding approximately zero after normalization.
    img=ImageOps.exif_transpose(image).convert('RGB')
    img=ImageOps.contain(img,(224,224),method=Image.Resampling.BILINEAR)
    canvas=Image.new('RGB',(224,224),tuple(round(v*255) for v in MEAN)); canvas.paste(img,((224-img.width)//2,(224-img.height)//2))
    a=np.asarray(canvas,dtype=np.float32)/255.; a=(a-np.array(MEAN,np.float32))/np.array(STD,np.float32)
    return np.ascontiguousarray(a.transpose(2,0,1))

def encoder(torch,weights):
    from torchvision.models import resnet18
    model=resnet18(weights=weights); model.fc=torch.nn.Identity(); model.eval(); model.requires_grad_(False); return model

def extract(paths,hashes,out,threads):
    import torch, torchvision
    from torchvision.models import ResNet18_Weights
    torch.set_num_threads(threads); torch.set_num_interop_threads(1)
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=encoder(torch,weights)
    state=hashlib.sha256()
    for k,v in model.state_dict().items(): state.update(k.encode()); state.update(v.cpu().numpy().tobytes())
    provenance=dict(encoder='torchvision.resnet18',weights=str(weights),weights_url=weights.url,encoder_state_sha256=state.hexdigest(),preprocess='224 square, full aspect-preserving bilinear resize, centered ImageNet-mean RGB pad, ImageNet normalization, EXIF transpose',pool='global average pooling',embedding='L2-normalized 512d',torch=torch.__version__,torchvision=torchvision.__version__,pillow=version('Pillow'),threads=threads,trainable_parameters=0)
    p=out/'resnet_encoder.json'
    if p.exists(): require(json.loads(p.read_text())==provenance,'Encoder configuration changed; use a new run ID')
    else: atomic_json(p,provenance)
    c=out/'resnet_chunks'; c.mkdir(exist_ok=True); chunks=[]; start_time=time.perf_counter(); new_frames=0; forward_seconds=0.0
    for i in range(0,len(paths),CHUNK):
        p=c/f'{i:05d}.npz'; h=hashes[i:i+CHUNK]
        if p.exists():
            with np.load(p,allow_pickle=False) as cached:
                require(list(cached['hashes'])==h,'Cached image hash mismatch'); x=cached['embeddings']
        else:
            inp=[]
            for ip,expected in zip(paths[i:i+CHUNK],h):
                require(sha(ip)==expected,f'Image changed during extraction: {ip}')
                with Image.open(ip) as im: inp.append(preprocess(im))
            start_forward=time.perf_counter()
            with torch.inference_mode(): x=torch.nn.functional.normalize(model(torch.from_numpy(np.stack(inp))),dim=1).numpy()
            forward_seconds+=time.perf_counter()-start_forward; new_frames+=len(h)
            atomic_npz(p,hashes=np.array(h),embeddings=x)
        require(x.shape==(len(h),512) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=.005),'Invalid ResNet feature chunk')
        chunks.append(x)
        if i%128==0 or i+CHUNK>=len(paths): print(f'ResNet features {min(i+CHUNK,len(paths))}/{len(paths)}',flush=True)
    atomic_json(out/'extraction_last_run.json',{'seconds_this_invocation':time.perf_counter()-start_time,'new_frames':new_frames,'reused_frames':len(paths)-new_frames,'forward_seconds_new_frames':forward_seconds,'forward_ms_per_new_frame':1000*forward_seconds/new_frames if new_frames else None,'note':'May include resumed cached chunks; not a cold runtime.'})
    return np.concatenate(chunks)

def coverage(y,g): return all(sum(y==c)>=5 and len(set(g[y==c]))>=2 for c in (0,1))
def class_game_weights(y,g):
    w=np.zeros(len(y))
    for c in (0,1):
        gs=np.unique(g[y==c])
        for game in gs:
            k=(y==c)&(g==game); w[k]=len(y)/(2*len(gs)*k.sum())
    return w

def probe(x,y,g,kind,seed):
    model=LogisticRegression(C=1.,max_iter=1000) if kind=='logistic' else MLPClassifier(hidden_layer_sizes=(16,),activation='relu',solver='lbfgs',alpha=1.,max_iter=400,random_state=seed)
    return model.fit(x,y.astype(int),sample_weight=class_game_weights(y,g))

def metric(y,s,t):
    known=np.isfinite(y); valid=known&np.isfinite(s); yy=y[valid].astype(int); ss=s[valid]; pos=int(sum(yy)); neg=len(yy)-pos
    tn,fp,fn,tp=confusion_matrix(yy,ss>=t,labels=[0,1]).ravel() if len(yy) else (0,0,0,0)
    return dict(known=int(known.sum()),unknown=int((~known).sum()),label_positive=int(sum(y==1)),label_negative=int(sum(y==0)),n=len(yy),positive=pos,negative=neg,auc=roc_auc_score(yy,ss) if pos and neg else np.nan,ap=average_precision_score(yy,ss) if pos and neg else np.nan,balanced_accuracy=(tp/pos+tn/neg)/2 if pos and neg else np.nan,sensitivity=tp/pos if pos else np.nan,specificity=tn/neg if neg else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def evaluate(d,margin,scores,split,meta):
    g=d.game_id.to_numpy(str); y=d[LABELS].to_numpy(float); new=d.new_campaign.to_numpy(bool); train=np.isin(g,list(TRAIN)); scopes={'development_logo':train} if split=='logo' else {'new_clean':new&~train&(g!='civilization_6'),'all_clean':~train&(g!='civilization_6'),'new_civ6':new&(g=='civilization_6'),'all_civ6':g=='civilization_6'}
    result=[]; discrimination=[]
    for scope,mask in scopes.items():
        for j,label in enumerate(LABELS):
            direct=scores[:,j]; fallback=direct.copy(); zero=meta['model']=='zero_shot'; missing=~np.isfinite(direct); fallback[missing]=margin[missing,j]
            # Map CLIP margins and probability scores to a common threshold for fallback classification only.
            fallback[~missing]=direct[~missing]-(0 if zero else .5)
            for game in sorted(set(g[mask])):
                k=mask&(g==game)
                for mode,s,t in [('direct',direct,0 if zero else .5),('fallback',fallback,0)]:
                    result.append(dict(**meta,scope=scope,game_id=game,label=label,mode=mode,available=bool(np.isfinite(direct[k]).all()),**metric(y[k,j],s[k],t)))
            # Pooled direct discrimination vs mean within-game discrimination (only defined pairs).
            p=metric(y[mask,j],direct[mask],0 if zero else .5); vals=[metric(y[mask&(g==game),j],direct[mask&(g==game)],0 if zero else .5)['auc'] for game in sorted(set(g[mask]))]; vals=[v for v in vals if np.isfinite(v)]
            discrimination.append(dict(**meta,scope=scope,label=label,pooled_auc=p['auc'],within_game_auc=np.mean(vals) if vals else np.nan,within_game_pairs=len(vals)))
    return result,discrimination

def run_probes(d,clip,resnet,margin,pairs,out,threads):
    g=d.game_id.to_numpy(str); y=d[LABELS].to_numpy(float); train=np.isin(g,list(TRAIN)); metrics=[]; disc=[]; pred=[]; support=[]; timings=[]; warn=[]
    for name,x,kind in [('clip',clip,'zero_shot'),('clip',clip,'logistic'),('clip',clip,'mlp'),('resnet18',resnet,'logistic'),('resnet18',resnet,'mlp')]:
        for seed in (42,) if kind=='zero_shot' else SEEDS:
            for split in ('logo','historical'):
                meta=dict(encoder=name,model=kind,seed=seed,split=split); start=time.perf_counter(); s=np.full_like(y,np.nan); models={}; fit_seconds=0.; predict_seconds=0.
                if kind=='zero_shot': s=margin.copy()
                else:
                    folds=[(game,train&(g!=game),g==game) for game in sorted(TRAIN)] if split=='logo' else [('full_train',train,~train)]
                    for fold,tr,te in folds:
                        for j,label in enumerate(LABELS):
                            k=tr&np.isfinite(y[:,j]); yy=y[k,j]; gg=g[k]; ok=coverage(yy,gg)
                            support.append(dict(**meta,fold=fold,label=label,positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])),trained=bool(ok)))
                            if not ok: continue
                            with warnings.catch_warnings(record=True) as ws:
                                warnings.simplefilter('always'); start_fit=time.perf_counter(); model=probe(x[k],yy,gg,kind,seed); fit_seconds+=time.perf_counter()-start_fit
                                start_predict=time.perf_counter(); s[te,j]=model.predict_proba(x[te])[:,1]; predict_seconds+=time.perf_counter()-start_predict
                            warn.extend(dict(**meta,fold=fold,label=label,category=w.category.__name__,message=str(w.message)) for w in ws)
                            if split=='historical': models[label]=model
                    if split=='historical': joblib.dump(dict(models=models,labels=LABELS,schema_id=SCHEMA_ID,training_games=sorted(TRAIN),**meta),out/f'{name}_{kind}_s{seed}.joblib')
                rr,dd=evaluate(d,margin,s,split,meta); metrics.extend(rr); disc.extend(dd)
                mask=train if split=='logo' else ~train; rows=d.loc[mask,KEYS+['timestamp_s']].copy()
                for k,v in meta.items(): rows[k]=v
                for j,label in enumerate(LABELS): rows['score_'+label]=s[mask,j]
                pred.append(rows); timings.append(dict(**meta,seconds=time.perf_counter()-start,fit_seconds=fit_seconds,predict_seconds=predict_seconds)); print('Completed',name,kind,seed,split,flush=True)
    df=pd.DataFrame(metrics); df.to_csv(out/'per_game_label_metrics.csv',index=False); pd.DataFrame(disc).to_csv(out/'pooled_vs_within_game.csv',index=False); pd.concat(pred).to_csv(out/'predictions.csv.gz',index=False,compression='gzip'); pd.DataFrame(support).to_csv(out/'training_support.csv',index=False); pd.DataFrame(timings).to_csv(out/'timings.csv',index=False); pd.DataFrame(warn,columns=['encoder','model','seed','split','fold','label','category','message']).to_csv(out/'warnings.csv',index=False)
    fixed=df.merge(pairs[['scope','game_id','label']],on=['scope','game_id','label'],how='inner',validate='many_to_one'); summary=[]
    for key,v in fixed.groupby(['encoder','model','seed','scope','mode']):
        for minimum in (1,5):
            vv=v[(v.label_positive>=minimum)&(v.label_negative>=minimum)]; n=len(vv); avail=int(vv.auc.notna().sum())
            row=dict(zip(['encoder','model','seed','scope','mode'],key),minimum_per_eval_class=minimum,expected_pairs=n,scored_pairs=avail,direct_available_pairs=int(vv.available.sum()))
            for col in ('auc','ap','balanced_accuracy','sensitivity','specificity','precision'):
                row[col+'_available_only']=vv[col].mean(); row[col+'_strict']=vv[col].mean() if n and vv[col].notna().all() else np.nan
            summary.append(row)
    ss=pd.DataFrame(summary); ss.to_csv(out/'matched_summary_by_seed.csv',index=False)
    group=['encoder','model','scope','mode','minimum_per_eval_class']; agg=ss.groupby(group).agg(seeds=('seed','count'),expected_pairs=('expected_pairs','min'),scored_pairs_min=('scored_pairs','min'),direct_available_pairs_min=('direct_available_pairs','min'),auc_mean=('auc_strict',lambda a:a.mean() if a.notna().all() else np.nan),auc_sd=('auc_strict','std'),balanced_accuracy_mean=('balanced_accuracy_strict',lambda a:a.mean() if a.notna().all() else np.nan),balanced_accuracy_sd=('balanced_accuracy_strict','std'),ap_mean=('ap_strict',lambda a:a.mean() if a.notna().all() else np.nan)).reset_index(); agg.to_csv(out/'matched_summary_across_seeds.csv',index=False)
    print(agg[(agg.scope=='new_clean')&(agg['mode']=='direct')&(agg.minimum_per_eval_class==1)].to_string(index=False),flush=True)

def self_test():
    import torch
    conf,tr,ev,pairs=read_reference(); assert len(LABELS)==23
    im=Image.new('RGB',(1280,720),(123,116,104)); a=preprocess(im); assert a.shape==(3,224,224) and np.isfinite(a).all()
    torch.set_num_threads(1)
    with torch.inference_mode(): x=encoder(torch,None)(torch.from_numpy(a[None])).numpy()
    assert x.shape==(1,512) and np.isfinite(x).all()
    y=np.array([0,0,0,1,1,1,1,1,0,0,0,1]); g=np.array(['a','a','b','a','b','b','b','b','b','b','b','a']); w=class_game_weights(y,g)
    assert coverage(y,g) and np.isclose(w.sum(),len(y)); assert np.isclose(w[y==1].sum(),w[y==0].sum())
    for kind in ('logistic','mlp'): assert probe(np.random.default_rng(42).normal(size=(len(y),8)),y,g,kind,42).predict_proba(np.zeros((2,8))).shape==(2,2)
    assert metric(np.array([0,1,np.nan]),np.array([.1,.9,.7]),.5)['balanced_accuracy']==1
    print('Self-test passed: actual reference manifests, synthetic preprocessing, untrained ResNet forward, probes and metrics. No pretrained weights or real snapshot used.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['self-test','preflight','run','package']); p.add_argument('--root',type=Path); p.add_argument('--threads',type=int,default=2); p.add_argument('--run-id',default='resnet18_snapshot01'); a=p.parse_args()
    if a.stage=='self-test': self_test(); return
    require(a.root is not None,'--root required'); root=a.root.resolve(); require(a.threads>0,'Threads must be positive'); require(a.run_id.replace('_','').isalnum(),'Invalid run ID')
    out=root/'artifacts'/'experiments'/'visual'/a.run_id
    if a.stage=='package':
        require((out/'COMPLETE.json').is_file(),'Run has not completed'); target=root/'artifacts'/'experiments'/'visual'/f'{a.run_id}_results.zip'; require(not target.exists(),f'Already exists: {target}')
        with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.glob('*')):
                if f.is_file() and f.suffix in ('.csv','.json','.gz'): z.write(f,f.name)
            z.write(out/'snapshot'/'image_manifest.csv','snapshot/image_manifest.csv')
        with zipfile.ZipFile(target) as z: require(z.testzip() is None,'Package CRC failure')
        print('Upload this results ZIP to Chat 1:',target); return
    require('sample_weight' in inspect.signature(MLPClassifier.fit).parameters,'scikit-learn >=1.7 required; do not change shared environment silently')
    out.mkdir(parents=True,exist_ok=True)
    if a.stage=='run': require(not (out/'COMPLETE.json').exists(),'Run already complete; use package or a new run ID')
    d,clip,marg,paths,hashes,pairs,clip_name=load_snapshot(root,out)
    conf=dict(snapshot='high_budget_import_01/all_plus_minecraft',train_games=sorted(TRAIN),historical_holdouts=sorted(HOLDOUT),reserved_untouched=['Hedgewars','FreedroidRPG','Dishonored'],reference_sha256={f.name:sha(f) for f in REF.iterdir()},code_sha256={f.name:sha(f) for f in HERE.glob('*.py')},image_manifest_sha256=sha(out/'snapshot'/'image_manifest.csv'),schema_id=SCHEMA_ID,clip_encoder=clip_name,seeds=SEEDS,threads=a.threads,versions={p:version(p) for p in ('numpy','pandas','scikit-learn','Pillow','torch','torchvision')},python=platform.python_version(),protocol='fixed probes and default thresholds; no tuning on historical evaluation; LOGO within six development games; 5 examples and 2 games per class; class/game weights identical to reference')
    p=out/'run_config.json'
    if p.exists(): require(json.loads(p.read_text())==json.loads(json.dumps(conf)),'Run configuration changed; use a new run ID')
    else: atomic_json(p,conf)
    print('Preflight passed: 3579 training and 794 historical evaluation frames. No new games loaded.',flush=True)
    if a.stage=='preflight': return
    resnet=extract(paths,hashes,out,a.threads)
    with threadpool_limits(limits=a.threads): run_probes(d,clip,resnet,marg,pairs,out,a.threads)
    atomic_json(out/'COMPLETE.json',{'status':'complete','rows':len(d),'image_manifest_sha256':conf['image_manifest_sha256']}); print('Finished. Run package stage to return reports.',flush=True)

if __name__=='__main__': main()
