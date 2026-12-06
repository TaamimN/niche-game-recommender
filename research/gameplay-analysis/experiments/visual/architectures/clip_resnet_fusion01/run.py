"""Fixed six-game LOGO comparison of frozen CLIP and ResNet. No encoder training."""
import argparse, json, sys, time, zipfile, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'resnet18_snapshot01'
sys.path.insert(0,str(OLD))
import importlib.util
_spec=importlib.util.spec_from_file_location("resnet_snapshot_base",OLD/"run.py")
base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
from schema import LABELS, KEYS
LABELS=list(LABELS)
ALPHAS=(0.5,1.0)
OLD_CODE_SHA="5db95cf381a28ee98f173f22f8b49e82fe6c4420fe6cee3d37371d418303d58d"
DEVELOPMENT_PAIRS_SHA="1d161660a5e18b7aa2391588c86b90aa57ecf53ec3166f1e58b593682745f6e3"

def development_pairs():
    p=HERE/"development_pairs.csv"
    base.require(base.sha(p)==DEVELOPMENT_PAIRS_SHA,"Development pair manifest fingerprint mismatch")
    d=pd.read_csv(p)
    base.require(len(d)==50 and set(d.scope)=={"development_logo"} and set(d.game_id)==base.TRAIN and not d.duplicated(["scope","game_id","label"]).any(),"Invalid fixed development pair manifest")
    return d
EXPECTED_MANIFEST='b9c9d25c4ae96d146999ae2510a609357bc7fc09292feabe51c2f5fd943a3190'
EXPECTED_CODE={'run.py':'fb16129149c5e43e4d2fb21b46a617482130ec120842f8aca8ceeaa9eff2e0f6','dataset_adapter.py':'0ad7b4d9b4a0877a96bafd23df796bdb1eeb930be5bb68ebd94bb2fc33f6665f','schema.py':'ebe9d797eebb62037070d2c5653c02bf41ea934a0fbca247d0c2798156558ea0'}

def weights(y,g,alpha):
    w=np.zeros(len(y),dtype=float)
    for c in (0,1):
        k=y==c
        for game in np.unique(g[k]):
            z=k&(g==game); w[z]=float(z.sum())**(-alpha)
        w[k]*=len(y)/(2*w[k].sum())
    return w

def fused(c,r):
    # Each modality contributes half the squared norm; preserves the C=1 feature-scale comparison.
    return np.concatenate([c,r],axis=1)/np.float32(np.sqrt(2))

def load(root):
    for name,h in EXPECTED_CODE.items(): base.require(base.sha(OLD/name)==h,'Earlier runner source changed: '+name)
    old=root/'artifacts'/'experiments'/'visual'/'resnet18_snapshot01'
    base.require((old/'COMPLETE.json').is_file(),'Complete original ResNet experiment first')
    base.require(base.sha(old/'snapshot'/'image_manifest.csv')==EXPECTED_MANIFEST,'Original image manifest fingerprint differs')
    config=json.loads((old/'run_config.json').read_text()); base.require(config['image_manifest_sha256']==EXPECTED_MANIFEST,'Original config mismatch')
    for name,h in config['reference_sha256'].items(): base.require(base.sha(OLD/'reference'/name)==h,'Reference changed: '+name)
    for game in base.GAMES:
        base.require((old/'snapshot'/f'{game}.csv').is_file(),'Preserved annotation snapshot missing: '+game)
    d,c,m,paths,hashes,pairs,clipname=base.load_snapshot(root,old)
    chunks=[]; chunk_hashes={}
    for i in range(0,len(d),base.CHUNK):
        p=old/'resnet_chunks'/f'{i:05d}.npz'; chunk_hashes[p.name]=base.sha(p)
        with np.load(p,allow_pickle=False) as z:
            base.require(list(z['hashes'])==hashes[i:i+base.CHUNK],f'ResNet chunk identity mismatch: {p}')
            x=z['embeddings'].astype(np.float32)
        base.require(x.shape==(len(hashes[i:i+base.CHUNK]),512) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=.005),'Invalid ResNet chunk: '+str(p)); chunks.append(x)
    r=np.concatenate(chunks); mask=d.game_id.isin(base.TRAIN).to_numpy(); d=d.loc[mask].reset_index(drop=True)
    base.require(len(d)==3579 and set(d.game_id)==base.TRAIN,'Development membership mismatch')
    provenance=dict(image_manifest_sha256=EXPECTED_MANIFEST,reference_sha256=config['reference_sha256'],resnet_encoder_sha256=base.sha(old/'resnet_encoder.json'),resnet_chunks_sha256=chunk_hashes,clip_encoder=clipname,code_sha256=base.sha(__file__),training_games=sorted(base.TRAIN),rows=len(d),alphas=ALPHAS,threshold=.5,regularization_C=1,seed=42)
    provenance["development_pairs_sha256"]=DEVELOPMENT_PAIRS_SHA
    return d,c[mask],r[mask],m[mask],development_pairs(),provenance

def experiment(d,c,r,m,pairs,out):
    y=d[list(LABELS)].to_numpy(float); g=d.game_id.to_numpy(str)
    features={'clip':c,'resnet18':r,'concat_equal':fused(c,r)}
    metrics=[]; discrimination=[]; predictions=[]; support=[]; timings=[]
    for a in ALPHAS:
        scores={name:np.full_like(y,np.nan) for name in features}
        for game in sorted(set(g)):
            start=time.perf_counter(); tr=g!=game; te=~tr
            for j,label in enumerate(LABELS):
                k=tr&np.isfinite(y[:,j]); yy=y[k,j]; gg=g[k]; ok=base.coverage(yy,gg)
                support.append(dict(alpha=a,fold=game,label=label,trained=ok,positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0]))))
                if not ok: continue
                w=weights(yy,gg,a)
                for name,x in features.items():
                    t=time.perf_counter(); model=LogisticRegression(C=1.,max_iter=1000,random_state=42).fit(x[k],yy.astype(int),sample_weight=w)
                    scores[name][te,j]=model.predict_proba(x[te])[:,1]
                    timings.append(dict(alpha=a,fold=game,label=label,encoder=name,seconds=time.perf_counter()-t,iterations=int(model.n_iter_[0]),converged=bool(model.n_iter_[0]<1000)))
            print('Completed LOGO',a,game,round(time.perf_counter()-start,2),'seconds',flush=True)
        scores['late_mean']=(scores['clip']+scores['resnet18'])/2
        for name,s in scores.items():
            meta=dict(encoder=name,model='logistic',alpha=a,seed=42,split='logo')
            rr,dd=base.evaluate(d,m,s,'logo',meta); metrics.extend(rr); discrimination.extend(dd)
            p=d[KEYS+['timestamp_s']].copy()
            for key,v in meta.items(): p[key]=v
            for j,label in enumerate(LABELS): p['score_'+label]=s[:,j]
            predictions.append(p)
    df=pd.DataFrame(metrics); df.to_csv(out/'per_game_label_metrics.csv',index=False)
    pd.DataFrame(discrimination).to_csv(out/'pooled_vs_within_game.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    pd.DataFrame(support).to_csv(out/'training_support.csv',index=False); pd.DataFrame(timings).to_csv(out/'timings.csv',index=False)
    s=summarize(df,pairs)
    s.to_csv(out/'matched_summary.csv',index=False)
    print(s[s.minimum_per_eval_class==5].to_string(index=False),flush=True)
    return s

def summarize(df,pairs):
    keys=['scope','game_id','label']
    matched=pairs.loc[pairs.scope=='development_logo',keys]
    base.require(len(matched)>0 and not matched.duplicated().any(),'Missing or duplicate development pair manifest')
    direct=df[df['mode']=='direct']; fixed=direct.merge(matched,on=keys,validate='many_to_one')
    summary=[]
    for (a,name),v in fixed.groupby(['alpha','encoder']):
        base.require(len(v)==len(matched) and not v.duplicated(keys).any(),'Missing or duplicate matched tasks')
        for minimum in (1,5):
            q=v[(v.label_positive>=minimum)&(v.label_negative>=minimum)]
            base.require(len(q)>0 and q.auc.notna().all() and (q.n==q.known).all(),'Missing matched evaluation score')
            summary.append(dict(alpha=a,encoder=name,minimum_per_eval_class=minimum,pairs=len(q),**{col:float(q[col].mean()) for col in ['auc','ap','balanced_accuracy','sensitivity','specificity','precision']}))
    s=pd.DataFrame(summary)
    base.require(len(s)==16 and set(zip(s.alpha,s.encoder))=={(a,n) for a in ALPHAS for n in ('clip','resnet18','concat_equal','late_mean')},'Missing experimental configurations')
    return s

def validate_config(config,prov,out):
    new=json.loads(json.dumps(prov))
    if not config.exists():
        base.atomic_json(config,prov); return
    old=json.loads(config.read_text())
    if old==new: return
    # Only migrate the exact failed version, after all other input provenance matches.
    legacy=dict(new); legacy.pop('development_pairs_sha256'); legacy['code_sha256']=OLD_CODE_SHA
    base.require(old==legacy and not (out/'COMPLETE.json').exists(),'Run provenance changed; stop')
    backup=out/'run_config_before_summary_repair.json.bak'
    if backup.exists(): base.require(json.loads(backup.read_text())==old,'Unexpected backup provenance')
    else: backup.write_bytes(config.read_bytes())
    base.atomic_json(config,prov)
    print('Migrated failed-run configuration; unchanged snapshot and feature fingerprints.',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['preflight','run']); p.add_argument('--root',type=Path,required=True); a=p.parse_args(); root=a.root.resolve(); out=root/'artifacts'/'experiments'/'visual'/'clip_resnet_fusion01'
    d,c,r,m,pairs,prov=load(root); out.mkdir(parents=True,exist_ok=True)
    config=out/'run_config.json'
    validate_config(config,prov,out)
    print('Preflight passed: 3579 development frames; existing caches reused. No new or reserved games loaded. Historical games validated but not scored.',flush=True)
    if a.stage=='preflight': return
    if not (out/'COMPLETE.json').exists():
        with threadpool_limits(limits=2): s=experiment(d,c,r,m,pairs,out)
        base.require(set(s.loc[s.minimum_per_eval_class==5,'pairs'])=={41} and set(s.loc[s.minimum_per_eval_class==1,'pairs'])=={50},'Expected 41 primary and 50 two-class tasks')
        base.atomic_json(out/'COMPLETE.json',dict(status='complete',rows=len(d),primary_pairs=41))
    target=out.parent/'clip_resnet_fusion01_results.zip'; tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file() and f.suffix in ('.csv','.json','.gz'): z.write(f,f.name)
    with zipfile.ZipFile(tmp) as z: base.require(z.testzip() is None,'ZIP integrity failure')
    os.replace(tmp,target); print('Upload this results ZIP to Chat 1:',target,flush=True)
if __name__=='__main__': main()
