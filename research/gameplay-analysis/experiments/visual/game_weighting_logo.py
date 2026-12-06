"""Development-only, fixed snapshot LOGO class-conditional game weighting sensitivity."""
import argparse, hashlib, inspect, io, json, os, sys, time, warnings, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from config.workspace_paths import ROOT, index, inside, valid_name
from pipeline.schema import KEYS, LABELS, SCHEMA_ID
from pipeline.data_io import load_features, load_annotations, align
from pipeline.train_classifier import coverage, fit as original_fit
from pipeline.evaluate import metric as base_metric

ALPHAS=(0.,.25,.5,.75,1.)
RESERVED={'portal_2','monster_hunter_world','civilization_6','hedgewars','freedroid_rpg','dishonored'}
SNAPSHOT=Path(__file__).with_name('game_weighting_snapshot01.json')
LABELS=list(LABELS)
METRICS=['auc','average_precision','balanced_accuracy','sensitivity','specificity','precision']

def require(ok,message):
    if not ok: raise ValueError(message)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def weights(y,g,alpha):
    # Equal total class mass. At alpha=1 the historical game-within-class weights are recovered exactly.
    w=np.zeros(len(y),dtype=float)
    for c in (0,1):
        mask=y==c
        gs,n=np.unique(g[mask],return_counts=True)
        require(len(gs)>0,'Missing class')
        denom=np.sum(n.astype(float)**(1-alpha))
        for game,count in zip(gs,n):
            w[mask&(g==game)]=len(y)/(2*len(gs)*int(count)) if alpha==1 else len(y)/(2*denom*float(count)**alpha)
    require(np.isclose(w.sum(),len(y)) and all(np.isclose(w[y==c].sum(),len(y)/2) for c in (0,1)),'Invalid weight normalization')
    return w

def train(x,y,w,method,seed):
    model=(LogisticRegression(C=1.,max_iter=1000) if method=='logistic' else
           MLPClassifier(hidden_layer_sizes=(16,),activation='relu',solver='lbfgs',alpha=1.,max_iter=400,random_state=seed))
    return model.fit(x,y.astype(int),sample_weight=w)

def metric(y,s,threshold):
    r=base_metric(y,s,threshold);v=np.isfinite(y)&np.isfinite(s)
    r['average_precision']=float(average_precision_score(y[v],s[v])) if r['positive'] and r['negative'] else np.nan
    r['precision']=r['tp']/(r['tp']+r['fp']) if r['tp']+r['fp'] else np.nan
    return r

def run_id(method,alpha,seed): return f'{method}_a{round(alpha*100):03d}_s{seed}'

def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');os.replace(tmp,path)

def fold_file(out,rid,game):return out/'checkpoints'/f'{rid}__{game}.zip'

def save_fold(path,scores,meta):
    tmp=path.with_suffix('.tmp');buf=io.BytesIO();np.save(buf,scores,allow_pickle=False)
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('scores.npy',buf.getvalue());z.writestr('fold.json',json.dumps(meta))
    os.replace(tmp,path)

def load_fold(path,identity,n):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,f'Corrupt checkpoint {path}')
        meta=json.loads(z.read('fold.json'));scores=np.load(io.BytesIO(z.read('scores.npy')),allow_pickle=False)
    require(meta['identity']==identity and scores.shape==(n,len(LABELS)),f'Checkpoint mismatch {path}')
    require(np.all(np.isnan(scores)|((scores>=0)&(scores<=1))),f'Invalid score {path}')
    return scores,meta

def compute_fold(x,y,games,game,method,alpha,seed):
    ev=games==game; scores=np.full((int(ev.sum()),len(LABELS)),np.nan);support=[];contributions=[];warn=[];cost=[]
    for j,label in enumerate(LABELS):
        tr=(~ev)&np.isfinite(y[:,j]);yy=y[tr,j];gg=games[tr];ok=coverage(yy,gg,5,2)
        support.append(dict(label=label,positive=int(sum(yy==1)),negative=int(sum(yy==0)),unknown=int(sum(~ev)-sum(tr)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])),trained=bool(ok)))
        if not ok:continue
        w=weights(yy,gg,alpha)
        for group in sorted(set(gg)):
            for c in (0,1):
                mask=(gg==group)&(yy==c);mass=float(w[mask].sum())
                contributions.append(dict(label=label,training_game=group,target=c,samples=int(mask.sum()),weight_sum=mass,share_all=mass/len(w),share_within_class=2*mass/len(w)))
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always');start=time.perf_counter();model=train(x[tr],yy,w,method,seed);fit_s=time.perf_counter()-start
            start=time.perf_counter();scores[:,j]=model.predict_proba(x[ev])[:,1];predict_s=time.perf_counter()-start
        cost.append(dict(label=label,fit_seconds=fit_s,predict_seconds=predict_s,training_known=int(tr.sum()),evaluation_frames=int(ev.sum())))
        warn.extend(dict(label=label,category=q.category.__name__,message=str(q.message)) for q in ws)
    return scores,dict(support=support,contributions=contributions,warnings=warn,cost=cost)

def summarize(out,runs,meta_runs,d,y,games,marg):
    rows=[];pooled=[];raw=[]
    for rid,s in runs.items():
        meta=meta_runs[rid];th=0 if meta['method']=='clip' else .5
        frame=d[KEYS+['timestamp_s']].copy();frame.insert(0,'run_id',rid)
        for j,label in enumerate(LABELS):
            frame['score_'+label]=s[:,j]
            for game in sorted(set(games)):
                k=games==game;target=y[k,j];val=s[k,j];available=bool(np.isfinite(val).all())
                for mode in ('direct','fallback'):
                    fallback=mode=='fallback' and not available
                    rows.append(dict(**meta,game_id=game,label=label,mode=mode,available=available,known=int(np.isfinite(target).sum()),label_positive=int(sum(target==1)),label_negative=int(sum(target==0)),**metric(target,marg[k,j] if fallback else val,0 if fallback else th)))
            # Different folds use different fitted models. Use common finite prediction support across runs for pooled comparisons.
            common=np.logical_and.reduce([np.isfinite(v[:,j]) for v in runs.values()]);known=np.isfinite(y[:,j])&common
            pooled.append(dict(**meta,label=label,scope='common_oof_support',**metric(y[known,j],s[known,j],th)))
        raw.append(frame)
    pairs=pd.DataFrame(rows);direct=pairs[pairs['mode']=='direct'];keys=['game_id','label']
    eligible=direct[direct.auc.notna()];common=set.intersection(*[set(map(tuple,eligible[eligible.run_id==rid][keys].to_numpy())) for rid in runs]);good=set(map(tuple,eligible[(eligible.label_positive>=5)&(eligible.label_negative>=5)][keys].to_numpy()))&common
    require(bool(good),'No matched tasks with five of each class')
    matched=pd.DataFrame([dict(game_id=g,label=l,primary_min5=(g,l) in good) for g,l in sorted(common)])
    summary=[]
    for rid in runs:
        ds=direct[direct.run_id==rid];two=(ds.label_positive>0)&(ds.label_negative>0)
        for name,subset in [('matched_min5',ds[[tuple(v) in good for v in ds[keys].to_numpy()]]),('matched_any_two_class',ds[[tuple(v) in common for v in ds[keys].to_numpy()]]),('available_two_class',ds[two&ds.available]),('fallback_two_class',pairs[(pairs.run_id==rid)&(pairs['mode']=='fallback')&(pairs.label_positive>0)&(pairs.label_negative>0)])]:
            summary.append(dict(**meta_runs[rid],comparison=name,pairs=int(subset.auc.notna().sum()),eligible_pairs=int(two.sum()),available_pairs=int((two&ds.available).sum()),available_fold_labels=int(ds.available.sum()),total_fold_labels=len(ds),**{k:subset[k].mean() for k in METRICS}))
    su=pd.DataFrame(summary);primary=su[su.comparison=='matched_min5'];agg=su.groupby(['method','alpha','comparison'],dropna=False)[METRICS+['pairs','available_fold_labels']].agg(['mean','std','count']);agg.columns=['_'.join(c) for c in agg.columns];agg=agg.reset_index()
    # Choose alpha by macro AUC on common min5 pairs, averaged over the selected MLP seeds. Ties prefer historical alpha=1.
    selection=[]
    for method in sorted(set(primary.method)-{'clip'}):
        av=primary[primary.method==method].groupby('alpha').auc.mean();best=float(av.max());chosen=max(float(a) for a,v in av.items() if best-v<=1e-12)
        selection.append(dict(method=method,selected_alpha=chosen,development_auc=float(av[chosen]),historical_alpha1_auc=float(av[1.]),matched_tasks=len(good),criterion='mean macro AUC on fixed min5 development pairs; exact ties prefer larger alpha',interpretation='selection estimate, not independent test'))
    p=pd.DataFrame(pooled);within=direct[direct.auc.notna()].copy();within=within[[tuple(v) in common for v in within[keys].to_numpy()]];w=within.groupby(['run_id','label'],as_index=False).agg(within_game_auc=('auc','mean'),within_game_pairs=('auc','count'));p=p.merge(w,on=['run_id','label'],how='left')
    pairs.to_csv(out/'per_game_label_metrics.csv',index=False);matched.to_csv(out/'matched_pairs.csv',index=False);su.to_csv(out/'summary_by_seed.csv',index=False);agg.to_csv(out/'summary_across_seeds.csv',index=False);pd.DataFrame(selection).to_csv(out/'development_selection.csv',index=False);p.to_csv(out/'pooled_vs_within_game.csv',index=False)
    # Per-game/label changes relative to alpha=1, using the same fold, seed, method and target.
    a=direct[direct.method!='clip'];baseline=a[a.alpha==1][['method','seed','game_id','label']+METRICS];delta=a.merge(baseline,on=['method','seed','game_id','label'],suffixes=('','_alpha1'),validate='many_to_one')
    for k in METRICS:delta[k+'_delta']=delta[k]-delta[k+'_alpha1']
    delta[['run_id','method','alpha','seed','game_id','label','label_positive','label_negative']+[k+'_delta' for k in METRICS]].to_csv(out/'paired_alpha1_deltas.csv',index=False)
    pd.concat(raw,ignore_index=True).to_csv(out/'oof_predictions.csv.gz',index=False,compression='gzip')
    return len(common),len(good),selection

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='game_weighting_logo_12_games_01');p.add_argument('--mlp-seeds',nargs='+',type=int,default=[42]);p.add_argument('--threads',type=int,default=1);p.add_argument('--resume',action='store_true');a=p.parse_args()
    require(a.threads>0 and len(set(a.mlp_seeds))==len(a.mlp_seeds) and all(0<=s<2**31 for s in a.mlp_seeds),'Invalid threads/seeds')
    require('sample_weight' in inspect.signature(MLPClassifier.fit).parameters,'Requires existing sklearn >=1.7')
    snap=json.loads(SNAPSHOT.read_text());gs=sorted(snap['counts']);require(len(gs)==12 and not(set(gs)&RESERVED),'Invalid development game set')
    for f,h in snap['hashes'].items():require(sha(ROOT/f)==h,f'Snapshot fingerprint mismatch: {f}')
    t,x,marg,encoder=load_features([ROOT/f'features/{g}.npz' for g in gs]);d,idx=align(t,load_annotations([ROOT/f'annotations/{g}.csv' for g in gs]));d=d.reset_index(drop=True);x=x[idx];marg=marg[idx];y=d[LABELS].to_numpy(float);games=d.game_id.to_numpy(str)
    require(encoder==snap['encoder'] and SCHEMA_ID==snap['schema_id'] and x.shape==(3790,512),'Unexpected encoder/schema/dimensions');require(d.game_id.value_counts().to_dict()==snap['counts'],'Unexpected dataset counts')
    valid_name(a.output);ix=index();require(a.output not in ix['artifacts'],'Cannot overwrite indexed artifact');out=inside(Path(ix['output_roots']['visual'])/a.output);plan=dict(snapshot_sha256=sha(SNAPSHOT),inputs=snap,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__).resolve(),ROOT/'pipeline/train_classifier.py',ROOT/'pipeline/data_io.py',ROOT/'pipeline/schema.py',ROOT/'pipeline/evaluate.py']},alphas=list(ALPHAS),mlp_seeds=a.mlp_seeds,logistic_seed=42,threads=a.threads,versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),minimum_training_per_class=5,minimum_training_games_per_class=2,primary_minimum_evaluation_per_class=5,thresholds=dict(clip=0,supervised=.5),weighting='within each class, n_game_class**(-alpha), normalize each class to N/2',reserved=sorted(RESERVED))
    # Resume must check exact plan before reuse.
    if out.exists():
        require(a.resume and (out/'run_plan.json').is_file(),'Output exists; use --resume for same run or --output new_id');require(json.loads((out/'run_plan.json').read_text())==plan,'Resume plan differs');require(not (out/f'{a.output}_results.zip').exists(),'Completed result already exists')
    else:out.mkdir(parents=True);atomic_json(out/'run_plan.json',plan)
    (out/'checkpoints').mkdir(exist_ok=True)
    d[KEYS+['timestamp_s','include','review_status']+LABELS].to_csv(out/'development_frames.csv',index=False)
    runs={'clip':marg};meta_runs={'clip':dict(run_id='clip',method='clip',alpha=-1.,seed=-1)};tables={k:[] for k in ('support','contributions','warnings','cost')};jobs=[(m,a0,s) for m,seeds in [('logistic',[42]),('mlp',a.mlp_seeds)] for a0 in ALPHAS for s in seeds]
    with threadpool_limits(limits=a.threads):
        # Guard against drift from historical fit at alpha=1 on a deterministic known-class fixture.
        j=LABELS.index('combat_present');tr=(games!=gs[0])&np.isfinite(y[:,j]);yy=y[tr,j];gg=games[tr];require(coverage(yy,gg,5,2),'Combat fixture unsupported')
        for kind in ('logistic','mlp'):
            ref=original_fit(x[tr],yy,gg,kind,42);actual=train(x[tr],yy,weights(yy,gg,1.),kind,42);require(np.allclose(ref.predict_proba(x[:32]),actual.predict_proba(x[:32]),rtol=1e-7,atol=1e-8),f'Alpha1 differs from original {kind}')
        for method,alpha,seed in jobs:
            rid=run_id(method,alpha,seed);meta=dict(run_id=rid,method=method,alpha=alpha,seed=seed);meta_runs[rid]=meta;scores=np.full(y.shape,np.nan)
            for game in gs:
                k=games==game;path=fold_file(out,rid,game);identity=dict(**meta,fold=game,plan_sha256=sha(out/'run_plan.json'))
                if path.exists():s,f=load_fold(path,identity,int(k.sum()));print('Reused',rid,game,flush=True)
                else:
                    print('Training',rid,'held-out',game,flush=True);s,f=compute_fold(x,y,games,game,method,alpha,seed);f['identity']=identity;save_fold(path,s,f)
                scores[k]=s
                for name in tables:tables[name].extend(dict(**meta,fold=game,**row) for row in f[name])
            runs[rid]=scores
    for name,rows in tables.items():
        columns=['run_id','method','alpha','seed','fold','label','category','message'] if name=='warnings' and not rows else None
        pd.DataFrame(rows,columns=columns).to_csv(out/f'{name}.csv',index=False)
    contributions=pd.DataFrame(tables['contributions'])
    contributions.groupby(['run_id','method','alpha','seed','fold','label','training_game'],as_index=False)[['samples','weight_sum','share_all']].sum().to_csv(out/'game_total_contributions.csv',index=False)
    n,ng,selection=summarize(out,runs,meta_runs,d,y,games,marg)
    for f,h in snap['hashes'].items():require(sha(ROOT/f)==h,f'Protected input changed during run: {f}')
    atomic_json(out/'completion.json',dict(status='complete',runs=len(runs),folds=len(jobs)*len(gs),matched_any=n,matched_min5=ng,selection=selection))
    archive=out/f'{a.output}_results.zip';tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file() and f!=tmp and f!=archive:z.write(f,f.name)
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Corrupt result archive')
    os.replace(tmp,archive);print('SUCCESS. UPLOAD:',archive.resolve(),flush=True)

if __name__=='__main__':main()
