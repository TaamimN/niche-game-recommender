"""Fixed-protocol nested within-game annotation learning curve; no production model writes."""
import argparse,hashlib,inspect,json,sys,warnings,zipfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import joblib,numpy as np,pandas as pd,sklearn
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from config.workspace_paths import ROOT,artifact,output
from pipeline.schema import KEYS,LABELS,SCHEMA_ID
from pipeline.data_io import load_features,load_annotations,align
from pipeline.train_classifier import coverage,fit
from pipeline.evaluate import metric
from tools.import_high_budget import BASE,GAMES,TRAIN,HOLD,sha,check,frozen

BUDGETS=[30,60,120,240,480,'all']
VARIABLE=['doom_eternal','stardew_valley']
FIXED=sorted(TRAIN-set(VARIABLE))
LABELS=list(LABELS)

def nested(indices,times,seed):
    # Equal-count chronological strata; random permutation within each stratum,
    # then round-robin across strata. Every later budget contains earlier ones.
    ix=np.asarray(indices)[np.argsort(times[indices],kind='stable')]
    rng=np.random.default_rng(seed); chunks=[rng.permutation(v) for v in np.array_split(ix,min(30,len(ix)))]
    return np.array([c[j] for j in range(max(map(len,chunks))) for c in chunks if j<len(c)],dtype=int)

def run_id(kind,budget,seed): return f'{kind}_{budget}_s{seed}'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--import-id',default='high_budget_import_01');p.add_argument('--output',default='high_budget_curve_01');p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    check(len(set(a.seeds))==len(a.seeds) and all(0<=s<2**31-10 for s in a.seeds) and a.threads>0,'Invalid seeds/threads')
    check('sample_weight' in inspect.signature(MLPClassifier.fit).parameters,'Existing MLP requires sklearn >= 1.7')
    imp=artifact(a.import_id,'visual'); journal=json.loads((imp/'journal.json').read_text(encoding='utf-8'));check(journal['status']=='committed','Import not committed')
    b=json.loads(BASE.read_text(encoding='utf-8'));protected=frozen(b)
    master=[ROOT/f'annotations/{g}.csv' for g in GAMES];before=[imp/'before'/f'{g}.csv' for g in GAMES]
    for g,m,o in zip(GAMES,master,before):
        check(sha(m)==journal['masters'][g]['after'] and sha(o)==journal['masters'][g]['before'],'Master or original snapshot changed; use an explicit new protocol')
    table,x,marg,encoder=load_features([ROOT/f'features/{g}.npz' for g in GAMES]);d,idx=align(table,load_annotations(master));x=x[idx];marg=marg[idx];d=d.reset_index(drop=True)
    old=load_annotations(before);old=old[(old.include==1)&(old.review_status!='unreviewed')];oldkeys=set(map(tuple,old[KEYS].to_numpy()))
    historical=np.array([tuple(r) in oldkeys for r in d[KEYS].to_numpy()]); games=d.game_id.to_numpy(str); y=d[LABELS].to_numpy(float);times=d.timestamp_s.to_numpy(float)
    check(set(games)==TRAIN|HOLD and sum(np.isin(games,list(TRAIN)))==3579 and sum(np.isin(games,list(HOLD)))==794,'Unexpected data composition')
    check(sum(historical&np.isin(games,list(TRAIN)))==727 and sum(historical&np.isin(games,list(HOLD)))==257,'Historical membership mismatch')
    h=np.flatnonzero(np.isin(games,list(HOLD)));hy=y[h];hg=games[h];hm=marg[h];hx=x[h];hn=~historical[h]
    fixed=np.flatnonzero(np.isin(games,FIXED)&historical);mcnew=np.flatnonzero((games=='minecraft')&~historical)
    check(len(fixed)==458 and len(mcnew)==112,'Unexpected fixed training counts')
    out=output(a.output,'visual');out.mkdir(parents=True)
    config=dict(status='running',import_id=a.import_id,master_hashes={g:sha(p) for g,p in zip(GAMES,master)},protected=protected,encoder=encoder,schema_id=SCHEMA_ID,seeds=a.seeds,budgets=BUDGETS,train_games=sorted(TRAIN),holdout_games=sorted(HOLD),primary='newly annotated Portal 2 and Monster Hunter: World frames; same recordings, not independent new sessions',exploratory='Civilization VI separately, contaminated recording',min_per_class=5,min_games_per_class=2,weights='unchanged pipeline.train_classifier.fit; class/game equalization',sampling='30 equal-count chronological strata, seeded shuffle within each, round robin; independent seed per game',minecraft_sensitivity='add 112 new Minecraft frames only at full DOOM/Stardew budget, paired by seed',frozen='historical models, not nested draws',thresholds={'clip':0,'supervised':.5},versions={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},source_hash=sha(Path(__file__)),fit_source_hash=sha(ROOT/'pipeline/train_classifier.py'),threads=a.threads)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    eval_rows=d.iloc[h][KEYS+['timestamp_s']+LABELS].copy();eval_rows['new_campaign']=hn;eval_rows.to_csv(out/'evaluation_frames.csv',index=False)
    results=[];train_rows=[];members=[];warnings_rows=[]
    def add(rid,method,budget,seed,scores,group):
        check(scores.shape==hy.shape,'Prediction shape mismatch');results.append(dict(run_id=rid,method=method,budget=str(budget),seed=str(seed),group=group,scores=scores))
    add('clip','clip','baseline','',hm,'baseline')
    for kind,model_id in [('logistic','iteration_03'),('mlp','iteration_03_mlp')]:
        bundle=joblib.load(artifact(model_id,'models')/'classifier.joblib');check(set(bundle['training_games'])==TRAIN and bundle['schema_id']==SCHEMA_ID,'Frozen model metadata mismatch')
        scores=np.full(hy.shape,np.nan)
        for j,label in enumerate(LABELS):
            if label in bundle['models']: scores[:,j]=bundle['models'][label].predict_proba(hx)[:,1]
        add('frozen_'+kind,kind,'historical','',scores,'frozen')
    start=time.monotonic()
    with threadpool_limits(limits=a.threads):
        for seed in a.seeds:
            orders={g:nested(np.flatnonzero(games==g),times,seed+i*100003) for i,g in enumerate(VARIABLE)}
            previous=set()
            for budget in BUDGETS+['all_plus_minecraft']:
                cap='all' if budget=='all_plus_minecraft' else budget
                chosen=np.concatenate([fixed]+[order if cap=='all' else order[:cap] for order in orders.values()]+([mcnew] if budget=='all_plus_minecraft' else []));chosen=np.sort(chosen)
                check(len(set(chosen))==len(chosen) and set(games[chosen])==TRAIN and previous<=set(chosen),'Non-nested or contaminated sample');previous=set(chosen)
                group='sensitivity' if budget=='all_plus_minecraft' else 'primary'
                for k in chosen: members.append(dict(seed=seed,budget=str(budget),**{c:d.at[k,c] for c in KEYS},timestamp_s=d.at[k,'timestamp_s'],historical=bool(historical[k])))
                for kind in ['logistic','mlp']:
                    rid=run_id(kind,budget,seed);scores=np.full(hy.shape,np.nan)
                    print(f'{rid}: {len(chosen)} training frames',flush=True)
                    for j,label in enumerate(LABELS):
                        v=chosen[np.isfinite(y[chosen,j])];yy=y[v,j];gg=games[v];ok=coverage(yy,gg,5,2)
                        row=dict(run_id=rid,method=kind,budget=str(budget),seed=seed,group=group,label=label,training_frames=len(chosen),positive=int(sum(yy==1)),negative=int(sum(yy==0)),unknown=len(chosen)-len(v),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])),trained=bool(ok))
                        train_rows.append(row)
                        if ok:
                            with warnings.catch_warnings(record=True) as ws:
                                warnings.simplefilter('always');model=fit(x[v],yy,gg,kind,seed);scores[:,j]=model.predict_proba(hx)[:,1]
                            for w in ws: warnings_rows.append(dict(run_id=rid,label=label,category=w.category.__name__,message=str(w.message)))
                    add(rid,kind,budget,seed,scores,group)
    pd.DataFrame(train_rows).to_csv(out/'training_support.csv',index=False);pd.DataFrame(members).to_csv(out/'training_membership.csv.gz',index=False,compression='gzip')
    pd.DataFrame(warnings_rows,columns=['run_id','label','category','message']).to_csv(out/'fit_warnings.csv',index=False)
    scopes={'new_clean':hn&(hg!='civilization_6'),'all_clean':hg!='civilization_6','new_civ6':hn&(hg=='civilization_6'),'all_civ6':hg=='civilization_6'}
    # All conditions are scored against identical known labels within each scope.
    pair_rows=[];assoc=[];pooled=[];raw=[]
    for r in results:
        scores=r['scores'];meta={k:v for k,v in r.items() if k!='scores'};isclip=r['method']=='clip';threshold=0 if isclip else .5
        frame=eval_rows[KEYS+['timestamp_s','new_campaign']].copy();frame.insert(0,'run_id',r['run_id'])
        for j,label in enumerate(LABELS): frame['score_'+label]=scores[:,j]
        raw.append(frame)
        for scope,mask in scopes.items():
            for j,label in enumerate(LABELS):
                for game in sorted(set(hg[mask])):
                    k=mask&(hg==game);target=hy[k,j];s=scores[k,j];avail=np.isfinite(s).all();known=np.isfinite(target)
                    for mode in ['direct','fallback']:
                        fallback=mode=='fallback' and not avail and not isclip
                        val=hm[k,j] if fallback else s;th=0 if fallback else threshold
                        pair_rows.append(dict(**meta,scope=scope,game_id=game,label=label,mode=mode,score_source='clip_fallback' if fallback else 'clip' if isclip else 'supervised' if avail else 'unavailable',available=bool(avail),known=int(known.sum()),unknown=int((~known).sum()),label_positive=int(sum(target==1)),label_negative=int(sum(target==0)),**metric(target,val,th)))
                    assoc.append(dict(**meta,scope=scope,game_id=game,label=label,available=bool(avail),n_frames=int(k.sum()),known=int(known.sum()),observed_positive_fraction=float(np.mean(target[known])) if known.any() else np.nan,mean_score=float(np.mean(s)) if avail else np.nan,mean_score_known=float(np.mean(s[known])) if avail and known.any() else np.nan,predicted_positive_fraction=float(np.mean(s>=threshold)) if avail else np.nan))
                # Pooled AUC can reward cross-game identity cues; report within-game AUC separately below.
                target=hy[mask,j];s=scores[mask,j];pooled.append(dict(**meta,scope=scope,label=label,**metric(target,s,threshold)))
    pairs=pd.DataFrame(pair_rows);pairs.to_csv(out/'per_game_label_metrics.csv',index=False);pd.DataFrame(assoc).to_csv(out/'game_associations.csv',index=False)
    direct=pairs[pairs['mode']=='direct'];within=direct.groupby(['run_id','scope','label'],as_index=False).agg(within_game_auc=('auc','mean'),within_game_two_class_pairs=('auc','count'))
    pd.DataFrame(pooled).merge(within,on=['run_id','scope','label'],validate='one_to_one').to_csv(out/'pooled_vs_within_game.csv',index=False)
    pd.concat(raw,ignore_index=True).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    # Fixed matched pair intersection across every primary budget/seed/method;
    # a second intersection also includes frozen and Minecraft sensitivity conditions.
    keycols=['scope','game_id','label'];eligible=direct[direct.auc.notna()];groups={}
    for name,runlist in [('primary_matched',[r['run_id'] for r in results if r['group'] in {'primary','baseline'}]),('all_matched',[r['run_id'] for r in results])]:
        sets=[set(map(tuple,eligible[eligible.run_id==rid][keycols].to_numpy())) for rid in runlist];groups[name]=set.intersection(*sets)
    pd.DataFrame([dict(comparison=name,**dict(zip(keycols,k))) for name,ks in groups.items() for k in sorted(ks)],columns=['comparison']+keycols).to_csv(out/'matched_pairs.csv',index=False)
    summary=[]
    for (rid,scope),d0 in pairs.groupby(['run_id','scope'],sort=False):
        meta=d0.iloc[0][['run_id','method','budget','seed','group','scope']].to_dict();d1=d0[d0['mode']=='direct'];two=(d1.label_positive>0)&(d1.label_negative>0)
        for mode,ds in [('available_only',d1[two]),('fallback_all',d0[(d0['mode']=='fallback')&(d0.label_positive>0)&(d0.label_negative>0)])]+[(name,d1[[tuple(row) in ks for row in d1[keycols].to_numpy()]]) for name,ks in groups.items()]:
            # Primary intersection isn't necessarily supported by frozen/sensitivity; do not silently average missing pairs.
            if mode in groups and ds.auc.isna().any(): continue
            summary.append(dict(**meta,comparison=mode,eligible_two_class_pairs=int(two.sum()),direct_supported_pairs=int((two&d1.available).sum()),direct_label_coverage=int(d1.loc[d1.available,'label'].nunique()),total_labels=len(LABELS),evaluated_pairs=int(ds.auc.notna().sum()),auc=ds.auc.mean(),balanced_accuracy=ds.balanced_accuracy.mean(),sensitivity=ds.sensitivity.mean(),specificity=ds.specificity.mean()))
    su=pd.DataFrame(summary);su.to_csv(out/'summary_by_seed.csv',index=False)
    measures=['auc','balanced_accuracy','sensitivity','specificity','direct_supported_pairs','direct_label_coverage','evaluated_pairs'];agg=su.groupby(['method','budget','group','scope','comparison'],sort=False)[measures].agg(['mean','std','count']);agg.columns=['_'.join(v) for v in agg.columns];agg.reset_index().to_csv(out/'summary_across_seeds.csv',index=False)
    # Paired seed differences isolate Minecraft's effect at full budget.
    p0=su[(su.group=='primary')&(su.budget=='all')];p1=su[su.group=='sensitivity'];ks=['method','seed','scope','comparison'];delta=p1.merge(p0,on=ks,suffixes=('_expanded','_fixed'),validate='one_to_one')
    for k in measures: delta[k+'_delta']=delta[k+'_expanded']-delta[k+'_fixed']
    delta[ks+[k+'_delta' for k in measures]].to_csv(out/'minecraft_sensitivity.csv',index=False)
    check(frozen(b)==protected,'Frozen input changed during experiment')
    for g,p in zip(GAMES,master): check(sha(p)==config['master_hashes'][g],'Master changed during experiment')
    config['status']='complete';config['elapsed_seconds']=time.monotonic()-start;config['runs']=len(results);(out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    with zipfile.ZipFile(out/'results.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.name not in {'results.zip','predictions.csv.gz'}: z.write(f,f.name)
    check(zipfile.ZipFile(out/'results.zip').testzip() is None,'Results archive corrupt')
    print('SUCCESS. Upload:',out/'results.zip',flush=True)

if __name__=='__main__': main()
