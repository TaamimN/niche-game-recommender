"""Fixed-budget game diversity comparison; no production model writes."""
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
from pipeline.evaluate import metric as base_metric
from sklearn.metrics import average_precision_score
def metric(y,s,threshold):
    r=base_metric(y,s,threshold); valid=np.isfinite(y)&np.isfinite(s)
    r["average_precision"]=average_precision_score(y[valid],s[valid]) if r["positive"] and r["negative"] else np.nan
    r["precision"]=r["tp"]/(r["tp"]+r["fp"]) if r["tp"]+r["fp"] else np.nan
    return r
from tools.import_high_budget import BASE,GAMES,TRAIN,HOLD,sha,check,frozen

NEW={'supertux': {'game_id': 'supertux', 'batch_included': 40, 'batch_excluded': 0, 'already_merged': False, 'master_before_sha256': '497bbb074c98dbc278b3cedd8e0b64c7bc9c2e215cc467de5d627c318bc53ac0', 'master_after_sha256': '2cc4946e19b8129fac141bfca4cb812b7cb02d6dc23ca74bfc4076ec82ac7bfd', 'cache_sha256': '80feaf9287bd439f390634d84cc0ce24dbd2df8433bb2fe57290f1216b82d9e8', 'total_frames': 60, 'included_reviewed': 40, 'excluded_reviewed': 0, 'unreviewed': 20}, 'veloren': {'game_id': 'veloren', 'batch_included': 40, 'batch_excluded': 0, 'already_merged': False, 'master_before_sha256': 'a4fe66bfe886f4fa846afd428d4655d57d3f265fc604217f110460582b4ab06d', 'master_after_sha256': '4dfcdd4c617f5f3dd2fde85204689504810d05c77e2ab56610fd3244cd7c64e1', 'cache_sha256': 'a651378870989fcc4efcb2c09f1c427471377172f08aba2c1f47269f5777e5a1', 'total_frames': 60, 'included_reviewed': 40, 'excluded_reviewed': 0, 'unreviewed': 20}, 'junk_runner_64': {'game_id': 'junk_runner_64', 'batch_included': 38, 'batch_excluded': 2, 'already_merged': False, 'master_before_sha256': 'cf0e8932fb9dfbe0ced379193d18740497219bd3347c2d5538992ef93fde8401', 'master_after_sha256': '4b845f98d4ef35fc13960b50516e99ddf6175561f5e4ae29d8c1433901e7898c', 'cache_sha256': '8d21b49a1db692f7bddbd4901b8541fd1f7cfcf913cdf48e185b7f07c0667f16', 'total_frames': 57, 'included_reviewed': 38, 'excluded_reviewed': 2, 'unreviewed': 17}, 'zero_ad': {'game_id': 'zero_ad', 'batch_included': 19, 'batch_excluded': 21, 'already_merged': False, 'master_before_sha256': 'fb984a62d8a0a1631549e64ddaf4d0ff71902f220b5102b86684212c0a3b478c', 'master_after_sha256': 'ebfd468bdfb64055a30dfd99488e4d62cfdb1123d40bb176d2560185c532f57c', 'cache_sha256': '724f58a65e3f6aaf8ed131c7017faaad95fa68c70da38ca3351e9f90c0d00b32', 'total_frames': 90, 'included_reviewed': 19, 'excluded_reviewed': 21, 'unreviewed': 50}, 'xonotic': {'game_id': 'xonotic', 'batch_included': 39, 'batch_excluded': 1, 'already_merged': False, 'master_before_sha256': '7e73fde58bdbeba8e3d02f327c3e6962603f2ddf5fcc4d3b6d6595b3d9e42d4f', 'master_after_sha256': '6f5ba3d187b7d84c0717ea98a7478fe4bfebaba9e5377066efc2d4bf66776b72', 'cache_sha256': '91f677a6c14dfc0298e984f74ca78a22e0d1b856316a1adb112f91f27eb4d44f', 'total_frames': 46, 'included_reviewed': 39, 'excluded_reviewed': 1, 'unreviewed': 6}, 'fez': {'game_id': 'fez', 'batch_included': 35, 'batch_excluded': 5, 'already_merged': False, 'master_before_sha256': '29177084ff2034d49dbec6d12ddfd31d643e1392a6409b9e37a9093b7e6d4cd3', 'master_after_sha256': 'e5cd1a0bcadead001717db75833e98a6d4b79a5f0ecadfae9a59124521e33854', 'cache_sha256': '91bc4e96cc6d4584f9ad78b7a349d5c98a3bc7bebbd2040431b9208020ae08a3', 'total_frames': 56, 'included_reviewed': 35, 'excluded_reviewed': 5, 'unreviewed': 16}}
NEW_GAMES=set(NEW)
ALL_GAMES=sorted(set(GAMES)|NEW_GAMES)
LABELS=list(LABELS)
BUDGETS=["six_727","twelve_727","six_3579","twelve_3579","twelve_3790"]

def nested(indices,times,seed):
    # Equal-count chronological strata; random permutation within each stratum,
    # then round-robin across strata. Every later budget contains earlier ones.
    ix=np.asarray(indices)[np.argsort(times[indices],kind='stable')]
    rng=np.random.default_rng(seed); chunks=[rng.permutation(v) for v in np.array_split(ix,min(30,len(ix)))]
    return np.array([c[j] for j in range(max(map(len,chunks))) for c in chunks if j<len(c)],dtype=int)

def allocate(counts,total):
    # Hamilton apportionment, deterministic ties by game ID.
    exact={g:total*n/sum(counts.values()) for g,n in counts.items()}
    out={g:int(v) for g,v in exact.items()}
    for g in sorted(counts,key=lambda g:(-(exact[g]-out[g]),g))[:total-sum(out.values())]: out[g]+=1
    check(sum(out.values())==total and all(0<out[g]<=counts[g] for g in out),'Invalid allocation')
    return out

def run_id(kind,budget,seed): return f'{kind}_{budget}_s{seed}'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--import-id',default='high_budget_import_01');p.add_argument('--output',default='game_diversity_12_games_01');p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    check(len(set(a.seeds))==len(a.seeds) and all(0<=s<2**31-10 for s in a.seeds) and a.threads>0,'Invalid seeds/threads')
    check('sample_weight' in inspect.signature(MLPClassifier.fit).parameters,'Existing MLP requires sklearn >= 1.7')
    imp=artifact(a.import_id,'visual'); journal=json.loads((imp/'journal.json').read_text(encoding='utf-8'));check(journal['status']=='committed','Import not committed')
    b=json.loads(BASE.read_text(encoding='utf-8'));protected=frozen(b)
    master=[ROOT/f'annotations/{g}.csv' for g in GAMES];before=[imp/'before'/f'{g}.csv' for g in GAMES]
    for g,m,o in zip(GAMES,master,before):
        check(sha(m)==journal['masters'][g]['after'] and sha(o)==journal['masters'][g]['before'],'Master or original snapshot changed; use an explicit new protocol')
    for g,r in NEW.items():
        check(sha(ROOT/f'annotations/{g}.csv')==r['master_after_sha256'],f'New master changed: {g}')
        check(sha(ROOT/f'features/{g}.npz')==r['cache_sha256'],f'New cache changed: {g}')
    master=[ROOT/f'annotations/{g}.csv' for g in ALL_GAMES]
    table,x,marg,encoder=load_features([ROOT/f'features/{g}.npz' for g in ALL_GAMES]);d,idx=align(table,load_annotations(master));x=x[idx];marg=marg[idx];d=d.reset_index(drop=True)
    old=load_annotations(before);old=old[(old.include==1)&(old.review_status!='unreviewed')];oldkeys=set(map(tuple,old[KEYS].to_numpy()))
    historical=np.array([tuple(r) in oldkeys for r in d[KEYS].to_numpy()]); games=d.game_id.to_numpy(str); y=d[LABELS].to_numpy(float);times=d.timestamp_s.to_numpy(float)
    check(set(games)==TRAIN|HOLD|NEW_GAMES and sum(np.isin(games,list(TRAIN)))==3579 and sum(np.isin(games,list(HOLD)))==794,'Unexpected data composition')
    check(sum(historical&np.isin(games,list(TRAIN)))==727 and sum(historical&np.isin(games,list(HOLD)))==257,'Historical membership mismatch')
    h=np.flatnonzero(np.isin(games,list(HOLD)));hy=y[h];hg=games[h];hm=marg[h];hx=x[h];hn=~historical[h]
    new_indices=np.flatnonzero(np.isin(games,list(NEW_GAMES)))
    check(len(new_indices)==211 and all(sum(games==g)==r['batch_included'] for g,r in NEW.items()),'New data composition mismatch')
    old_counts={g:int(sum((games==g)&historical)) for g in sorted(TRAIN)}
    full_counts={g:int(sum(games==g)) for g in sorted(TRAIN)}
    low_reduced=allocate(old_counts,727-211); high_reduced=allocate(full_counts,3579-211)
    out=output(a.output,'visual');out.mkdir(parents=True)
    config=dict(status='running',import_id=a.import_id,master_hashes={g:sha(p) for g,p in zip(ALL_GAMES,master)},protected=protected,encoder=encoder,schema_id=SCHEMA_ID,seeds=a.seeds,budgets=BUDGETS,train_games=sorted(TRAIN|NEW_GAMES),old_counts=old_counts,full_counts=full_counts,low_reduced=low_reduced,high_reduced=high_reduced,new_inputs=NEW,holdout_games=sorted(HOLD),primary='newly annotated Portal 2 and Monster Hunter: World frames; same recordings, not independent new sessions',exploratory='Civilization VI separately, contaminated recording',min_per_class=5,min_games_per_class=2,weights='unchanged pipeline.train_classifier.fit; class/game equalization',sampling='30 equal-count chronological strata, seeded shuffle within each, round robin; proportional replacement from old games, all 211 new included frames; paired by seed',frozen='historical models, not nested draws',thresholds={'clip':0,'supervised':.5},versions={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},source_hash=sha(Path(__file__)),fit_source_hash=sha(ROOT/'pipeline/train_classifier.py'),threads=a.threads)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    eval_rows=d.iloc[h][KEYS+['timestamp_s']+LABELS].copy();eval_rows['new_campaign']=hn;eval_rows.to_csv(out/'evaluation_frames.csv',index=False)
    results=[];train_rows=[];members=[];warnings_rows=[];costs=[]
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
            orders={g:nested(np.flatnonzero(games==g),times,seed+i*100003) for i,g in enumerate(sorted(TRAIN))}
            for budget in BUDGETS:
                counts=old_counts if budget=='six_727' else low_reduced if budget=='twelve_727' else high_reduced if budget=='twelve_3579' else full_counts
                is_new=budget.startswith('twelve')
                chosen=np.sort(np.concatenate([orders[g][:n] for g,n in counts.items()]+([new_indices] if is_new else [])))
                check(len(set(chosen))==len(chosen) and len(chosen)==int(budget.split('_')[1]) and set(games[chosen])==(TRAIN|NEW_GAMES if is_new else TRAIN),'Invalid or contaminated membership')
                group='primary'
                for k in chosen: members.append(dict(seed=seed,budget=str(budget),**{c:d.at[k,c] for c in KEYS},timestamp_s=d.at[k,'timestamp_s'],historical=bool(historical[k])))
                for kind in ['logistic','mlp']:
                    training_seconds=0.; inference_seconds=0.
                    rid=run_id(kind,budget,seed);scores=np.full(hy.shape,np.nan)
                    print(f'{rid}: {len(chosen)} training frames',flush=True)
                    for j,label in enumerate(LABELS):
                        v=chosen[np.isfinite(y[chosen,j])];yy=y[v,j];gg=games[v];ok=coverage(yy,gg,5,2)
                        row=dict(run_id=rid,method=kind,budget=str(budget),seed=seed,group=group,label=label,training_frames=len(chosen),positive=int(sum(yy==1)),negative=int(sum(yy==0)),unknown=len(chosen)-len(v),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])),trained=bool(ok))
                        train_rows.append(row)
                        if ok:
                            with warnings.catch_warnings(record=True) as ws:
                                warnings.simplefilter('always');t=time.perf_counter();model=fit(x[v],yy,gg,kind,seed);training_seconds+=time.perf_counter()-t;t=time.perf_counter();scores[:,j]=model.predict_proba(hx)[:,1];inference_seconds+=time.perf_counter()-t
                            for w in ws: warnings_rows.append(dict(run_id=rid,label=label,category=w.category.__name__,message=str(w.message)))
                    add(rid,kind,budget,seed,scores,group)
                    costs.append(dict(run_id=rid,fit_seconds=training_seconds,predict_seconds=inference_seconds,holdout_frames=len(h)))
    pd.DataFrame(costs).to_csv(out/'compute_cost.csv',index=False)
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
            summary.append(dict(**meta,comparison=mode,eligible_two_class_pairs=int(two.sum()),direct_supported_pairs=int((two&d1.available).sum()),direct_label_coverage=int(d1.loc[d1.available,'label'].nunique()),total_labels=len(LABELS),evaluated_pairs=int(ds.auc.notna().sum()),auc=ds.auc.mean(),balanced_accuracy=ds.balanced_accuracy.mean(),sensitivity=ds.sensitivity.mean(),specificity=ds.specificity.mean(),average_precision=ds.average_precision.mean(),precision=ds.precision.mean()))
    su=pd.DataFrame(summary);su.to_csv(out/'summary_by_seed.csv',index=False)
    measures=['auc','balanced_accuracy','sensitivity','specificity','average_precision','precision','direct_supported_pairs','direct_label_coverage','evaluated_pairs'];agg=su.groupby(['method','budget','group','scope','comparison'],sort=False)[measures].agg(['mean','std','count']);agg.columns=['_'.join(v) for v in agg.columns];agg.reset_index().to_csv(out/'summary_across_seeds.csv',index=False)
    deltas=[]
    ks=['method','seed','scope','comparison']
    for base,expanded in [('six_727','twelve_727'),('six_3579','twelve_3579'),('six_3579','twelve_3790')]:
        delta=su[su.budget==expanded].merge(su[su.budget==base],on=ks,suffixes=('_expanded','_fixed'),validate='one_to_one')
        for k in measures: delta[k+'_delta']=delta[k+'_expanded']-delta[k+'_fixed']
        delta['base']=base;delta['expanded']=expanded;deltas.append(delta[ks+['base','expanded']+[k+'_delta' for k in measures]])
    pd.concat(deltas).to_csv(out/'paired_diversity_deltas.csv',index=False)
    for g,r in NEW.items(): check(sha(ROOT/f'features/{g}.npz')==r['cache_sha256'],f'New cache changed: {g}')
    check(frozen(b)==protected,'Frozen input changed during experiment')
    for g,p in zip(ALL_GAMES,master): check(sha(p)==config['master_hashes'][g],'Master changed during experiment')
    config['status']='complete';config['elapsed_seconds']=time.monotonic()-start;config['runs']=len(results);(out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    archive=out/f'{a.output}_results.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f!=archive and f.is_file(): z.write(f,f.name)
    check(zipfile.ZipFile(archive).testzip() is None,'Results archive corrupt')
    print('SUCCESS. Upload:',archive,flush=True)

if __name__=='__main__': main()
