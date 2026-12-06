"""Fixed logistic alpha=.5 LOGO, matched original frames and native expanded evaluation."""
import hashlib,json,sys,time,warnings,zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from game_weighting_logo import ROOT,KEYS,LABELS,SCHEMA_ID,RESERVED,sha,require,weights,train,coverage,metric,METRICS,load_features,load_annotations,align
from nested_game_calibration import frozen_data,SNAP,ART,COLS
S15=ART/'dataset_snapshot_15_games_01'
S15_SHA='ea2a09e7cfce442d81d491390a5779d56956dd828c5909cf8fe999e180ef27e6'
PARENT_SHA='36524a16a52ae5d17561c4f4ebb8840f1a12885f0d130657b5d79fd795e13b2e'

def load15():
    require(sha(S15/'snapshot.json')==S15_SHA and sha(SNAP/'snapshot.json')==PARENT_SHA,'Unexpected snapshot version')
    meta=json.loads((S15/'snapshot.json').read_text());require(meta['schema_id']==SCHEMA_ID,'Schema changed')
    for f,h in meta['hashes'].items():require(sha(S15/f)==h,'Snapshot file changed: '+f)
    inputs=meta['session_inputs'];require(len(inputs)==16 and len({(i['game_id'],i['session_id']) for i in inputs})==16 and not {i['game_id'] for i in inputs}&RESERVED,'Invalid session membership')
    ref=pd.read_csv(S15/'development_frames.csv',dtype={k:str for k in KEYS});im=pd.read_csv(S15/'image_manifest.csv',dtype={k:str for k in KEYS})
    require(len(ref)==3928 and len(im)==3928 and not ref.duplicated(KEYS).any() and not im.duplicated(KEYS).any() and set(map(tuple,ref[KEYS].to_numpy()))==set(map(tuple,im[KEYS].to_numpy())),'Image or annotation membership mismatch')
    for r in im.itertuples(index=False):require(sha(ROOT/r.image_path)==r.image_sha256,'Image changed: '+r.image_path)
    t,x,m,enc=load_features([S15/i['feature_path'] for i in inputs]);d,idx=align(t,load_annotations([S15/i['annotation_path'] for i in inputs]));d=d.reset_index(drop=True)
    order=d[KEYS].assign(_row=np.arange(len(d))); ix=ref[KEYS].merge(order,on=KEYS,validate='one_to_one')['_row'].to_numpy(int)
    require(len(d)==len(ref)==len(ix) and enc==meta['encoder'] and x.shape[1]==512,'Snapshot/cache mismatch')
    d=d.iloc[ix].reset_index(drop=True);pd.testing.assert_frame_equal(d[COLS],ref[COLS],check_dtype=False);return d,x[idx[ix]],m[idx[ix]],sorted(meta['counts'])

def fit_dataset(name,d,x):
    y=d[LABELS].to_numpy(float);g=d.game_id.to_numpy(str);s=np.full(y.shape,np.nan);supp=[];cost=[];members=[]
    for outer in sorted(set(g)):
        ev=g==outer;tr=~ev;require(not set(g[tr])&set(g[ev]),'Game leakage');print(name,'holdout',outer,flush=True)
        mm=d.loc[tr,KEYS].copy();mm['outer_game']=outer;mm['dataset']=name;members.append(mm)
        for j,l in enumerate(LABELS):
            k=tr&np.isfinite(y[:,j]);yy=y[k,j];gg=g[k];ok=coverage(yy,gg,5,2);supp.append(dict(dataset=name,game_id=outer,label=l,trained=ok,positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0]))))
            if not ok:continue
            start=time.perf_counter()
            with warnings.catch_warnings(record=True) as ww:
                warnings.simplefilter('always');model=train(x[k],yy,weights(yy,gg,.5),'logistic',42);s[ev,j]=model.predict_proba(x[ev])[:,1]
            cost.append(dict(dataset=name,game_id=outer,label=l,fit_predict_seconds=time.perf_counter()-start,warnings='; '.join(str(w.message) for w in ww)))
    return s,supp,cost,pd.concat(members,ignore_index=True)

def compare(d12,x12,d15,x15,out):
    a=d12.reset_index(drop=True);b=d15.reset_index(drop=True);parent=b[KEYS].assign(_row=np.arange(len(b)));ix=a[KEYS].merge(parent,on=KEYS,validate='one_to_one')['_row'].to_numpy(int)
    require(len(ix)==len(a),'Parent membership absent');pd.testing.assert_frame_equal(a[COLS],b.iloc[ix][COLS].reset_index(drop=True),check_dtype=False);require(np.array_equal(x12,x15[ix]),'Parent feature values changed')
    s12,su12,c12,mem12=fit_dataset('twelve',a,x12);s15,su15,c15,mem15=fit_dataset('fifteen',b,x15)
    pd.DataFrame(su12+su15).to_csv(out/'training_support.csv',index=False);pd.DataFrame(c12+c15).to_csv(out/'fit_cost_warnings.csv',index=False);pd.concat([mem12,mem15]).to_csv(out/'training_membership.csv.gz',index=False,compression='gzip')
    for name,d,s in [('twelve',a,s12),('fifteen',b,s15)]:
        p=d[KEYS+['timestamp_s']+LABELS].copy();p[[f'score_{l}' for l in LABELS]]=s;p.to_csv(out/f'{name}_oof_predictions.csv.gz',index=False,compression='gzip')
    groups=[('matched_parent_frames','twelve',a,s12),('matched_parent_frames','fifteen',a,s15[ix]),('native_twelve','twelve',a,s12),('native_fifteen','fifteen',b,s15)];rows=[]
    for scope,name,d,s in groups:
        g=d.game_id.to_numpy(str);y=d[LABELS].to_numpy(float)
        for game in sorted(set(g)):
            k=g==game
            for j,l in enumerate(LABELS):
                q=metric(y[k,j],s[k,j],.5);rows.append(dict(scope=scope,dataset=name,game_id=game,label=l,available=bool(np.isfinite(s[k,j]).all()),known_positive=int(sum(y[k,j]==1)),known_negative=int(sum(y[k,j]==0)),**q))
    allrows=pd.DataFrame(rows);allrows['eligible']=allrows.available&(allrows.known_positive>=5)&(allrows.known_negative>=5)&allrows.auc.notna();allrows.to_csv(out/'per_game_label_metrics.csv',index=False)
    p=allrows[allrows.eligible & (allrows.scope=='matched_parent_frames')];common=set.intersection(*[set(zip(q.game_id,q.label)) for _,q in p.groupby('dataset')]);require(common,'Empty matched task set')
    summary=[];pairs=[];pooled=[]
    for scope,name,d,s in groups:
        q=allrows[(allrows.scope==scope)&(allrows.dataset==name)&allrows.eligible].copy()
        if scope=='matched_parent_frames':q=q[[k in common for k in zip(q.game_id,q.label)]]
        for label,part in [('ALL',q)]+list(q.groupby('label')):summary.append(dict(scope=scope,dataset=name,label=label,tasks=len(part),**{m:part[m].mean() for m in METRICS}))
        for l,part in q.groupby('label'):
            j=LABELS.index(l);k=d.game_id.isin(part.game_id).to_numpy();r=metric(d.loc[k,l].to_numpy(float),s[k,j],.5);pooled.append(dict(scope=scope,dataset=name,label=l,within_game_auc=part.auc.mean(),pooled_auc=r['auc'],tasks=len(part)))
        pairs.extend(dict(scope=scope,dataset=name,game_id=r.game_id,label=r.label) for r in q.itertuples())
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(pairs).to_csv(out/'evaluation_tasks.csv',index=False);pd.DataFrame(pooled).to_csv(out/'pooled_vs_within_game.csv',index=False)
    return dict(matched_tasks=len(common),native_twelve_tasks=int(sum(allrows.eligible&(allrows.scope=='native_twelve'))),native_fifteen_tasks=int(sum(allrows.eligible&(allrows.scope=='native_fifteen'))))

def main():
    d12,x12,_,_=frozen_data();d15,x15,_,_=load15();stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ART/f'compare_snapshot12_15_a050_{stamp}';out.mkdir()
    with threadpool_limits(limits=1):r=compare(d12,x12,d15,x15,out)
    require(r['native_twelve_tasks']==55 and r['native_fifteen_tasks']==66,'Unexpected native evaluation counts')
    r.update(alpha=.5,threshold=.5,hyperparameters='LogisticRegression(C=1,max_iter=1000); existing class-conditional game weights normalized to n',snapshot12_sha256=sha(SNAP/'snapshot.json'),snapshot15_sha256=sha(S15/'snapshot.json'),source_sha256=sha(Path(__file__)),weighting_source_sha256=sha(Path(__file__).with_name('game_weighting_logo.py')),holdouts_loaded=False,matched_policy='Identical twelve-game frame identities; both zero_ad sessions excluded from training in fifteen-game zero_ad fold; native expanded evaluation includes run02. Development-only; not budget matched.')
    r['file_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file()};(out/'report.json').write_text(json.dumps(r,indent=2),encoding='utf-8');z=out/f'compare_snapshot12_15_a050_{stamp}_results.zip'
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.iterdir()):
            if p!=z:f.write(p,p.name)
    with zipfile.ZipFile(z) as f:require(f.testzip() is None,'Corrupt result archive')
    print('SUCCESS. UPLOAD:',z,flush=True)
if __name__=='__main__':main()
