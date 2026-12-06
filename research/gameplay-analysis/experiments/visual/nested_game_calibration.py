"""Fixed twelve-game snapshot; nested development-only logistic threshold calibration."""
import argparse, hashlib, json, os, shutil, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from game_weighting_logo import (ROOT, LABELS, KEYS, SCHEMA_ID, sha, require, weights, train,
    metric, coverage, load_features, load_annotations, align, atomic_json, SNAPSHOT, METRICS)
from pipeline.annotation_batches import checked
OLD=('doom_eternal','hollow_knight','minecraft','nightreign','stardew_valley','terraria')
STEMS=dict(zip(OLD,('DoomEternal','HollowKnight','Minecraft','Nightreign','StardewValley','Terraria')))
STEMS.update(supertux='SuperTux',veloren='Veloren',junk_runner_64='JunkRunner64',zero_ad='0AD',xonotic='Xonotic',fez='FEZ_Trial')
ALPHAS=(.5,.75,1.)
GRID=np.linspace(.05,.95,19).round(2)
BASE=Path(__file__).parent
ART=ROOT/'artifacts/experiments/visual'
SNAP=ART/'dataset_snapshot_12_games_01'
COLS=KEYS+['timestamp_s','include','review_status']+LABELS

def package(out,name,files):
    dst=out/name;require(not dst.exists(),f'Archive exists: {dst}')
    tmp=out/(name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Archive corrupt')
    os.replace(tmp,dst);return dst

def frozen_data():
    cfg=json.loads(SNAPSHOT.read_text());ref=pd.read_csv(BASE/'nested_snapshot_membership.csv.gz',dtype={k:str for k in KEYS})
    gs=sorted(cfg['counts']);require(set(gs)==set(STEMS),'Unexpected development games')
    # No historical or untouched evaluation inputs are read. Verify protected frozen model bytes.
    for rel,h in cfg['hashes'].items():
        if rel.startswith('artifacts/'):require(sha(ROOT/rel)==h,f'Frozen artifact changed: {rel}')
    if not SNAP.exists():
        for rel,h in cfg['hashes'].items():require(sha(ROOT/rel)==h,f'Input differs from weighting snapshot: {rel}')
        hist=pd.read_csv(BASE/'nested_snapshot_old_images.csv');old_hash=dict(zip(hist.path,hist.sha256))
        expected={}
        for g in gs:
            if g not in OLD:
                _,receipt,rr=checked(ROOT/'samples'/f'{STEMS[g]}_analysis'/'batches',1)
                for r in rr:expected[(g,r['session_id'],r['frame_id'])]=receipt['frame_sha256'][r['frame_id']]
        images=[]
        for r in ref.itertuples(index=False):
            require(r.session_id=='run01' and Path(r.frame_id).name==r.frame_id,'Invalid frame identity')
            rel=f'samples/{STEMS[r.game_id]}_analysis/frames/{r.frame_id}';h=sha(ROOT/rel)
            wanted=old_hash.get(rel) if r.game_id in OLD else expected.get((r.game_id,r.session_id,r.frame_id))
            require(wanted==h,f'Image evidence mismatch: {rel}')
            images.append(dict(game_id=r.game_id,session_id=r.session_id,frame_id=r.frame_id,timestamp_s=r.timestamp_s,image_path=rel,image_sha256=h))
        ART.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='snapshot12_',dir=ART) as td:
            stage=Path(td)/'snapshot';stage.mkdir()
            for rel,h in cfg['hashes'].items():
                if rel.startswith(('annotations/','features/')):
                    p=stage/rel;p.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/rel,p);require(sha(p)==h,'Snapshot copy differs')
            ref.to_csv(stage/'development_frames.csv',index=False)
            pd.DataFrame(images).to_csv(stage/'image_manifest.csv',index=False)
            atomic_json(stage/'snapshot.json',dict(source=cfg,source_membership_sha256=sha(BASE/'nested_snapshot_membership.csv.gz'),membership_sha256=sha(stage/'development_frames.csv'),image_manifest_sha256=sha(stage/'image_manifest.csv'),image_policy='Original images stay under project samples; validated against historical hashes or batch receipts; verify before use.'))
            (stage/'README.md').write_text('Immutable 12-game development snapshot. Use development_frames.csv and image_manifest.csv joined by game_id,session_id,frame_id,timestamp_s. Blank targets unknown. Local annotation/feature copies are in annotations/ and features/. All paths in image_manifest.csv are relative to the active project root, not this snapshot. Excludes all historical and reserved holdouts. All labels provisional. Verify image SHA-256 before training. Do not expand or alter this directory; create a new version instead.\n',encoding='utf-8')
            os.rename(stage,SNAP)
    meta=json.loads((SNAP/'snapshot.json').read_text());require(meta['source']==cfg and meta['source_membership_sha256']==sha(BASE/'nested_snapshot_membership.csv.gz'),'Snapshot identity differs')
    for rel,h in cfg['hashes'].items():
        if rel.startswith(('annotations/','features/')):require(sha(SNAP/rel)==h,f'Snapshot copy changed: {rel}')
    require(sha(SNAP/'development_frames.csv')==meta['membership_sha256'] and sha(SNAP/'image_manifest.csv')==meta['image_manifest_sha256'],'Snapshot manifest changed')
    images=pd.read_csv(SNAP/'image_manifest.csv',dtype={k:str for k in KEYS});require(len(images)==3790 and not images.duplicated(KEYS).any(),'Invalid image manifest')
    for r in images.itertuples(index=False):require(sha(ROOT/r.image_path)==r.image_sha256,f'Image changed: {r.image_path}')
    t,x,m,enc=load_features([SNAP/f'features/{g}.npz' for g in gs]);d,idx=align(t,load_annotations([SNAP/f'annotations/{g}.csv' for g in gs]));d=d.reset_index(drop=True)
    pd.testing.assert_frame_equal(d[COLS],ref[COLS],check_dtype=False)
    require(enc==cfg['encoder'] and SCHEMA_ID==cfg['schema_id'] and x[idx].shape==(3790,512),'Schema/shape mismatch')
    name='dataset_snapshot_12_games_01_handoff.zip'
    if not (SNAP/name).exists():package(SNAP,name,[SNAP/n for n in ('development_frames.csv','image_manifest.csv','snapshot.json','README.md')]+sorted((SNAP/'annotations').glob('*.csv')))
    return d,x[idx],m[idx],gs

def fit_predict(x,y,g,tr,ev,alpha):
    s=np.full((int(ev.sum()),len(LABELS)),np.nan);support=[];cost=0.
    for j,l in enumerate(LABELS):
        use=tr&np.isfinite(y[:,j]);yy=y[use,j];gg=g[use];ok=coverage(yy,gg,5,2)
        support.append(dict(label=l,positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0])),trained=bool(ok)))
        if not ok:continue
        start=time.perf_counter();model=train(x[use],yy,weights(yy,gg,alpha),'logistic',42);cost+=time.perf_counter()-start
        s[:,j]=model.predict_proba(x[ev])[:,1]
    return s,support,cost

def choose_threshold(y,s,g):
    """Per label: macro BA across eligible inner games; fixed grid, ties nearest 0.5 then lower."""
    rows=[]
    for j,label in enumerate(LABELS):
        valid=[]
        for game in sorted(set(g)):
            k=(g==game)&np.isfinite(y[:,j])&np.isfinite(s[:,j]);yy=y[k,j];ss=s[k,j]
            if sum(yy==1)>=5 and sum(yy==0)>=5:valid.append((yy,ss))
        vals=[]
        for t in GRID:
            vals.append(np.mean([.5*((ss[yy==1]>=t).mean()+(ss[yy==0]<t).mean()) for yy,ss in valid]) if valid else np.nan)
        best=sorted(range(len(GRID)),key=lambda i:(-round(vals[i],12),round(abs(GRID[i]-.5),12),GRID[i]))[0] if len(valid)>=2 else 9
        rows.append(dict(label=label,threshold=float(GRID[best]),inner_eligible_games=len(valid),inner_ba=float(vals[best]) if valid else None,selection='macro_inner_BA' if len(valid)>=2 else 'default_insufficient_inner_games'))
    return rows

def run(d,x,m,gs,out):
    y=d[LABELS].to_numpy(float);g=d.game_id.to_numpy(str);allrows=[];pred=[];ts=[];supports=[];members=[];costs=[]
    # For each outer game: identical held-out screenshots. Old-only condition evaluated only on the same original six outer games.
    # Equal budget is a separate comparison, with 211 old rows removed proportionally (actual count depends on outer game).
    for outer in gs:
        ev=g==outer;oldtr=(~ev)&np.isin(g,OLD);full=~ev
        pools={'twelve_full':full}
        if outer in OLD:
            pools['six_full']=oldtr
            rng=np.random.default_rng(42);target=int(oldtr.sum())-int((full&~np.isin(g,OLD)).sum())
            oldcounts={game:int(sum(oldtr&(g==game))) for game in OLD if game!=outer};raw={k:target*v/sum(oldcounts.values()) for k,v in oldcounts.items()};alloc={k:int(v) for k,v in raw.items()}
            for k in sorted(raw,key=lambda k:(-(raw[k]-alloc[k]),k))[:target-sum(alloc.values())]:alloc[k]+=1
            balanced=full&~np.isin(g,OLD)
            for k,n in alloc.items():balanced[rng.choice(np.flatnonzero(oldtr&(g==k)),n,replace=False)]=True
            require(balanced.sum()==oldtr.sum(),'Equal budget mismatch');pools['twelve_equal_budget']=balanced
        # Zero-shot uses identical outer evaluation targets, independent of training.
        for j,l in enumerate(LABELS):allrows.append(dict(outer_game=outer,condition='clip',alpha=-1.,mode='default',label=l,threshold=0.,available=True,label_positive=int(sum(y[ev,j]==1)),label_negative=int(sum(y[ev,j]==0)),**metric(y[ev,j],m[ev,j],0.)))
        for cond,pool in pools.items():
            require(not (pool&ev).any(),'Outer leakage')
            for i in np.flatnonzero(pool):members.append(dict(outer_game=outer,condition=cond,**d.loc[i,KEYS].to_dict()))
            for alpha in ALPHAS:
                print(f'Outer {outer} | {cond} | alpha {alpha}',flush=True)
                inner=np.full(y.shape,np.nan);fitsec=0.
                for innergame in sorted(set(g[pool])):
                    ie=pool&(g==innergame);it=pool&~ie
                    require(not ((ie|it)&ev).any(),'Inner leakage')
                    s,_,elapsed=fit_predict(x,y,g,it,ie,alpha);inner[ie]=s;fitsec+=elapsed
                chosen=choose_threshold(y[pool],inner[pool],g[pool]);s,support,elapsed=fit_predict(x,y,g,pool,ev,alpha)
                costs.append(dict(outer_game=outer,condition=cond,alpha=alpha,inner_fit_seconds=fitsec,outer_fit_seconds=elapsed,training_rows=int(pool.sum()),evaluation_rows=int(ev.sum())))
                frame=d.loc[ev,KEYS+['timestamp_s']].copy();frame['condition']=cond;frame['alpha']=alpha
                for j,l in enumerate(LABELS):
                    th=chosen[j]['threshold'];meta=dict(outer_game=outer,condition=cond,alpha=alpha,label=l)
                    ts.append(dict(**meta,**{k:v for k,v in chosen[j].items() if k!='label'}));supports.append(dict(**meta,**{k:v for k,v in support[j].items() if k!='label'}));frame['score_'+l]=s[:,j]
                    for mode,t in [('default',.5),('nested',th)]:allrows.append(dict(**meta,mode=mode,threshold=t,available=support[j]['trained'],label_positive=int(sum(y[ev,j]==1)),label_negative=int(sum(y[ev,j]==0)),**metric(y[ev,j],s[:,j],t)))
                pred.append(frame)
    df=pd.DataFrame(allrows);df.to_csv(out/'per_game_label_metrics.csv',index=False);pd.DataFrame(ts).to_csv(out/'thresholds.csv',index=False);pd.DataFrame(supports).to_csv(out/'support.csv',index=False);pd.DataFrame(costs).to_csv(out/'cost.csv',index=False);pd.DataFrame(members).to_csv(out/'outer_training_membership.csv.gz',index=False,compression='gzip')
    summary=[];pairs=[];pooled=[]
    predictions=pd.concat(pred,ignore_index=True)
    clip=d[KEYS+['timestamp_s']].copy();clip['condition']='clip';clip['alpha']=-1.
    for j,l in enumerate(LABELS):clip['score_'+l]=m[:,j]
    predictions=pd.concat([predictions,clip],ignore_index=True)
    predictions.to_csv(out/'outer_predictions.csv.gz',index=False,compression='gzip')
    for scope,conds,outergames in [('all12',['twelve_full'],gs),('matched_original6',['six_full','twelve_full','twelve_equal_budget'],OLD)]:
        sub=df[df.outer_game.isin(outergames)&df.condition.isin(conds+['clip'])];groups=list(sub.groupby(['condition','alpha','mode']));common=set.intersection(*[set(zip(q.loc[q.auc.notna()&(q.label_positive>=5)&(q.label_negative>=5),'outer_game'],q.loc[q.auc.notna()&(q.label_positive>=5)&(q.label_negative>=5),'label'])) for _,q in groups]);require(bool(common),'No matched tasks')
        pairs.extend(dict(scope=scope,outer_game=a,label=b) for a,b in sorted(common))
        for (c,a),q in predictions[predictions.game_id.isin(outergames)&predictions.condition.isin(conds+['clip'])].groupby(['condition','alpha']):
            for l in LABELS:
                chosen_games={game for game,label in common if label==l}
                if not chosen_games:continue
                qq=q[q.game_id.isin(chosen_games)].merge(d[KEYS+[l]],on=KEYS,validate='one_to_one');met=metric(qq[l].to_numpy(float),qq['score_'+l].to_numpy(float),0. if c=='clip' else .5)
                within=sub[(sub.condition==c)&(sub.alpha==a)&(sub['mode']=='default')&(sub.label==l)&sub.outer_game.isin(chosen_games)]
                pooled.append(dict(scope=scope,condition=c,alpha=a,label=l,pooled_auc=met['auc'],pooled_average_precision=met['average_precision'],within_game_auc=within.auc.mean(),within_game_pairs=len(within),positive=met['positive'],negative=met['negative']))
        for (c,a,mode),q in groups:
            matched=q[[k in common for k in zip(q.outer_game,q.label)]]
            for label,part in [('ALL',matched)]+list(matched.groupby('label')):summary.append(dict(scope=scope,condition=c,alpha=a,mode=mode,label=label,pairs=len(part),available_fold_labels=int(q.available.sum()),total_fold_labels=len(q),**{k:part[k].mean() for k in METRICS}))
    pd.DataFrame(summary).to_csv(out/'matched_summary.csv',index=False);pd.DataFrame(pairs).to_csv(out/'matched_pairs.csv',index=False);pd.DataFrame(pooled).to_csv(out/'pooled_vs_within_game.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot-only',action='store_true');p.add_argument('--output',default='nested_calibration_12_games_01');a=p.parse_args()
    require(a.output.replace('_','').isalnum(),'Unsafe output name');d,x,m,gs=frozen_data();print('SNAPSHOT UPLOAD:',SNAP/'dataset_snapshot_12_games_01_handoff.zip',flush=True)
    if a.snapshot_only:return
    out=ART/a.output;out.mkdir();atomic_json(out/'run_plan.json',dict(snapshot_sha256=sha(SNAP/'snapshot.json'),source_sha256=sha(Path(__file__)),weighting_source_sha256=sha(BASE/'game_weighting_logo.py'),alphas=ALPHAS,threshold_grid=GRID.tolist(),criterion='macro inner game BA; min5 each class; >=2 games; ties nearest .5 then lower; else .5',comparison='matched original outer games, equal-budget old sample seed42; no historical/reserved holdouts',note='Fixed alpha candidates already selected on development data. Nested thresholds only; results remain development estimates.'))
    with threadpool_limits(limits=1):run(d,x,m,gs,out)
    atomic_json(out/'completion.json',dict(status='complete',snapshot=str(SNAP.relative_to(ROOT)),holdouts_loaded=False))
    z=package(out,a.output+'_results.zip',sorted(p for p in out.iterdir() if p.is_file()));print('SUCCESS. UPLOAD:',z,flush=True)
if __name__=='__main__':main()
