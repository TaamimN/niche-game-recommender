"""Export isolated, manually screened profiles with the frozen twelve-game logistic candidate."""
import argparse, hashlib, json, shutil, sys, tempfile, zipfile
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'experiments/visual')]
import numpy as np
import pandas as pd
from nested_game_calibration import frozen_data, SNAP
from game_weighting_logo import LABELS, SCHEMA_ID, weights, train, coverage
from config.workspace_paths import catalog
from pipeline.clip_backend import Encoder
from PIL import Image
import joblib
REVIEW=Path(__file__).with_name('representative_review')
MODEL='openai/clip-vit-base-patch32'
REF=ROOT/'artifacts/references/annotation_free_iteration_03/reference_mean.npy'
REF_SHA='fbfcdb892528b27c88f7cc4f4bb0a020095de0608adadcb6c7237ad90808299c'
IDS={'doom_eternal':'379720','stardew_valley':'413150','portal_2':'620','monster_hunter_world':'582010'}
RESERVED={'hedgewars','freedroid_rpg','dishonored'}
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def unit(x):
    n=np.linalg.norm(x);need(np.isfinite(n) and n>0,'Invalid pooled vector');return x/n
def preflight():
    cfg=json.loads((REVIEW/'contract.json').read_text());r=cfg['report'];base=ROOT/cfg['inventory_path'];need(set(cfg['games'])==set(IDS) and not set(IDS)&RESERVED,'Invalid allowlist')
    cp=catalog('xavier');need(sha(cp)==r['catalog_sha256'],'Catalog changed');cat=read(cp);need(len(cat)==1621 and cat.steam_app_id.is_unique,'Catalog identity changed')
    for k,v in r['registry_sha256'].items():need(sha(ROOT/'config'/k)==v,'Registry changed; review against new registry before export')
    for h in r['historical_profiles']:need(sha(ROOT/h['path'])==h['sha256'],'Historical profile changed')
    need(sha(SNAP/'development_frames.csv')==r['training_membership_sha256'] and sha(REF)==REF_SHA,'Snapshot/reference mismatch')
    ref=np.load(REF,allow_pickle=False);need(ref.shape==(512,) and np.isfinite(ref).all(),'Invalid reference')
    allrows=[]
    for gid,g in cfg['games'].items():
        d=base/'screening'/gid;f=d/'screening_manifest.csv';rv=REVIEW/(gid+'.csv');need(sha(f)==g['manifest_sha256'] and sha(d/'sampling.json')==g['sampling_sha256'] and sha(rv)==g['review_sha256'],'Screening provenance changed')
        orig=read(f);a=read(rv);keys=[k for k in orig if k not in ('review_status','include','notes')];pd.testing.assert_frame_equal(orig[keys],a[keys]);need(len(a)==40 and a.frame_id.is_unique and set(a.game_id)=={gid} and set(a.recording_id)=={g['sampling']['recording_id']} and set(a.review_status)=={'provisional'} and a.include.isin(['0','1']).all() and sum(a.include=='1')==g['included'],'Invalid review membership')
        for row in a.itertuples(index=False):
            p=ROOT/row.image_path;need(p.resolve().parent==(d/'frames').resolve() and p.name==row.frame_id and sha(p)==row.image_sha256,'Screenshot evidence changed: '+row.image_path)
        need(IDS[gid] in set(cat.steam_app_id),'Mapping no longer in catalog');a['profile_tier']=g['tier'];allrows.append(a)
    return cfg,cat,ref,pd.concat(allrows,ignore_index=True)
def fit_models(d,x):
    y=d[LABELS].to_numpy(float);g=d.game_id.to_numpy(str);models={};rows=[]
    for j,l in enumerate(LABELS):
        k=np.isfinite(y[:,j]);yy=y[k,j];gg=g[k];ok=coverage(yy,gg,5,2)
        if ok:models[l]=train(x[k],yy,weights(yy,gg,.5),'logistic',42)
        rows.append(dict(label=l,trained=bool(ok),positive=int(sum(yy==1)),negative=int(sum(yy==0)),positive_games=len(set(gg[yy==1])),negative_games=len(set(gg[yy==0]))))
    return models,pd.DataFrame(rows)
def make_profile(gid,a,x,m,models,ref,cat,cfg,train_games):
    need(x.shape==(len(a),512) and m.shape==(len(a),len(LABELS)) and np.isfinite(x).all() and np.isfinite(m).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=.005),'Invalid features')
    raw=x.mean(axis=0,dtype=np.float64);center=unit(unit(raw)-ref);name=cat.loc[cat.steam_app_id==IDS[gid],'name'].iloc[0];g=cfg['games'][gid]
    row=dict(game_id=gid,steam_app_id=IDS[gid],steam_name=name,role='representative_candidate' if g['tier']=='primary' else 'exploratory',notes=g['limitations'],n_frames=len(a),n_sessions=1,trained_on_game=gid in train_games,historical_eval=gid in {'portal_2','monster_hunter_world'},profile_tier=g['tier'],raw_clip_available=True,centered_clip_available=True,zero_shot_available=True,supervised_available=bool(models))
    row.update({f'embedding_{i:03d}':v for i,v in enumerate(raw)});row.update({f'centered_embedding_{i:03d}':v for i,v in enumerate(center)})
    for j,l in enumerate(LABELS):
        row['clip_margin_'+l]=float(m[:,j].mean(dtype=np.float64));row['student_score_'+l]=float(models[l].predict_proba(x)[:,1].mean()) if l in models else np.nan;row['student_supported_'+l]=l in models
    return row
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preflight',action='store_true');a=p.parse_args();cfg,cat,ref,review=preflight();print('Screened inputs:',review.groupby(['game_id','include']).size().to_dict(),flush=True)
    d,x,_,gs=frozen_data();need(len(d)==3790 and len(gs)==12 and not set(gs)&(RESERVED|{'portal_2','monster_hunter_world','civilization_6'}),'Invalid training membership')
    if a.preflight:print('PREFLIGHT PASSED; no model fitting or profile extraction.');return
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):models,support=fit_models(d,x)
    need(len(models)==20,'Unexpected twelve-game label coverage')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');base=ROOT/'artifacts/experiments/visual';out=base/f'representative_profiles_12game_a050_01_{stamp}';out.mkdir();(out/'frame_features').mkdir()
    joblib.dump(dict(models=models,model_name=MODEL,schema_id=SCHEMA_ID,labels=LABELS,embedding_dim=512,training_games=gs,alpha=.5,threshold=.5,probe_type='logistic',seed=42,training_membership_sha256=sha(SNAP/'development_frames.csv')),out/'classifier.joblib');support.to_csv(out/'classifier_support.csv',index=False);review.to_csv(out/'screened_membership.csv',index=False)
    e=Encoder(MODEL);h=hashlib.sha256()
    for name,t in e.model.state_dict().items():h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(str(t.dtype).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    # Re-encode one deterministic development anchor per game to check cached encoder compatibility.
    anchors=pd.read_csv(SNAP/'image_manifest.csv',dtype={'game_id':str,'session_id':str,'frame_id':str});anchor_map={(r.game_id,r.session_id,r.frame_id):r for r in anchors.itertuples(index=False)};anchor_checks=[]
    for gid in gs:
        idx=int(np.flatnonzero(d.game_id.to_numpy(str)==gid)[0]);r=d.iloc[idx];im=anchor_map[(r.game_id,r.session_id,r.frame_id)];fp=ROOT/im.image_path;need(sha(fp)==im.image_sha256,'Anchor changed')
        with Image.open(fp) as image:vec=e.images([image.convert('RGB')])[0]
        similarity=float(np.dot(unit(vec),unit(x[idx])));need(similarity>=.9999,'Encoder differs from frozen training cache: '+gid);anchor_checks.append(dict(game_id=gid,frame_id=r.frame_id,cosine=similarity))
    pd.DataFrame(anchor_checks).to_csv(out/'encoder_anchor_checks.csv',index=False)
    rows=[]
    for gid in IDS:
        a=review[(review.game_id==gid)&(review.include=='1')].reset_index(drop=True);xs=[]
        for i in range(0,len(a),8):
            ims=[]
            for r in a.iloc[i:i+8].itertuples(index=False):
                fp=ROOT/r.image_path;need(sha(fp)==r.image_sha256,'Image changed before encoding')
                with Image.open(fp) as im:ims.append(im.convert('RGB'))
            xs.append(e.images(ims));print(gid,min(i+8,len(a)),'/',len(a),flush=True)
        xx=np.concatenate(xs);mm=e.margins(xx);rows.append(make_profile(gid,a,xx,mm,models,ref,cat,cfg,set(gs)));np.savez_compressed(out/'frame_features'/f'{gid}.npz',frame_id=a.frame_id.to_numpy(str),source_frame_index=a.source_frame_index.to_numpy(int),timestamp_s=a.timestamp_s.to_numpy(float),embeddings=xx,margins=mm,labels=np.array(LABELS),model_name=np.array(MODEL),schema_id=np.array(SCHEMA_ID))
    preflight();frozen_data();profiles=pd.DataFrame(rows);primary=profiles[profiles.profile_tier=='primary'];explore=profiles[profiles.profile_tier=='exploratory'];primary.to_csv(out/'steam_visual_profiles.csv',index=False);explore.to_csv(out/'exploratory_steam_visual_profiles.csv',index=False)
    masks=cat[['steam_app_id','name']].copy();masks['primary_visual_available']=masks.steam_app_id.isin(primary.steam_app_id);masks['exploratory_visual_available']=masks.steam_app_id.isin(explore.steam_app_id);masks.to_csv(out/'catalog_visual_availability.csv',index=False)
    report=dict(catalog_sha256=cfg['report']['catalog_sha256'],training_membership_sha256=sha(SNAP/'development_frames.csv'),training_games=gs,encoder=MODEL,encoder_commit=getattr(e.model.config,'_commit_hash',None),encoder_state_sha256=h.hexdigest(),prompt_text_embeddings_sha256=hashlib.sha256(e.text.tobytes()).hexdigest(),schema_id=SCHEMA_ID,centering_reference_path=REF.relative_to(ROOT).as_posix(),centering_reference_sha256=REF_SHA,classifier_sha256=sha(out/'classifier.joblib'),classifier_alpha=.5,threshold=.5,profile_aggregation='arithmetic mean of unit frame embeddings and scores; center=unit(unit(mean)-fixed reference); one session each; not calibrated activity prevalence',primary_games=list(primary.game_id),exploratory_games=list(explore.game_id),supported_labels=list(models),source_contract=cfg,source_sha256=sha(Path(__file__)),encoder_source_sha256=sha(ROOT/'pipeline/clip_backend.py'),no_reserved_predictions=True,limitations='Development-trained classifier; historical training cache checkpoint revision not independently pinned; one anchor per game checked for cosine >= 0.9999. Primary samples are from same recordings used for original annotations/evaluation; no new independent recording holdout. Permissions unconfirmed; research only. Missing catalog visual features are not zero vectors.')
    report['file_sha256']={f.relative_to(out).as_posix():sha(f) for f in out.rglob('*') if f.is_file()};(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    dest=out/f'representative_profiles_12game_a050_01_{stamp}_results.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f!=dest:z.write(f,f.relative_to(out).as_posix())
    with zipfile.ZipFile(dest) as z:need(z.testzip() is None,'Archive corrupt')
    print('SUCCESS. UPLOAD:',dest,flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
