"""Build versioned full-training and game-disjoint profiles for the 12/15-game candidates."""
import hashlib,json,sys,zipfile,shutil
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'experiments/visual'),str(ROOT)]
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from PIL import Image
from export_screened_representative_profiles import (need,sha,read,unit,fit_models,make_profile,MODEL,REF,REF_SHA,LABELS,SCHEMA_ID,RESERVED,frozen_data,SNAP,Encoder,catalog)
import export_screened_representative_profiles as base
from compare_snapshot12_15 import load15
REVIEW=Path(__file__).with_name('consolidated_review')
ART=ROOT/'artifacts/experiments/visual'
def verify_files(folder,hashes):
    for n,h in hashes.items():need(sha(folder/n)==h,'Fingerprint mismatch: '+n)
def add_scores(row,xx,mm,models):
    for j,l in enumerate(LABELS):
        row['clip_positive_frequency_'+l]=float((mm[:,j]>=0).mean())
        row['student_positive_frequency_'+l]=float((models[l].predict_proba(xx)[:,1]>=.5).mean()) if l in models else np.nan
    return row

def main():
    cfg=json.loads((REVIEW/'contract.json').read_text());old=ART/cfg['old_export'];src=ART/cfg['screening'];need(sha(old/'report.json')==cfg['old_report_sha256'],'Old export report changed');r=json.loads((old/'report.json').read_text());verify_files(old,r['file_sha256']);need(sha(REF)==REF_SHA,'Centering reference changed');ref=np.load(REF,allow_pickle=False);cp=catalog('xavier');need(sha(cp)==r['catalog_sha256']==cfg['catalog_sha256'],'Catalog changed');cat=read(cp);need(len(cat)==1621 and cat.steam_app_id.is_unique,'Invalid catalog')
    # Existing registry must match the screened identity receipt, not a guessed filename.
    verify_files(ROOT/'config',cfg['registry_sha256']);need(not set(cfg['games'])&RESERVED,'Reserved game requested')
    oldreview=read(old/'screened_membership.csv');reviews=[oldreview];games=dict(r['source_contract']['games']);ids=dict(base.IDS)
    for gid,g in cfg['games'].items():
        d=src/'screening'/gid;verify_files(d,{'screening_manifest.csv':g['manifest_sha256'],'sampling.json':g['sampling_sha256']});rv=REVIEW/(gid+'.csv');need(sha(rv)==g['review_sha256'],'Review changed');orig=read(d/'screening_manifest.csv');a=read(rv);keys=[k for k in orig if k not in ('include','notes','review_status')];pd.testing.assert_frame_equal(orig[keys],a[keys]);need(len(a)==40 and a.frame_id.is_unique and set(a.game_id)=={gid} and set(a.review_status)=={'provisional'} and a.include.isin(['0','1']).all() and sum(a.include=='1')==g['included'],'Review membership invalid');a['profile_tier']=g['tier'];reviews.append(a);games[gid]=g;ids[gid]=g['steam_app_id']
    review=pd.concat(reviews,ignore_index=True);need(len(review)==360 and not review.duplicated(['game_id','session_id','frame_id']).any() and len(set(ids.values()))==9 and set(ids.values())<=set(cat.steam_app_id),'Invalid consolidated identity');base.IDS=ids
    for f in review.itertuples(index=False):
        p=ROOT/f.image_path;need(p.name==f.frame_id and p.resolve().is_relative_to(ROOT.resolve()) and sha(p)==f.image_sha256,'Screened image changed: '+f.image_path)
    d12,x12,_,gs12=frozen_data();d15,x15,_,gs15=load15();need(len(d12)==3790 and len(d15)==3928 and set(gs12)<=set(gs15) and not set(gs15)&RESERVED,'Invalid training dataset');need(sha(SNAP/'development_frames.csv')==r['training_membership_sha256'],'Training membership changed')
    payload=joblib.load(old/'classifier.joblib');need(payload['training_membership_sha256']==r['training_membership_sha256'] and payload['alpha']==.5 and payload['threshold']==.5 and payload['schema_id']==SCHEMA_ID and set(payload['training_games'])==set(gs12),'Invalid prior classifier')
    e=Encoder(MODEL);h=hashlib.sha256()
    for name,t in e.model.state_dict().items():h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(str(t.dtype).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    need(h.hexdigest()==r['encoder_state_sha256'] and hashlib.sha256(e.text.tobytes()).hexdigest()==r['prompt_text_embeddings_sha256'],'Encoder or prompt state changed')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ART/f'consolidated_representative_profiles_12_15_{stamp}';out.mkdir();(out/'frame_features').mkdir();(out/'classifiers').mkdir();review.to_csv(out/'screened_membership.csv',index=False)
    shutil.copy2(old/'report.json',out/'prior_export_report.json');shutil.copy2(REVIEW/'contract.json',out/'screening_contract.json')
    feats={}
    for gid in ids:
        a=review[(review.game_id==gid)&(review.include=='1')].reset_index(drop=True);dest=out/'frame_features'/f'{gid}.npz'
        if gid in r['source_contract']['games']:
            shutil.copy2(old/'frame_features'/f'{gid}.npz',dest)
        else:
            xs=[]
            for i in range(0,len(a),8):
                ims=[]
                for f in a.iloc[i:i+8].itertuples(index=False):
                    fp=ROOT/f.image_path;need(sha(fp)==f.image_sha256,'Image changed before encoding')
                    with Image.open(fp) as im:ims.append(im.convert('RGB'))
                xs.append(e.images(ims));print(gid,min(i+8,len(a)),'/',len(a),flush=True)
            xx=np.concatenate(xs);mm=e.margins(xx);np.savez_compressed(dest,frame_id=a.frame_id.to_numpy(str),source_frame_index=a.source_frame_index.to_numpy(int),timestamp_s=a.timestamp_s.to_numpy(float),embeddings=xx,margins=mm,labels=np.array(LABELS),model_name=np.array(MODEL),schema_id=np.array(SCHEMA_ID))
        with np.load(dest,allow_pickle=False) as f:
            need(np.array_equal(f['frame_id'],a.frame_id.to_numpy(str)) and np.array_equal(f['source_frame_index'],a.source_frame_index.to_numpy(int)) and np.allclose(f['timestamp_s'],a.timestamp_s.to_numpy(float)) and list(f['labels'])==list(LABELS) and str(f['model_name'])==MODEL and str(f['schema_id'])==SCHEMA_ID,'Feature membership mismatch');feats[gid]=(a,f['embeddings'],f['margins'])
    model_rows=[];all_profiles=[];frame_scores=[]
    for ds,d,x,gs in [('twelve',d12,x12,gs12),('fifteen',d15,x15,gs15)]:
        full,_=fit_models(d,x) if ds=='fifteen' else (payload['models'],None);need(len(full)==(20 if ds=='twelve' else 23),'Unexpected full support')
        model_path=out/'classifiers'/f'{ds}_full.joblib'
        if ds=='twelve':shutil.copy2(old/'classifier.joblib',model_path)
        else:joblib.dump(dict(models=full,training_games=gs,model_name=MODEL,schema_id=SCHEMA_ID,alpha=.5,threshold=.5,labels=LABELS),model_path)
        model_rows.append(dict(dataset=ds,excluded_game='',classifier_path=model_path.relative_to(out).as_posix(),sha256=sha(model_path),training_games=';'.join(gs),training_frames=len(d),supported_labels=';'.join(full)))
        for gid,(a,xx,mm) in feats.items():
            seen=gid in gs;disjoint=full;mp=model_path
            if seen:
                keep=d.game_id.ne(gid).to_numpy();disjoint,_=fit_models(d.loc[keep].reset_index(drop=True),x[keep]);mp=out/'classifiers'/f'{ds}_exclude_{gid}.joblib';joblib.dump(dict(models=disjoint,training_games=sorted(set(gs)-{gid}),excluded_game=gid,model_name=MODEL,schema_id=SCHEMA_ID,alpha=.5,threshold=.5,labels=LABELS),mp);model_rows.append(dict(dataset=ds,excluded_game=gid,classifier_path=mp.relative_to(out).as_posix(),sha256=sha(mp),training_games=';'.join(sorted(set(gs)-{gid})),training_frames=int(keep.sum()),supported_labels=';'.join(disjoint)))
            for mode,models,path in [('full',full,model_path),('game_disjoint',disjoint,mp)]:
                row=add_scores(make_profile(gid,a,xx,mm,models,ref,cat,{'games':games},set(gs) if mode=='full' else set(gs)-{gid}),xx,mm,models);row.update(dataset=ds,profile_mode=mode,originally_training_seen=seen,independent_recording_test=False,classifier_sha256=sha(path),permission_status=games[gid]['sampling']['permission_status']);all_profiles.append(row)
                f=a[['game_id','session_id','recording_id','frame_id','source_frame_index','timestamp_s','image_sha256']].copy();f['dataset']=ds;f['profile_mode']=mode
                for j,l in enumerate(LABELS):f['clip_margin_'+l]=mm[:,j];f['student_score_'+l]=models[l].predict_proba(xx)[:,1] if l in models else np.nan
                frame_scores.append(f)
    profiles=pd.DataFrame(all_profiles);profiles.to_csv(out/'all_visual_profiles.csv',index=False);pd.concat(frame_scores,ignore_index=True).to_csv(out/'frame_predictions.csv.gz',index=False,compression='gzip');pd.DataFrame(model_rows).to_csv(out/'classifier_provenance.csv',index=False)
    for (ds,mode,tier),p in profiles.groupby(['dataset','profile_mode','profile_tier']):p.to_csv(out/f'{ds}_{mode}_{tier}_steam_visual_profiles.csv',index=False)
    masks=cat[['steam_app_id','name']].copy();masks['primary_visual_available']=masks.steam_app_id.isin(profiles.loc[profiles.profile_tier=='primary','steam_app_id']);masks['exploratory_visual_available']=masks.steam_app_id.isin(profiles.loc[profiles.profile_tier=='exploratory','steam_app_id']);masks.to_csv(out/'catalog_visual_availability.csv',index=False)
    report=dict(catalog_sha256=sha(cp),snapshot12_sha256=sha(SNAP/'snapshot.json'),snapshot15_sha256=sha(ART/'dataset_snapshot_15_games_01/snapshot.json'),encoder=MODEL,encoder_state_sha256=h.hexdigest(),prompt_text_embeddings_sha256=r['prompt_text_embeddings_sha256'],centering_reference_sha256=REF_SHA,alpha=.5,threshold=.5,zero_shot_threshold=0,prior_report_sha256=cfg['old_report_sha256'],games=games,aggregation='Mean unit frame embeddings; centered=unit(unit(mean)-reference); mean scores and fraction >= threshold; not calibrated activity prevalence',limitations='Research only; demo and trial coverage limitations; original recording reuse; game-disjoint profiles each use a different fitted model; score comparability is not guaranteed. No reserved predictions.',source_sha256=sha(Path(__file__)))
    report['file_sha256']={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()};(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');dest=out/f'consolidated_representative_profiles_12_15_{stamp}_handoff.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p!=dest:z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(dest) as z:need(z.testzip() is None,'Corrupt output archive')
    print('SUCCESS. UPLOAD:',dest,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
