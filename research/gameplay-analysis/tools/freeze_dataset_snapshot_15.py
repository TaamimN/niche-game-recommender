"""Freeze a verified 15-game extension of the immutable 12-game snapshot. No inference."""
import hashlib, json, os, shutil, sys, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from pipeline.schema import KEYS, LABELS, SCHEMA_ID
from pipeline.data_io import load_features, load_annotations, align
ART=ROOT/'artifacts/experiments/visual'
DEST=ART/'dataset_snapshot_15_games_01'
NAME='dataset_snapshot_15_games_01_handoff.zip'
COLS=list(KEYS)+['timestamp_s','include','review_status']+list(LABELS)
IDENT=list(KEYS)+['timestamp_s']
FORBIDDEN={'portal_2','monster_hunter_world','civilization_6','hedgewars','freedroid_rpg','dishonored'}
ENC='openai/clip-vit-base-patch32'
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    need(p.is_file() and sha(p)==h,f'File absent or fingerprint differs: {p}')
def safe(base,rel):
    p=(base/rel).resolve();need(p.is_relative_to(base.resolve()),f'Path outside allowed root: {rel}');return p
def same(a,b,cols):
    pd.testing.assert_frame_equal(a[cols].sort_values(list(KEYS)).reset_index(drop=True),b[cols].sort_values(list(KEYS)).reset_index(drop=True),check_dtype=False)
def copy_checked(src,dst,h):
    check(src,h);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);check(dst,h)
def jsonread(p):return json.loads(p.read_text(encoding='utf-8'))
def verify_images(images):
    need(not images.duplicated(list(KEYS)).any(),'Duplicate image identity')
    for r in images.itertuples(index=False):check(safe(ROOT,r.image_path),r.image_sha256)
def verify_stage(stage,expected,meta):
    for rel,h in meta['hashes'].items():check(safe(stage,rel),h)
    d=pd.read_csv(stage/'development_frames.csv');same(d,expected,COLS)
    i=pd.read_csv(stage/'image_manifest.csv');same(i,d,IDENT);verify_images(i)
    table,x,m,enc=load_features([safe(stage,r['feature_path']) for r in meta['session_inputs']]);ann=load_annotations([safe(stage,r['annotation_path']) for r in meta['session_inputs']]);a,ix=align(table,ann)
    same(a,d,COLS);need(enc==ENC and x[ix].shape==(3928,512) and m[ix].shape==(3928,len(LABELS)), 'Encoder, dimensions or eligible feature membership differs')
    need(not set(a.game_id)&FORBIDDEN,'Forbidden data')
def main():
    contract=jsonread(Path(__file__).with_name('snapshot15_verified_report_contract.json'))
    reportdir=safe(ROOT,contract['report_directory']);
    for rel,h in contract['files'].items():check(safe(reportdir,rel),h)
    r=jsonread(reportdir/'report.json');parent=safe(ROOT,r['parent_snapshot']);check(parent/'snapshot.json',r['parent_snapshot_sha256']);check(parent/'development_frames.csv',r['parent_membership_sha256']);p=jsonread(parent/'snapshot.json');check(parent/'image_manifest.csv',p['image_manifest_sha256']);need(p['source']['encoder']==ENC and p['source']['schema_id']==SCHEMA_ID,'Parent encoder/schema differs')
    d=pd.read_csv(reportdir/'candidate_development_frames.csv');old=pd.read_csv(parent/'development_frames.csv');i=pd.read_csv(parent/'image_manifest.csv');sup=pd.read_csv(reportdir/'supplemental_image_manifest.csv');need(len(old)==3790 and len(d)==3928 and d.game_id.nunique()==15 and len(d[list(KEYS)[:2]].drop_duplicates())==16 and not d.duplicated(list(KEYS)).any() and not set(d.game_id)&FORBIDDEN,'Unexpected membership');same(d.iloc[:3790],old,COLS);same(i,old,IDENT);same(sup,d.iloc[3790:],IDENT);need(not sup.representative_profile_eligible.any(),'Supplemental representative eligibility changed')
    i['recording_id']='';i['sampling_purpose']='historical_development_annotation';i['representative_profile_eligible']=False
    images=pd.concat([i,sup],ignore_index=True);same(images,d,IDENT);verify_images(images)
    sources=[];inputs=[]
    for g in sorted(old.game_id.unique()):
        ap=f'annotations/{g}.csv';fp=f'features/{g}.npz'
        for rel in (ap,fp):sources.append((parent/rel,rel,p['source']['hashes'][rel]))
        inputs.append(dict(game_id=g,session_id='run01',annotation_path=ap,feature_path=fp,source='parent_snapshot'))
    for rec in r['cache_records']:
        rid=rec['recording_id'];rows=sup[sup.recording_id==rid];need(len(rows)==rec['included'] and rows.game_id.nunique()==rows.session_id.nunique()==1,'Supplemental membership differs')
        g,t=rows.iloc[0][['game_id','session_id']];ap=f'annotations/{rid}.csv';fp=f'features/{rid}.npz';receipt=f'cache_receipts/{rid}.json';cache=safe(ROOT,rec['cache_path']);sources.extend([(reportdir/'supplemental_annotations'/f'{rid}.csv',ap,rec['master_sha256']),(cache,fp,rec['cache_sha256']),(cache.parent/'receipt.json',receipt,rec['receipt_sha256'])]);inputs.append(dict(game_id=g,session_id=t,annotation_path=ap,feature_path=fp,cache_receipt=receipt,source='supplemental_session'))
    for src,rel,h in sources:check(src,h)
    if DEST.exists():
        meta=jsonread(DEST/'snapshot.json');need(meta['source_report_sha256']==contract['files']['report.json'] and meta['parent_snapshot_sha256']==r['parent_snapshot_sha256'] and meta['session_inputs']==inputs,'Existing snapshot differs; refusing overwrite');verify_stage(DEST,d,meta)
        check(DEST/NAME,(DEST/'handoff_sha256.txt').read_text().strip());print('SUCCESS. UPLOAD:',DEST/NAME);return
    with tempfile.TemporaryDirectory(prefix='.snapshot15_',dir=ART) as tmp:
        stage=Path(tmp)/'snapshot';stage.mkdir()
        for src,rel,h in sources:copy_checked(src,stage/rel,h)
        copy_checked(reportdir/'candidate_development_frames.csv',stage/'development_frames.csv',r['candidate_membership_sha256']);images.to_csv(stage/'image_manifest.csv',index=False)
        for rel in ('class_support_summary.csv','class_support_by_logo_fold.csv','class_support_by_game_session.csv','report.json'):
            copy_checked(reportdir/rel,stage/'support'/rel,contract['files'][rel])
        (stage/'README.md').write_text('Immutable 15-game development snapshot, 3928 reviewed included frames, 16 sessions. development_frames.csv is authoritative; master annotations may contain excluded/unreviewed rows. Join image_manifest.csv on game_id, session_id, frame_id, timestamp_s. Image paths are relative to project root. Session inputs in snapshot.json list local cache and annotation copies (relative to snapshot); load all 16 and group folds/weights by game_id, never by session. Blank labels unknown. No representative game-profile inputs, no historical/reserved holdout data. Do not modify this directory; verify hashes and create a new version for future data. Handoff ZIP omits feature arrays and images, which remain local.\n',encoding='utf-8')
        hashes={f.relative_to(stage).as_posix():sha(f) for f in stage.rglob('*') if f.is_file()}
        meta=dict(snapshot_id='dataset_snapshot_15_games_01',parent_snapshot=r['parent_snapshot'],parent_snapshot_sha256=r['parent_snapshot_sha256'],source_report_sha256=contract['files']['report.json'],encoder=ENC,schema_id=SCHEMA_ID,counts={g:int(n) for g,n in d.groupby('game_id').size().items()},frames=len(d),sessions=len(inputs),membership_sha256=hashes['development_frames.csv'],image_manifest_sha256=hashes['image_manifest.csv'],session_inputs=inputs,hashes=hashes,grouping='game_id',representative_profile_eligible=False)
        (stage/'snapshot.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');verify_stage(stage,d,meta)
        with zipfile.ZipFile(stage/NAME,'x',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(stage.rglob('*')):
                if f.is_file() and f!=stage/NAME and f.suffix!='.npz':z.write(f,f.relative_to(stage).as_posix())
        with zipfile.ZipFile(stage/NAME) as z:need(z.testzip() is None,'Invalid handoff')
        (stage/'handoff_sha256.txt').write_text(sha(stage/NAME)+'\n');need(not DEST.exists(),'Concurrent snapshot creation');os.rename(stage,DEST)
    print('SUCCESS. UPLOAD:',DEST/NAME)
if __name__=='__main__':
    try:main()
    except Exception as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
