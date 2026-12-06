"""Inventory catalog/registry coverage and prepare isolated, uniformly sampled screening evidence. No inference."""
import argparse, csv, hashlib, json, re, sys, zipfile, tempfile, unicodedata
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.workspace_paths import catalog, video_root
from config.recording_manifest import load
import pandas as pd
RESERVED={'hedgewars','freedroid_rpg','dishonored'}
HISTORICAL={'portal_2','monster_hunter_world','civilization_6'}
INITIAL={'doom_eternal','stardew_valley','portal_2','monster_hunter_world'}
SUPP={'age_of_empires_iv','zero_ad','the_witcher_3','red_eclipse'}
CAT_SHA='5bdb73de3e246b7b2b827241ca454ca3df9f95676e1c56d1ecf3250fe1123bb7'
ART=ROOT/'artifacts/experiments/visual'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',str(s)).casefold() if c.isalnum())
def rel(p):return p.relative_to(ROOT).as_posix()
def readcsv(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def mapping(g,c):
    aid=g['steam_app_id']; exact=c[c.name.map(norm)==norm(g['game_title'])]
    if aid:
        match=c[c.steam_app_id==aid]
        return (aid,match.iloc[0]['name'] if len(match)==1 else '', 'registry_mapping_catalog_match' if len(match)==1 else 'registry_mapping_not_in_catalog',';'.join(exact.steam_app_id))
    return ('','','unverified_unique_title_candidate' if len(exact)==1 else 'ambiguous_title_candidate' if len(exact)>1 else 'no_exact_title_candidate',';'.join(exact.steam_app_id))
def screen(g,a,s,out,video):
    import cv2, math
    from PIL import Image, ImageDraw
    need(g['game_id'] in INITIAL and g['game_id'] not in RESERVED,'Not in initial screening allowlist')
    need(s['representativeness'] not in {'targeted','exploratory'} and a['source_type'] not in {'targeted','promotional','supplemental','edited'},'Nonrepresentative source')
    need(not a['parent_recording_id'],'Derived recording excluded')
    before=sha(video);need(not a['processing_sha256'] or before==a['processing_sha256'],'Recording fingerprint mismatch')
    dst=out/'screening'/g['game_id'];dst.mkdir(parents=True);frames=dst/'frames';frames.mkdir()
    cap=cv2.VideoCapture(str(video));rows=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);count=cap.get(cv2.CAP_PROP_FRAME_COUNT);need(cap.isOpened() and math.isfinite(fps) and math.isfinite(count) and fps>0 and count>=40,'Cannot sample 40 frames')
        for i in range(40):
            idx=min(int(count)-1,int((i+.5)*count/40));ok=cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ret,img=cap.read() if ok else (False,None)
            need(ret,'Decode failed at requested frame '+str(idx));pos=cap.get(cv2.CAP_PROP_POS_FRAMES);need(abs(pos-1-idx)<1.1,'Decoder frame position mismatch')
            name=f'frame_{i:03d}.jpg';p=frames/name;need(cv2.imwrite(str(p),img,[cv2.IMWRITE_JPEG_QUALITY,95]),'Frame write failed')
            rows.append(dict(game_id=g['game_id'],session_id=a['session_id'],recording_id=a['recording_id'],frame_id=name,source_frame_index=idx,timestamp_s=idx/fps,image_path=rel(p),image_sha256=sha(p),review_status='unreviewed',include='',notes=''))
    finally:cap.release()
    need(sha(video)==before,'Video changed while sampling')
    pd.DataFrame(rows).to_csv(dst/'screening_manifest.csv',index=False)
    for start in range(0,40,9):
        sheet=Image.new('RGB',(1920,1170),'black');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[start:start+9]):
            with Image.open(ROOT/r['image_path']) as im:
                im.thumbnail((640,360));x=(j%3)*640;y=(j//3)*390;sheet.paste(im,(x+(640-im.width)//2,y+30+(360-im.height)//2));draw.text((x+5,y+5),f"{r['frame_id']} | {r['timestamp_s']:.2f}s",fill='white')
        sheet.save(dst/f'sheet_{start//9:03d}.jpg',quality=92)
    (dst/'sampling.json').write_text(json.dumps(dict(game_id=g['game_id'],recording_id=a['recording_id'],source_path=a['processing_relative_path'],source_sha256=before,sampling_method='40 equal-duration bin midpoints via source frame index; not activity-enriched',sampling_purpose='representative_candidate_screening',profile_approved=False,source_fps=fps,source_frame_count=count,source_type=a['source_type'],permission_status=a['permission_status'],script_sha256=sha(Path(__file__))),indent=2),encoding='utf-8')
    return len(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory-only',action='store_true');p.add_argument('--games',nargs='+',choices=sorted(INITIAL));a=p.parse_args()
    g,s,r=load(ROOT);gg={x['game_id']:x for x in g};ss={(x['game_id'],x['session_id']):x for x in s};rr={x['recording_id']:x for x in r};videos=video_root();need(videos.is_dir(),'Video root missing')
    cp=catalog('xavier');need(sha(cp)==CAT_SHA,'Xavier catalog fingerprint differs from historical reference; inspect before continuing');c=readcsv(cp);need(len(c)==1621 and {'steam_app_id','name'}<=set(c) and c.steam_app_id.is_unique,'Unexpected catalog schema/membership')
    snap=ART/'dataset_snapshot_12_games_01';md=json.loads((snap/'snapshot.json').read_text());need(sha(snap/'development_frames.csv')==md['membership_sha256'],'Snapshot membership changed');m=readcsv(snap/'development_frames.csv');train12=set(m.game_id);need(len(m)==3790 and len(train12)==12 and not train12&(RESERVED|HISTORICAL),'Unexpected snapshot')
    train6={'doom_eternal','minecraft','nightreign','stardew_valley','hollow_knight','terraria'};profile_dirs=[];profile_games={}
    for f in sorted((ROOT/'artifacts/profiles').glob('*/inference_profiles.csv')):
        df=readcsv(f);need('game_id' in df,'Unexpected historical profile schema');profile_dirs.append(dict(path=rel(f),sha256=sha(f),rows=len(df)))
        for gid in df.game_id:
            if gid not in RESERVED:profile_games.setdefault(gid,[]).append(rel(f))
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ART/f'representative_profile_inventory_01_{stamp}';out.mkdir(parents=True);inv=[];records=[];status=[];registry={x:sha(ROOT/'config'/x) for x in ('games.csv','sessions.csv','recordings.csv')}
    for x in r:
        session=ss[(x['game_id'],x['session_id'])];v=videos/x['processing_relative_path'] if x['processing_relative_path'] else None;records.append(dict(**x,local_file_present=bool(v and v.is_file()),representativeness=session['representativeness'],contamination_notes=session['contamination_notes']))
    for x in g:
        gid=x['game_id'];asset=rr[x['primary_recording_id']];ses=ss[(gid,asset['session_id'])];v=videos/asset['processing_relative_path'] if asset['processing_relative_path'] else None;present=bool(v and v.is_file());aid,name,mapping_status,candidates=mapping(x,c)
        reason='reserved_no_processing' if gid in RESERVED else 'missing_recording' if not present else 'unverified_mapping_or_outside_catalog' if mapping_status!='registry_mapping_catalog_match' else 'targeted_or_promotional_historical_only' if ses['representativeness'] in {'targeted','exploratory'} or asset['source_type'] in {'targeted','promotional','supplemental','edited'} else 'initial_screening_candidate' if gid in INITIAL else 'requires_explicit_review'
        supp_paths=[] if gid in RESERVED else [rel(z) for z in (ART/'supplemental_clip_cache_01').glob(gid+'_*/features.npz')]
        inv.append(dict(**x,primary_video_present=present,primary_video_path=asset['processing_relative_path'],source_type=asset['source_type'],representativeness=ses['representativeness'],contamination_notes=ses['contamination_notes'],permission_status=asset['permission_status'],catalog_steam_name=name,catalog_mapping_check=mapping_status,exact_title_candidate_ids=candidates,training_six=gid in train6,training_twelve=gid in train12,prospective_supplemental=gid in SUPP,historical_eval=gid in HISTORICAL,reserved=gid in RESERVED,legacy_cache_present=(ROOT/'features'/f'{gid}.npz').is_file(),snapshot_cache_present=gid in train12 and (snap/'features'/f'{gid}.npz').is_file(),supplemental_cache_paths=';'.join(supp_paths),historical_profile_paths=';'.join(profile_games.get(gid,[])),new_profile_status=reason))
        if not a.inventory_only and gid in (set(a.games) if a.games else INITIAL):
            if reason!='initial_screening_candidate':status.append(dict(game_id=gid,status='skipped',reason=reason));continue
            try:
                print('Preparing representative screening:',gid,flush=True);n=screen(x,asset,ses,out,v);status.append(dict(game_id=gid,status='screening_ready',frames=n))
            except Exception as e:status.append(dict(game_id=gid,status='error',reason=str(e)));print('ERROR',gid,e,flush=True)
    pd.DataFrame(inv).to_csv(out/'game_inventory.csv',index=False);pd.DataFrame(records).to_csv(out/'recording_inventory.csv',index=False);pd.DataFrame(status,columns=['game_id','status','reason','frames']).to_csv(out/'screening_status.csv',index=False)
    need(all(sha(ROOT/'config'/k)==v for k,v in registry.items()),'Registry changed during audit')
    (out/'report.json').write_text(json.dumps(dict(catalog_path=rel(cp),catalog_sha256=sha(cp),catalog_rows=len(c),registry_sha256=registry,training_membership_sha256=md['membership_sha256'],historical_profiles=profile_dirs,registered_games=len(g),local_recorded_games=len({x['game_id'] for x in records if x['local_file_present']}),local_sessions=len({(x['game_id'],x['session_id']) for x in records if x['local_file_present']}),screening_status=status,profile_exports_created=False,no_model_predictions=True,no_reserved_video_reads=True,script_sha256=sha(Path(__file__))),indent=2),encoding='utf-8')
    dest=out/f'representative_profile_inventory_screening_{stamp}.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f!=dest and f.parent.name!='frames':z.write(f,f.relative_to(out).as_posix())
    with zipfile.ZipFile(dest) as z:need(z.testzip() is None,'Archive integrity failure')
    print('UPLOAD:',dest,flush=True)
    return int(any(x['status']=='error' for x in status))
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
