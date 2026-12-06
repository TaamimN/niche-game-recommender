"""Reusable, cache-preserving Windows workflow; invoked by batch_scripts/*.bat."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

from config.workspace_paths import ROOT, artifact, catalog, output, video_root
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from data_io import read_cache, load_annotations
from schema import KEYS, LABELS, SCHEMA_ID
from merge_annotation_batch import merge, read, key, FIELDS

from config.recording_manifest import projection, PROJECTION_FIELDS
from pipeline.annotation_batches import plan_groups, checked, package, template_path
CATALOG = catalog('xavier')
LOG = artifact('iteration_03','models')/'classifier.joblib'
MLP = artifact('iteration_03_mlp','models')/'classifier.joblib'
REF = artifact('annotation_free_iteration_03','references')/'reference_mean.npy'
VIDEOS = str(video_root())
ENCODER = 'openai/clip-vit-base-patch32'
TRAIN = {'nightreign','terraria','hollow_knight','stardew_valley','minecraft','doom_eternal'}
SIMS = ['raw_clip_cosine.csv','centered_clip_cosine.csv','zero_shot_cosine.csv','logistic_cosine.csv']
EXPORTS = ['batch_config.json','processing_status.csv','inference_profiles.csv','steam_visual_profiles.csv'] + SIMS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(script, *args):
    cmd = [sys.executable, str(ROOT/script), *map(str,args)]
    print('> '+subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,check=True,cwd=ROOT)


def manifest(profile_only=False):
    d = pd.DataFrame(projection(profile_only=profile_only),columns=PROJECTION_FIELDS,dtype=str)
    require(set(['game_id','video_filename','steam_app_id','role','notes']) <= set(d), 'Invalid manifest')
    require(d.game_id.is_unique and d.game_id.str.fullmatch(r'[a-z][a-z0-9_]*').all(), 'Invalid/duplicate game IDs')
    return d.set_index('game_id',drop=False)


def game_paths(game, videos):
    d = manifest()
    require(game in d.index, f'Unknown game: {game}. Coordinate manifest entry and title with Chat 1/3 first.')
    filename = d.loc[game,'video_filename']
    require(bool(re.fullmatch(r'[A-Za-z0-9_ -]+\.mp4',filename,re.I)), f'No valid video filename for {game}')
    analysis = Path('samples')/(Path(filename).stem+'_analysis')
    return Path(videos)/filename, analysis, Path('features')/(game+'.npz'), Path('annotations')/(game+'.csv')


def frame_table(folder, game):
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    require(paths and all(re.fullmatch(r'frame_\d+',p.stem) for p in paths), f'Invalid original frames: {folder}')
    ts = [int(p.stem.split('_')[-1]) for p in paths]
    require(len(set(ts))==len(ts), 'Duplicate frame timestamps')
    return pd.DataFrame(dict(game_id=game,session_id='run01',frame_id=[p.name for p in paths],timestamp_s=ts))


def same_frames(a,b):
    cols=KEYS+['timestamp_s']
    return a[cols].sort_values(KEYS).reset_index(drop=True).equals(b[cols].sort_values(KEYS).reset_index(drop=True))


def check_cache(cache,game,expected=None):
    t,x,m,name=read_cache(cache)
    require(set(t.game_id)=={game} and name==ENCODER and x.shape[1]==512, f'Unexpected cache identity/encoder: {cache}')
    if expected is not None:
        require(same_frames(t,expected),f'Cache does not match original frames: {cache}; do not overwrite')
    return t


def prepare(a):
    video,analysis,cache,master=game_paths(a.game,a.videos)
    target=a.target_frames if a.target_frames is not None else (40 if a.mode=='inference' else 120)
    require(target>0 and a.batch_size>0 and a.batch_frames>0 and a.block_seconds>0,'Sampling settings must be positive')
    if analysis.exists():
        print(f'Reusing {analysis}; existing sampling is unchanged.',flush=True)
    else:
        require(not cache.exists(), 'Cache exists without local frames; use export for inference or inspect before extracting new frames.')
        require(video.is_file(),f'Video missing: {video}')
        from experiments.visual.process_gameplay_batch import sample_interval
        interval=sample_interval(video,1,target)
        analysis.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=analysis.parent,prefix='.prepare_') as tmp:
            stage=Path(tmp)/'analysis'
            run('extract_frames.py','--video',video,'--interval',interval,'--output',stage,'--no-contact-sheets')
            frame_table(stage/'frames',a.game)
            require(not analysis.exists(),f'Output appeared: {analysis}')
            stage.rename(analysis)
    frames=analysis/'frames'; expected=frame_table(frames,a.game)
    if cache.exists():
        check_cache(cache,a.game,expected); print(f'Reusing {cache}',flush=True)
    else:
        cache.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent,prefix='.encode_') as tmp:
            stage=Path(tmp)/cache.name
            run('extract_features.py','--frames',frames,'--game',a.game,'--session','run01','--output',stage,'--batch-size',a.batch_size,'--model',ENCODER)
            check_cache(stage,a.game,expected)
            require(not cache.exists(),f'Cache appeared: {cache}')
            stage.rename(cache)
    if a.mode=='annotation':
        if master.exists():
            require(same_frames(load_annotations([master]),expected),f'Master does not match frames: {master}')
        else:
            run('annotation_template.py','--frames',frames,'--game',a.game,'--session','run01','--output',master)
        batches=analysis/'batches'
        if batches.exists():
            plan=pd.read_csv(batches/'batch_plan.csv',dtype={'game_id':str,'session_id':str,'frame_id':str,'archive':str})
            require(not plan.duplicated(KEYS).any() and len(plan.merge(expected,on=KEYS+['timestamp_s']))==len(plan),'Existing batch plan contains unknown frames; inspect rather than regenerate')
            require((batches/'evidence').is_dir(),'Missing permanent batch evidence; migrate the old archives before use')
            print('Reusing original batch plan; no reshuffling.',flush=True)
        else:
            ann=load_annotations([master])
            require(ann.review_status.eq('unreviewed').all(),'Existing reviewed master without batch plan; inspect manually')
            run('pack_annotation_batches.py','--frames',frames,'--game',a.game,'--session','run01','--output',batches,'--block-seconds',a.block_seconds,'--max-mib',10,'--max-frames',a.batch_frames,'--seed',42,'--plan-only')
        groups=plan_groups(batches)
        ann=load_annotations([master]); pending={tuple(r[k] for k in KEYS) for _,r in ann[ann.review_status=='unreviewed'].iterrows()}
        nums=a.batches if a.batches is not None else [n for n,rr in groups.items() if any(key(r) in pending for r in rr)][:1]
        for n in nums: print(f'Upload: {package(batches,n)}',flush=True)
        if not nums: print('No remaining unreviewed planned batches.',flush=True)
        print('Use --batches 2 3 to request other numbered batches. Original plan unchanged.',flush=True)
    else:
        print('Inference-only: no annotations or screening required. Use export_profiles.bat next.',flush=True)
    print(f'Prepared {len(expected)} frames (target {target}; actual may differ).',flush=True)


def frozen(previous=None, need_mlp=False):
    if previous is None: previous=artifact('batch_iteration_03_verified','profiles')
    cfg=json.loads((previous/'batch_config.json').read_text(encoding='utf-8'))
    require(sha(LOG)==cfg['classifier_sha256'] and sha(REF)==cfg['reference_sha256'],'Frozen logistic/reference fingerprint mismatch')
    paths=[LOG,MLP] if need_mlp else [LOG]
    for p in paths:
        b=joblib.load(p) # trusted local model only
        require(b['schema_id']==SCHEMA_ID and b['model_name']==ENCODER and b['embedding_dim']==512 and set(b['training_games'])==TRAIN and len(b['models'])==17,f'Unexpected model: {p}')
    return {str(p):sha(p) for p in paths+[REF]}


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return read(f)


def write_zip(path, files, notes=None):
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(f,f.name)
        if notes: z.writestr('PROVENANCE.txt',notes)
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None, 'ZIP integrity failure')


def evaluate(a):
    _,analysis,cache,master=game_paths(a.game,a.videos)
    fingerprints=frozen(need_mlp=True)
    require(a.game not in TRAIN,'Not independent: game was used to train iteration 03')
    t=check_cache(cache,a.game,frame_table(analysis/'frames',a.game))
    require(same_frames(load_annotations([master]),t),'Master/cache frame mismatch')
    batches=analysis/'batches'
    out=output(a.output or f'{a.game}_holdout_iteration_03','evaluations')
    require(not out.exists(),f'Evaluation already exists: {out}; use a new --output name for a new evaluation')
    found={int(m.group(1)):p for p in batches.glob(f'{a.game}_batch_*_annotations.csv') if (m:=re.fullmatch(re.escape(a.game)+r'_batch_(\d{3,})_annotations\.csv',p.name))}
    nums=sorted(found) if a.batches is None else sorted(set(a.batches))
    require(nums and all(n in found and n>0 for n in nums),'No matching returned CSVs or requested batch missing')
    original=read_rows(master); baseline={key(r):r for r in original}; original_hash=sha(master)
    out.parent.mkdir(exist_ok=True)
    # Stage all merges AND evaluations before touching the master. A failed run can be retried.
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.evaluation_') as tmp:
        tmp=Path(tmp); current=master; seen=set()
        for n in nums:
            update=found[n]; archive=template_path(batches,n); new=read_rows(update)
            load_annotations([update])
            expected=read_rows(archive)
            keys={key(r) for r in new}; ek={key(r):r for r in expected}
            require(len(keys)==len(new)==len(expected)==len(ek) and keys==set(ek) and not keys&seen,'Batch mismatch/duplicate IDs')
            require(all(k in baseline for k in keys),'Unknown batch frame ID')
            require(all(int(r['timestamp_s'])==int(ek[key(r)]['timestamp_s'])==int(baseline[key(r)]['timestamp_s']) and r['review_status']!='unreviewed' and (r['include']=='1' or not any(r[l] for l in LABELS)) for r in new),'Invalid batch timestamp/status/exclusion')
            seen.update(keys)
            if all(baseline[key(r)]==r for r in new):
                print(f'Batch {n:03d}: exact annotations already merged; skipping.',flush=True); continue
            require(all(baseline[k]['review_status']=='unreviewed' for k in keys),f'Batch {n:03d} conflicts with existing reviews; no overwrite')
            stage=tmp/f'merge_{n:03d}.csv'; merge(current,update,archive,stage); current=stage
        final=read_rows(current)
        require([key(r) for r in final]==[key(r) for r in original],'Master order changed')
        require(all(r==baseline[key(r)] for r in final if key(r) not in seen),'Unrelated annotations changed')
        for n in nums:
            actual={key(r):r for r in final}
            require(all(actual[key(r)]==r for r in read_rows(found[n])),'Merged annotation mismatch')
        ann=load_annotations([current]); eligible=ann[(ann.include==1)&(ann.review_status!='unreviewed')]
        require(len(eligible)>0,'No included reviewed/provisional frames')
        print(ann.groupby(['review_status','include']).size().to_string(),flush=True)
        result=tmp/'result'; result.mkdir()
        for name,model in [('logistic',LOG),('mlp',MLP)]:
            pred=result/f'{name}_predictions.csv'; ev=result/f'{name}_evaluation.csv'
            run('predict.py','--features',cache,'--classifier',model,'--output',pred)
            run('evaluate.py','--predictions',pred,'--annotations',current,'--output',ev)
            require(len(pd.read_csv(pred))==len(t) and len(pd.read_csv(ev))==2*len(LABELS),'Incomplete evaluation')
        snapshot=result/'annotation_snapshot.csv'; shutil.copyfile(current,snapshot)
        config=result/'evaluation_config.json'; config.write_text(json.dumps(dict(game_id=a.game,batches=nums,annotation_sha256=sha(snapshot),cache_sha256=sha(cache),frozen_fingerprints=fingerprints,schema_id=SCHEMA_ID,labels=list(LABELS),included=len(eligible),note='Provisional labels may be present; MLP hash recorded, not compared to historical baseline.'),indent=2),encoding='utf-8')
        write_zip(result/'results.zip',sorted(result.glob('*.csv'))+[config])
        require(sha(master)==original_hash and all(sha(Path(p))==v for p,v in fingerprints.items()),'Input changed during evaluation; no commit')
        require(not out.exists(),f'Output appeared: {out}')
        if current!=master:
            backup=batches/f'{a.game}_backup_{original_hash[:16]}.csv'
            if backup.exists(): require(sha(backup)==original_hash,'Backup conflict')
            else:
                with backup.open('xb') as f: f.write(master.read_bytes())
            # Atomic replacement on same project filesystem.
            os.replace(current,master)
        result.rename(out)
    print(f'Upload {out / "results.zip"} to Chat 2. Frozen models unchanged.',flush=True)


def export(a):
    previous=artifact(a.previous,'profiles')
    fingerprints=frozen(previous)
    old=pd.read_csv(previous/'inference_profiles.csv',dtype={'steam_app_id':str}).set_index('game_id')
    d=manifest(profile_only=True); games=a.games or [g for g in d.index if (Path('features')/(g+'.npz')).is_file()]
    require(len(games)==len(set(games)) and set(old.index)<=set(games)<=set(d.index),'Consolidated export must include all previous games and only manifest IDs')
    out=output(a.output,'profiles')
    require(not out.exists(),f'Export already exists: {out}; select fresh output name')
    counts={g:len(check_cache(Path('features')/(g+'.npz'),g)) for g in games}
    # No missing caches permitted, so the inherited processor can never silently extract extra footage.
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.export_') as tmp:
        stage=Path(tmp)/'profiles'
        manifest_path=Path(tmp)/'manifest.csv'
        d.to_csv(manifest_path,index=False)
        run('experiments/process_gameplay_batch.py','--manifest',manifest_path,'--videos',a.videos,'--catalog',CATALOG,'--classifier',LOG,'--reference',REF,'--output',stage,'--games',*games)
        shutil.copyfile(manifest_path,stage/'manifest_snapshot.csv')
        new=pd.read_csv(stage/'inference_profiles.csv',dtype={'steam_app_id':str}).set_index('game_id'); mapped=pd.read_csv(stage/'steam_visual_profiles.csv',dtype={'steam_app_id':str}); status=pd.read_csv(stage/'processing_status.csv').set_index('game_id')
        require(new.index.is_unique and set(new.index)==set(games) and status.index.is_unique and set(status.index)==set(games),'Incomplete export')
        require(status.status.eq('ok').all() and status.detail.eq('reuse_cache').all(),'Unexpected cache processing')
        require(new.n_frames.to_dict()==counts,'Frame count mismatch')
        require(set(new.index[new.trained_on_game])==TRAIN.intersection(games),'Training membership mismatch')
        expected={g:d.loc[g,'steam_app_id'] for g in games if d.loc[g,'steam_app_id']}
        require(mapped.game_id.is_unique and mapped.set_index('game_id').steam_app_id.to_dict()==expected,'Steam mapping mismatch')
        require(old.steam_app_id.fillna('').equals(new.loc[old.index,'steam_app_id'].fillna('')),'Previous Steam mapping changed; coordinate before exporting')
        require(old[['n_frames','n_sessions','trained_on_game']].equals(new.loc[old.index,['n_frames','n_sessions','trained_on_game']]),'Previous frame/session counts or training membership changed')
        cols=[c for c in old if c.startswith(('embedding_','centered_embedding_','clip_margin_','student_score_'))]
        require(len(cols)==1070 and set(cols)<=set(new),'Feature schema mismatch')
        np.testing.assert_allclose(new.loc[old.index,cols],old[cols],rtol=1e-10,atol=1e-12,equal_nan=True)
        require(new.filter(like='student_score_').notna().sum(axis=1).eq(17).all(),'Unexpected supervised coverage')
        for f in SIMS:
            x=pd.read_csv(previous/f,index_col=0); y=pd.read_csv(stage/f,index_col=0)
            require(set(y.index)==set(y.columns)==set(games),'Similarity matrix mismatch')
            np.testing.assert_allclose(y.loc[x.index,x.columns],x,rtol=1e-10,atol=1e-12,equal_nan=True)
        require(all(sha(Path(p))==v for p,v in fingerprints.items()),'Frozen input changed during export')
        notes=[f'Registry projection SHA-256: {sha(manifest_path)}','Frozen iteration 03; all frames in each existing cache used. Sampling provenance of legacy caches is not verified. All annotation-derived scores are uncalibrated.']
        if 'civilization_6' in games:
            notes.append('EXPLORATORY: existing Civilization VI recording contains promotional/cinematic material and older-game footage; retain eight-game cleaner baseline for sensitivity analysis.')
        if 'monster_hunter_world' in games:
            notes.append('Monster Hunter: World footage has a development-build watermark.')
        prior=previous/'PROVENANCE.txt'
        if prior.is_file(): notes.append('Previous provenance:\n'+prior.read_text(encoding='utf-8'))
        elif (previous/(previous.name+'.zip')).is_file():
            with zipfile.ZipFile(previous/(previous.name+'.zip')) as z:
                if 'PROVENANCE.txt' in z.namelist(): notes.append('Previous provenance:\n'+z.read('PROVENANCE.txt').decode('utf-8'))
        if a.note: notes.append(a.note)
        (stage/'PROVENANCE.txt').write_text('\n\n'.join(notes)+'\n',encoding='utf-8')
        cfg=json.loads((stage/'batch_config.json').read_text(encoding='utf-8'))
        require(cfg['classifier_sha256']==fingerprints[str(LOG)] and cfg['reference_sha256']==fingerprints[str(REF)],'Export fingerprint mismatch')
        write_zip(stage/(out.name+'.zip'),[stage/f for f in EXPORTS]+[stage/'PROVENANCE.txt',stage/'manifest_snapshot.csv'])
        require(not out.exists(),f'Output appeared: {out}'); stage.rename(out)
    print(new[['n_frames','trained_on_game']].to_string(),flush=True)
    print(f'Validated {len(games)} games; {len(mapped)} Steam mapped; {sum(counts.values())} frames. Previous profiles/similarities unchanged within tolerance. Send {out / (out.name+".zip")} to Chat 1.',flush=True)


def simple_name(s):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',s): raise argparse.ArgumentTypeError('Use a simple directory name, not a path')
    return s


def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare'); q.add_argument('game'); q.add_argument('--mode',choices=['annotation','inference'],default='annotation'); q.add_argument('--target-frames',type=int); q.add_argument('--batches',type=int,nargs='+',help='Generate only these batch numbers; default next unreviewed batch'); q.add_argument('--batch-frames',type=int,default=40); q.add_argument('--block-seconds',type=int,default=60); q.add_argument('--batch-size',type=int,default=8); q.add_argument('--videos',default=VIDEOS); q.set_defaults(func=prepare)
    q=sub.add_parser('evaluate'); q.add_argument('game'); q.add_argument('--batches',type=int,nargs='+'); q.add_argument('--output',type=simple_name); q.add_argument('--videos',default=VIDEOS); q.set_defaults(func=evaluate)
    q=sub.add_parser('export'); q.add_argument('--previous',type=simple_name,required=True); q.add_argument('--output',type=simple_name,required=True); q.add_argument('--games',nargs='+'); q.add_argument('--videos',default=VIDEOS); q.add_argument('--note'); q.set_defaults(func=export)
    a=p.parse_args(); a.func(a)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'ERROR: {exc}',file=sys.stderr); sys.exit(1)
