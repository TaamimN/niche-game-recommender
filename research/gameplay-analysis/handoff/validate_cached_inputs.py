"""Validate transferred bytes and development membership, without loading pickles or images."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from pipeline.data_io import load_features,load_annotations,align
from pipeline.schema import KEYS,LABELS,SCHEMA_ID

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    report=json.loads((ROOT/'handoff/transfer_report.json').read_text()); files=report['files']
    for f in files: require(sha(ROOT/f['path'])==(f['sha256'] or f['actual_sha256']),f['path'])
    print(f'Verified {len(files)} transferred files (SHA-256).')
    v=ROOT/'artifacts/experiments/visual'; a=v/'dataset_snapshot_12_games_01'; b=v/'dataset_snapshot_15_games_01'; m12=json.loads((a/'snapshot.json').read_text()); m15=json.loads((b/'snapshot.json').read_text())
    require(sha(a/'snapshot.json')==m15['parent_snapshot_sha256'],'Parent snapshot fingerprint')
    require(m12['source']['schema_id']==m15['schema_id']==SCHEMA_ID,'Schema fingerprint')
    for f,h in m12['source']['hashes'].items():
        q=(b/f) if f.startswith(('annotations/','features/')) else ROOT/f
        require(sha(q)==h,f'Parent shared input {f}')
    for f,h in m15['hashes'].items():
        if (b/f).is_file(): require(sha(b/f)==h,f'Expanded snapshot input {f}')
    sessions=m15['session_inputs']; reserved={'portal_2','monster_hunter_world','civilization_6','hedgewars','freedroid_rpg','dishonored'}
    require(not {i['game_id'] for i in sessions}&reserved,'Reserved holdout in snapshot')
    t,x,margin,enc=load_features([b/i['feature_path'] for i in sessions]); ann=load_annotations([b/i['annotation_path'] for i in sessions]); d,ii=align(t,ann)
    require(enc==m15['encoder'] and x.shape[1]==512,'Unexpected encoder')
    cols=KEYS+['timestamp_s','include','review_status']+list(LABELS)
    def check(base,meta,expected):
        q=base/'development_frames.csv'; require(sha(q)==meta['membership_sha256'],'Membership hash'); ref=pd.read_csv(q,dtype={k:str for k in KEYS}); require(len(ref)==expected and not ref.duplicated(KEYS).any(),'Membership size/keys'); actual=ref[KEYS].merge(d[cols],on=KEYS,validate='one_to_one'); pd.testing.assert_frame_equal(actual[cols],ref[cols],check_dtype=False); return ref
    parent=check(a,m12,3790); current=check(b,m15,3928); require(len(d)==len(current),'Expanded alignment size'); require(len(parent[KEYS].merge(current[KEYS],on=KEYS))==len(parent),'Parent not subset'); require(current.groupby('game_id').size().to_dict()==m15['counts'],'Game counts'); require(len(current[['game_id','session_id']].drop_duplicates())==16,'Session count')
    known=int(current[list(LABELS)].notna().sum().sum()); unknown=int(current[list(LABELS)].isna().sum().sum())
    print(f'12-game snapshot: {len(parent)} frames; 15-game snapshot: {len(current)} frames, 16 sessions, 512 dimensions, {len(LABELS)} labels, {known} known, {unknown} unknown.')
    print('Cached data validated. Original image evidence, model loading, historical reproduction and publication eligibility NOT validated.')
if __name__=='__main__': main()
