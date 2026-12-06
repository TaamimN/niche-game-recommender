"""Exploratory game similarity from cached CLIP features; run inside gameplay_pipeline_v2.
Uses reviewed/provisional included frames only. No training or model downloads.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import itertools
import json
from pathlib import Path
import sys

from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from schema import LABELS, SCHEMA_ID
from data_io import load_features, load_annotations, align

# Full-catalog TF-IDF snapshot, Xavier branch, blob a7b8722709fec414c7090b15c47a4659aba674ae.
# Smooth IDF, raw term frequency, L2 normalization, existing comma tokenizer.
# Recompute from any newer catalog with --catalog instead of using the snapshot.
NAMES = {'stardew_valley':'Stardew Valley','terraria':'Terraria','hollow_knight':'Hollow Knight',
         'doom_eternal':'DOOM Eternal','monster_hunter_world':'Monster Hunter: World',
         'civilization_vi':'Sid Meier’s Civilization® VI','portal_2':'Portal 2',
         'minecraft':'Minecraft','nightreign':'ELDEN RING NIGHTREIGN'}
SNAPSHOT_SHA = 'a7b8722709fec414c7090b15c47a4659aba674ae'
# order: Stardew, Portal, Civ, Terraria, Doom, Monster Hunter, Hollow Knight
SNAPSHOT_IDS = ['stardew_valley','portal_2','civilization_vi','terraria','doom_eternal','monster_hunter_world','hollow_knight']
SNAPSHOT_VALUES = [.16877281155060547,.15974002951961458,.3748981405876357,.09053947605395168,.1421584348720822,.1732033110909627,
 .14645977276476746,.2087889230393712,.14161277647658743,.1361234599628804,.13792729972078677,
 .20078979017497658,.08854278900619628,.08099423792326892,.061118225976302856,
 .15208949536634897,.24118858111504082,.25239274609034273,.1522420727662124,.15574423076542349,.22252612136321093]
SNAPSHOT = {frozenset(k):v for k,v in zip(itertools.combinations(SNAPSHOT_IDS,2),SNAPSHOT_VALUES)}


def metadata(games, catalog):
    if catalog is None:
        return {g: g in SNAPSHOT_IDS for g in games}, lambda a,b: (1. if a == b and a in SNAPSHOT_IDS else SNAPSHOT.get(frozenset((a,b)),np.nan)), {
            'source':'Xavier branch catalog snapshot, 1621 games', 'blob_sha':SNAPSHOT_SHA,
            'url':'https://github.com/TaamimN/niche-game-recommender/blob/xavier/cleaned_games.csv'}
    from sklearn.feature_extraction.text import TfidfVectorizer
    c = pd.read_csv(catalog)
    if not {'name','combined_features'} <= set(c): raise ValueError('Catalog requires name and combined_features')
    name_keys = c.name.astype(str).str.strip().str.casefold()
    if name_keys.duplicated().any(): raise ValueError('Duplicate catalog game names; resolve before comparing')
    indices = {g: int(matches[0]) for g in games if len(matches := np.flatnonzero(name_keys.eq(NAMES.get(g,g).casefold()))) == 1}
    mat = TfidfVectorizer(tokenizer=lambda s:[t.strip().lower() for t in str(s).split(',') if t.strip()],token_pattern=None,lowercase=False).fit_transform(c.combined_features.astype(str))
    def sim(a,b):
        return float(mat[indices[a]].multiply(mat[indices[b]]).sum()) if a in indices and b in indices else np.nan
    return {g:g in indices for g in games},sim,{'source':str(catalog),'catalog_rows':len(c)}


def cosine(a,b):
    if not np.isfinite(a).all() or not np.isfinite(b).all(): return np.nan
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a,b)/den,-1,1)) if den > 1e-12 else np.nan


def pool(d, values):
    # Equal weight per session; equal weight per selected frame within a session.
    cols = list(range(values.shape[1]))
    v = pd.DataFrame(values,columns=cols)
    v['game_id'] = d.game_id.to_numpy(); v['session_id'] = d.session_id.to_numpy()
    return v.groupby(['game_id','session_id'])[cols].mean().groupby('game_id').mean()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',nargs='+',required=True)
    p.add_argument('--classifier',type=Path,required=True,help='Trusted locally trained v2 joblib file')
    p.add_argument('--catalog',type=Path,help='Optional full catalog CSV; otherwise use checked metadata snapshot')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if len(set(a.games)) != len(a.games) or len(a.games)<2: p.error('Supply at least two unique game IDs')
    if a.output.exists(): p.error('Use a fresh output directory')
    table,x,m,name=load_features([Path('features')/(g+'.npz') for g in a.games])
    ann=load_annotations([Path('annotations')/(g+'.csv') for g in a.games])
    d,ix=align(table,ann);x=x[ix];m=m[ix]
    if set(d.game_id)!=set(a.games): raise ValueError('Every requested game needs included annotations')
    b=joblib.load(a.classifier)
    if b.get('schema_id')!=SCHEMA_ID or b['model_name']!=name or b['embedding_dim']!=x.shape[1]: raise ValueError('Classifier/cache mismatch')
    labels=[label for label in LABELS if label in b['models']]
    if not labels: raise ValueError('No trained label classifiers')
    student=np.column_stack([b['models'][label].predict_proba(x)[:,1] for label in labels])
    # Match the label dimensions exactly; center student at .5 to retain signed evidence.
    clip=m[:,[list(LABELS).index(label) for label in labels]]
    raw=pool(d,x); cp=pool(d,clip); sp=pool(d,student)
    games=a.games; found, meta, provenance=metadata(games,a.catalog)
    manifest=pd.read_csv('recordings.csv',dtype=str,keep_default_na=False)
    if manifest.duplicated(['game_id','session_id']).any(): raise ValueError('Duplicate recording manifest keys')
    role_map={(r.game_id,r.session_id):r.role for r in manifest.itertuples()}
    coverage=[]
    for g in games:
        mask=d.game_id.eq(g); sessions=sorted(set(d.loc[mask,'session_id']))
        coverage.append(dict(game_id=g,metadata_available=found[g],cached_frames=int(table.game_id.eq(g).sum()),included_frames=int(mask.sum()),sessions=len(sessions),recording_roles=';'.join(sorted({role_map.get((g,s),'missing_manifest') for s in sessions})),classifier_trained_on_game=g in set(b['training_games'])))
    rows=[]
    for g,h in itertools.combinations(games,2):
        md=meta(g,h); rv=cosine(raw.loc[g].to_numpy(),raw.loc[h].to_numpy()); cv=cosine(cp.loc[g].to_numpy(),cp.loc[h].to_numpy()); sv=cosine(2*sp.loc[g].to_numpy()-1,2*sp.loc[h].to_numpy()-1)
        rows.append(dict(game_a=g,game_b=h,metadata_cosine=md,raw_clip_cosine=rv,clip_label_cosine=cv,student_label_cosine=sv))
    pairs=pd.DataFrame(rows)
    a.output.mkdir(parents=True)
    pairs.to_csv(a.output/'pairwise_similarity.csv',index=False)
    pd.DataFrame(coverage).to_csv(a.output/'coverage.csv',index=False)
    for n in ['metadata_cosine','raw_clip_cosine','clip_label_cosine','student_label_cosine']:
        matrix=pd.DataFrame(np.nan,index=games,columns=games)
        for row in rows:
            matrix.loc[row['game_a'],row['game_b']]=matrix.loc[row['game_b'],row['game_a']]=row[n]
        for g in games:
            if n=='metadata_cosine': matrix.loc[g,g]=meta(g,g)
            else:
                v=raw.loc[g].to_numpy() if n=='raw_clip_cosine' else cp.loc[g].to_numpy() if n=='clip_label_cosine' else 2*sp.loc[g].to_numpy()-1
                matrix.loc[g,g]=cosine(v,v)
        matrix.to_csv(a.output/(n+'.csv'),index_label='game_id')
    profiles=pd.concat([cp.set_axis(['clip_margin_'+l for l in labels],axis=1),sp.set_axis(['student_score_'+l for l in labels],axis=1)],axis=1)
    profiles.to_csv(a.output/'label_profiles.csv',index_label='game_id')
    (a.output/'experiment.json').write_text(json.dumps({'encoder':name,'classifier':str(a.classifier),'classifier_training_games':list(map(str,b['training_games'])),'matched_labels':labels,'metadata':provenance,'sampling':'included provisional/reviewed only; equal session weight; nonrepresentative footage allowed for exploratory analysis only','profile_metric':'cosine of mean signed CLIP margins and mean student scores centered at 0.5; not calibrated or comparable absolute scales','evaluation':'descriptive only; no relevance ground truth, student models may have trained on these games'},indent=2),encoding='utf-8')
    print(pd.DataFrame(coverage).to_string(index=False)); print('\nPairwise cosine similarities:'); print(pairs.round(3).to_string(index=False)); print('\nSaved',a.output,'; exploratory footage similarities only.')

if __name__=='__main__': main()
