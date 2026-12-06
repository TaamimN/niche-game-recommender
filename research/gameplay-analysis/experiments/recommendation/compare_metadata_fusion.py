"""Combine Xavier's TF-IDF with saved visual similarity matrices, no inference.
Run from gameplay_pipeline_v2. Full catalog retains metadata ranking slots;
only candidates with visual coverage can exchange slots. Experimental only.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

from config.workspace_paths import artifact
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

GAME_NAMES = {'nightreign':'ELDEN RING NIGHTREIGN','terraria':'Terraria',
 'hollow_knight':'Hollow Knight','stardew_valley':'Stardew Valley',
 'minecraft':'Minecraft','doom_eternal':'DOOM Eternal','portal_2':'Portal 2',
 'monster_hunter_world':'Monster Hunter: World','civilization_vi':'Sid Meier’s Civilization® VI'}

def split_tags(s):
    return [t.strip().lower() for t in str(s).split(',') if t.strip()]

def load_matrix(path):
    m = pd.read_csv(path, index_col=0)
    if m.index.has_duplicates or m.columns.has_duplicates or set(m.index)!=set(m.columns):
        raise ValueError(f'Invalid matrix: {path}')
    m = m.loc[m.index,m.index].astype(float)
    if not np.allclose(m, m.T, equal_nan=True) or np.any(np.abs(m.to_numpy()[np.isfinite(m)])>1.000001):
        raise ValueError(f'Invalid cosine matrix: {path}')
    return m

def rank_score(values):
    # Highest similarity -> 1, lowest -> 0; tied values get midranks.
    s = pd.Series(values, dtype=float)
    if len(s)<2: return np.full(len(s), .5)
    return ((s.rank(method='average')-1)/(len(s)-1)).to_numpy()

def rerank(base_order, covered, scores):
    # Keep the original metadata slots occupied by covered candidates.
    # Preserve metadata rank on fused-score ties.
    order = np.asarray(base_order).copy()
    positions = np.flatnonzero(np.isin(order,covered))
    if len(positions)!=len(covered): raise ValueError('Coverage/order mismatch')
    baseline_pos = {int(j):i for i,j in enumerate(order)}
    ordered = sorted(zip(covered,scores),key=lambda item:(-item[1],baseline_pos[int(item[0])]))
    order[positions] = [j for j,_ in ordered]
    return order

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--similarity-dir',type=Path,default=artifact('similarity_iteration_02','visual'))
    p.add_argument('--centering-dir',type=Path,default=artifact('centering_iteration_02','references'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--weights',nargs='+',type=float,default=[0,.25,.5,.75,1])
    p.add_argument('--top-k',type=int,default=20)
    p.add_argument('--query',nargs='+',help='Optional one or more visual game IDs as a single favorite set; defaults to separate single-game queries')
    p.add_argument('--mapping',type=Path,help='Optional CSV with game_id,steam_app_id; exact ID overrides name lookup')
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists; choose a fresh directory')
    if a.top_k<1 or not all(np.isfinite(w) and 0<=w<=1 for w in a.weights): p.error('Invalid weights/top-k')
    if len(set(a.weights))!=len(a.weights): p.error('Duplicate weights')
    c=pd.read_csv(a.catalog)
    if not {'steam_app_id','name','combined_features'} <= set(c): raise ValueError('Missing catalog columns')
    if c.steam_app_id.isna().any() or c.steam_app_id.duplicated().any(): raise ValueError('Catalog must have unique nonmissing Steam IDs')
    ids=c.steam_app_id.astype(int).to_numpy(); names=c.name.astype(str).to_numpy()
    keys=c.name.astype(str).str.strip().str.casefold()
    # Match current Xavier implementation exactly; do not silently repair compound tags.
    v=TfidfVectorizer(tokenizer=split_tags,token_pattern=None,lowercase=False).fit_transform(c.combined_features.astype(str))
    matrices={k:load_matrix(a.similarity_dir/f'{f}.csv') for k,f in [('raw_clip','raw_clip_cosine'),('logistic','student_label_cosine'),('zero_shot','clip_label_cosine')]}
    matrices['centered_clip']=load_matrix(a.centering_dir/'centered_clip_full_cosine.csv')
    games=list(matrices['raw_clip'].index)
    for k,m in matrices.items():
        if set(m.index)!=set(games): raise ValueError(f'{k}: game set differs; use matching experiment runs')
    # Verify the centered experiment used the same raw full-sample matrix.
    raw_check=load_matrix(a.centering_dir/'raw_clip_full_cosine.csv').loc[games,games]
    if not np.allclose(raw_check, matrices['raw_clip'].loc[games,games],atol=1e-6,equal_nan=True):
        raise ValueError('Raw matrices differ; run similarity and centering on identical annotations')
    explicit={}
    if a.mapping:
        mp=pd.read_csv(a.mapping)
        if mp.game_id.duplicated().any(): raise ValueError('Duplicate mapping')
        explicit=dict(zip(mp.game_id,mp.steam_app_id.astype(int)))
    matched={}; cov=[]
    for g in games:
        hits=np.flatnonzero(ids==explicit[g]) if g in explicit else np.flatnonzero(keys.eq(GAME_NAMES.get(g,g).casefold()))
        if len(hits)>1: raise ValueError(f'Ambiguous game {g}; provide explicit ID mapping')
        if g in explicit and len(hits)!=1: raise ValueError(f'Mapped ID missing: {g}')
        j=int(hits[0]) if len(hits)==1 else None
        if j is not None: matched[g]=j
        cov.append(dict(game_id=g,steam_app_id=ids[j] if j is not None else '',name=names[j] if j is not None else GAME_NAMES.get(g,g),metadata_available=j is not None))
    if len(set(matched.values()))!=len(matched): raise ValueError('Multiple visual games map to one Steam ID')
    if len(matched)<2: raise ValueError('Need at least two overlapping games')
    queries=[a.query] if a.query else [[g] for g in matched]
    overlap=[]; full=[]; summary=[]
    for q in queries:
        if len(set(q))!=len(q) or not all(g in matched for g in q): raise ValueError('Favorites must be unique matched games')
        qid='+'.join(q); qrows=[matched[g] for g in q]
        meta=np.asarray((v[qrows]@v.T).mean(axis=0)).ravel()
        baseline=np.array([j for j in np.argsort(-meta,kind='stable') if j not in qrows])
        base_rank={int(j):i+1 for i,j in enumerate(baseline)}
        for rank,j in enumerate(baseline[:a.top_k],1):
            full.append(dict(query=qid,method='metadata',visual_weight=0,rank=rank,steam_app_id=ids[j],name=names[j],metadata_score=meta[j],metadata_rank=base_rank[j],visual_available=j in matched.values()))
        for method in [*matrices,'centered_plus_logistic']:
            methods=['centered_clip','logistic'] if method=='centered_plus_logistic' else [method]
            # Each comparison uses the same liked games, and only complete visual pairs.
            eligible=[]; visual=[]
            for g,j in matched.items():
                if g in q: continue
                vals=[np.asarray(matrices[k].loc[q,g],dtype=float) for k in methods]
                if all(np.isfinite(z).all() for z in vals):
                    eligible.append((g,j)); visual.append([float(z.mean()) for z in vals])
            if not eligible: continue
            rows=[j for g,j in eligible]; scores=np.asarray(visual)
            mr=rank_score(meta[rows]); vr=np.mean(np.column_stack([rank_score(scores[:,k]) for k in range(scores.shape[1])]),axis=1)
            for w in a.weights:
                fused=(1-w)*mr+w*vr
                order=rerank(baseline,rows,fused)
                newrank={int(j):i+1 for i,j in enumerate(order)}
                for i,(g,j) in enumerate(eligible):
                    overlap.append(dict(query=qid,method=method,visual_weight=w,game_id=g,steam_app_id=ids[j],name=names[j],metadata_score=meta[j],visual_cosine=scores[i,0] if len(methods)==1 else np.nan,centered_cosine=scores[i,0] if len(methods)==2 else np.nan,logistic_cosine=scores[i,1] if len(methods)==2 else np.nan,metadata_rank_score=mr[i],visual_rank_score=vr[i],fusion_rank_score=fused[i],metadata_rank=base_rank[j],fused_catalog_rank=newrank[j]))
                for rank,j in enumerate(order[:a.top_k],1):
                    full.append(dict(query=qid,method=method,visual_weight=w,rank=rank,steam_app_id=ids[j],name=names[j],metadata_score=meta[j],metadata_rank=base_rank[j],visual_available=j in rows))
                summary.append(dict(query=qid,method=method,visual_weight=w,eligible_candidates=len(rows),moved_candidates=sum(newrank[j]!=base_rank[j] for j in rows),top_overlap_metadata=names[min(rows,key=base_rank.get)],top_overlap_fused=names[min(rows,key=newrank.get)],top_k_set_changes=len(set(baseline[:a.top_k])-set(order[:a.top_k]))))
    a.output.mkdir(parents=True)
    for name,records in [('coverage',cov),('overlap_rankings',overlap),('catalog_top_k',full),('summary',summary)]:
        pd.DataFrame(records).to_csv(a.output/(name+'.csv'),index=False)
    (a.output/'experiment.json').write_text(json.dumps(dict(catalog=str(a.catalog),catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),catalog_games=len(c),visual_games=games,overlap_games=list(matched),weights=a.weights,similarity_dir=str(a.similarity_dir),centering_dir=str(a.centering_dir),method='Xavier comma-token TF-IDF cosine baseline; rank scores normalized within visual-covered candidate set, weighted late fusion; preserve original catalog positions of covered candidates, stable metadata tie-break; no niche reranking',limits='Exploratory only. Coverage-limited slot reranking cannot promote a game past non-covered slots. Tiny overlap makes ranks coarse. No relevance labels. Saved supervised matrices may include training games; centered full-cohort reference is descriptive.'),indent=2),encoding='utf-8')
    print(pd.DataFrame(cov).to_string(index=False)); print('\nOverlap ranking summary (weight 0.5):'); s=pd.DataFrame(summary); print(s[np.isclose(s.visual_weight,.5)].to_string(index=False)); print('\nSaved',a.output)

if __name__=='__main__': main()
