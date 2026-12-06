"""Withheld Steam tag-family recovery and related-game retrieval.
Run from gameplay_pipeline_v2. No CLIP inference, training, or manual ratings.
Uses tags only (not combined_features) to prevent duplicate-field leakage.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, average_precision_score

# (target tag aliases, additional masking substrings). Targets are catalog
# assignments, not verified gameplay facts. Broad masks are conservative.
FAMILIES = {
    'first_person': (['first person'], ['fps','first person','firstperson']),
    'third_person': (['third person'], ['third person','thirdperson','over the shoulder']),
    'side_scroller': (['side scroller','side scrolling'], ['side scroll','sidescroll','2d platformer']),
    'two_dimensional': (['2d'], ['2d','side scroll','sidescroll','pixel graphics','pixel art']),
    'pixel_graphics': (['pixel graphics','pixel art'], ['pixel','8 bit','16 bit']),
    'crafting': (['crafting','open world survival craft'], ['craft']),
    'building': (['building','base building','city builder'], ['build','construction']),
    'farming': (['farming sim','agriculture','farming'], ['farm','agricultur']),
    'survival': (['survival','open world survival craft','survival horror'], ['surviv']),
    'exploration': (['exploration'], ['explor']),
    'platforming': (['platformer','2d platformer','3d platformer','puzzle platformer','precision platformer'], ['platform']),
    'metroidvania': (['metroidvania'], ['metroidvania','metroid','castlevania']),
    'shooter': (['shooter','fps','third person shooter','top down shooter','twin stick shooter','shoot em up'], ['shoot','fps','bullet hell','gun']),
    'strategy': (['strategy','turn based strategy','real time strategy','grand strategy','4x'], ['strateg','4x','rts','tactical']),
    'puzzle': (['puzzle','puzzle platformer'], ['puzzle']),
}
MATRICES = {'raw':'raw_clip_cosine.csv','centered':'centered_clip_cosine.csv',
            'zero_shot':'zero_shot_cosine.csv','logistic':'logistic_cosine.csv'}
METHODS = ['metadata_masked','raw_only','centered_only','zero_shot_only','logistic_only',
           'metadata_raw','metadata_centered','metadata_zero_shot','metadata_logistic',
           'metadata_centered_logistic','metadata_unmasked_diagnostic']

def norm(s):
    s=unicodedata.normalize('NFKC',str(s)).casefold()
    return ' '.join(re.sub(r'[^\w]+',' ',s).split())

def tokens(s):
    return sorted({norm(t) for t in str(s).split(',') if norm(t)}) if pd.notna(s) else []

def mask_token(t, aliases, extra):
    return t in aliases or any(x in t for x in extra)

def identity(x): return x

def cosine_tags(docs, indices, weighting="tfidf"):
    # Fit on entire masked catalog, not just the covered subset.
    if not any(docs): return np.zeros((len(indices),len(indices)))
    v=TfidfVectorizer(analyzer=identity,lowercase=False,use_idf=(weighting=="tfidf"),binary=True).fit_transform(docs)
    x=v[indices]; return (x@x.T).toarray()

def rankscore(x):
    return (pd.Series(x).rank(method='average').to_numpy()-1)/(len(x)-1) if len(x)>1 else np.full(len(x),.5)

def load_matrix(path,games):
    m=pd.read_csv(path,index_col=0)
    if m.index.has_duplicates or m.columns.has_duplicates or set(m.index)!=set(m.columns) or not set(games)<=set(m.index):
        raise ValueError(f'Bad or missing game IDs: {path}')
    x=m.loc[games,games].to_numpy(float)
    if not np.isfinite(x).all() or not np.allclose(x,x.T,atol=1e-6) or np.max(np.abs(x))>1.000001:
        raise ValueError(f'Invalid cosine matrix: {path}')
    return x

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def retrieval(y,k):
    top=y[:k]; hits=int(top.sum()); discount=np.log2(np.arange(2,k+2)); total=int(y.sum())
    ideal=np.zeros(k); ideal[:min(k,total)]=1
    return hits/k,hits/total,float((top/discount).sum()/(ideal/discount).sum()),int(np.flatnonzero(y)[0])+1

def summarize(df, keys, metrics):
    return df.groupby(keys,dropna=False).agg(n=('method','size'),**{m:(m,'mean') for m in metrics}).reset_index()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--batch-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--k',type=int,default=3)
    p.add_argument('--min-class',type=int,default=2)
    p.add_argument('--visual-weight',type=float,default=.5)
    p.add_argument('--metadata-weighting',choices=['uniform','tfidf'],default='uniform',help='Uniform binary tags or original benchmark TF-IDF.')
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists: choose a new versioned directory.')
    if a.k<1 or a.min_class<2 or not 0<=a.visual_weight<=1: p.error('Invalid k/min-class/weight')
    c=pd.read_csv(a.catalog); v=pd.read_csv(a.batch_dir/'steam_visual_profiles.csv')
    for d,cols in [(c,['steam_app_id','name','tags']),(v,['steam_app_id','game_id','steam_name','trained_on_game'])]:
        if not set(cols)<=set(d): raise ValueError(f'Missing required columns: {cols}')
        if d.steam_app_id.isna().any() or d.steam_app_id.duplicated().any(): raise ValueError('Invalid Steam IDs')
        ids=pd.to_numeric(d.steam_app_id,errors='raise')
        if not (ids==ids.astype(int)).all(): raise ValueError('Noninteger Steam ID')
        d['steam_app_id']=ids.astype(int)
    if v.game_id.isna().any() or v.game_id.duplicated().any(): raise ValueError('Invalid game IDs')
    # Empty tag fields are unknown, not negative. Exclude consistently across methods.
    c['tag_tokens']=c.tags.map(tokens); c=c.set_index('steam_app_id',drop=False)
    if not set(v.steam_app_id)<=set(c.index): raise ValueError('Visual ID missing from catalog')
    v=v.sort_values('steam_app_id').reset_index(drop=True)
    if c.loc[v.steam_app_id,'name'].astype(str).tolist()!=v.steam_name.astype(str).tolist(): raise ValueError('Steam names mismatch; check catalog snapshot')
    coverage=v[['game_id','steam_app_id','steam_name','trained_on_game']].copy()
    coverage['tag_count']=[len(c.at[i,'tag_tokens']) for i in v.steam_app_id]
    coverage['eligible']=coverage.tag_count>0
    v=v.loc[coverage.eligible].reset_index(drop=True)
    ids=v.steam_app_id.tolist(); games=v.game_id.tolist(); n=len(v)
    a.output.mkdir(parents=True); coverage.to_csv(a.output/'coverage.csv',index=False)
    sources=[a.catalog,a.batch_dir/'steam_visual_profiles.csv',a.batch_dir/'batch_config.json',*(a.batch_dir/f for f in MATRICES.values())]
    cfg=dict(k=a.k,min_class=a.min_class,visual_weight=a.visual_weight,n_games=n,methods=METHODS,families=FAMILIES,
        source_sha256={str(x):sha(x) for x in sources},metadata_weighting=a.metadata_weighting,metadata=f'tags only; binary unique normalized tag tokens; {a.metadata_weighting} weighting fit on entire catalog after globally masking each target family and related aliases; no combined_features or title input',
        evaluation='Covered-catalog candidates only; exclude self; fixed rank fusion; retrieval for queries with target tag and both relevant and non-relevant candidates; tag recovery by fraction of top-k neighbors carrying target tag; no fitting on query tag',
        limitations='Nonassigned Steam tag is a proxy negative, not verified absence. Correlated tags remain intentionally. Visual models can have trained on development games; report query subsets separately. No human preferences, no niche rerank. Results are descriptive, not independent replicates.')
    (a.output/'experiment.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    docs=c.tag_tokens.tolist(); idx=c.index.get_indexer(ids)
    status=[]; truth_rows=[]; votes=[]; retrieval_rows=[]; ranking_rows=[]; mask_rows=[]
    # A small initial batch is useful as a dry run but cannot support the benchmark.
    if n<max(a.k+2,2*a.min_class,3):
        print(f'Only {n} mapped games with tags. Need >= {max(a.k+2,2*a.min_class,3)} for this configuration. Coverage and config saved; process more games.')
        return
    full=cosine_tags(docs,idx,a.metadata_weighting); ms={key:load_matrix(a.batch_dir/f,games) for key,f in MATRICES.items()}
    for family,(aliases,extra) in FAMILIES.items():
        aliases=set(aliases); masked=[[t for t in d if not mask_token(t,aliases,extra)] for d in docs]
        y=np.array([int(bool(aliases.intersection(docs[j]))) for j in idx]); pos=int(y.sum()); neg=n-pos
        removed=sorted({t for d in docs for t in d if mask_token(t,aliases,extra)})
        for t in removed: mask_rows.append(dict(family=family,removed_token=t,target_alias=t in aliases))
        assert not any(mask_token(t,aliases,extra) for d in masked for t in d)
        for i,g in enumerate(games):
            truth_rows.append(dict(family=family,game_id=g,steam_app_id=ids[i],assigned=int(y[i]),tags_before=len(docs[idx[i]]),tags_after=len(masked[idx[i]]),trained_on_game=v.at[i,'trained_on_game']))
        status.append(dict(family=family,positive=pos,negative=neg,eligible=pos>=a.min_class and neg>=a.min_class,removed_tokens=len(removed)))
        if min(pos,neg)<a.min_class: continue
        meta=cosine_tags(masked,idx,a.metadata_weighting); w=a.visual_weight
        for i,g in enumerate(games):
            js=np.array([j for j in range(n) if j!=i]); mr=rankscore(meta[i,js]); vr={key:rankscore(m[i,js]) for key,m in ms.items()}
            scores={'metadata_masked':mr,'metadata_unmasked_diagnostic':rankscore(full[i,js]),**{key+'_only':val for key,val in vr.items()},**{'metadata_'+key:(1-w)*mr+w*val for key,val in vr.items()},'metadata_centered_logistic':(1-w)*mr+w*(vr['centered']+vr['logistic'])/2}
            common=dict(family=family,query_game=g,query_steam_app_id=ids[i],trained_on_game=v.at[i,'trained_on_game'])
            for method,ss in scores.items():
                # Visual-only must not use metadata as tie-break. Fused methods use masked metadata.
                tie=meta[i,js] if method.startswith('metadata') and method!='metadata_unmasked_diagnostic' else np.zeros(len(js))
                order=sorted(range(len(js)),key=lambda z:(-ss[z],-tie[z],ids[js[z]])); ranked=js[order]; labels=y[ranked]
                votes.append(dict(**common,method=method,assigned=int(y[i]),tag_score=float(labels[:a.k].mean())))
                if y[i]==1 and 0<labels.sum()<len(labels):
                    precision,recall,ndcg,first=retrieval(labels,a.k)
                    retrieval_rows.append(dict(**common,method=method,relevant_candidates=int(labels.sum()),precision=precision,recall=recall,ndcg=ndcg,first_relevant_rank=first))
                    for rank,j in enumerate(ranked,1): ranking_rows.append(dict(**common,method=method,rank=rank,candidate_game=games[j],candidate_steam_app_id=ids[j],shared_tag=int(y[j])))
    pd.DataFrame(status).to_csv(a.output/'family_coverage.csv',index=False)
    pd.DataFrame(mask_rows).to_csv(a.output/'mask_audit.csv',index=False)
    pd.DataFrame(truth_rows).to_csv(a.output/'tag_assignments.csv',index=False)
    if not votes:
        print('No tag family has enough positive and negative covered games. See family_coverage.csv; collect more games.')
        return
    votes=pd.DataFrame(votes); rr=pd.DataFrame(retrieval_rows)
    votes.to_csv(a.output/'tag_predictions.csv',index=False); rr.to_csv(a.output/'retrieval_by_query.csv',index=False); pd.DataFrame(ranking_rows).to_csv(a.output/'retrieval_rankings.csv',index=False)
    recover=[]
    for (family,method),g in votes.groupby(['family','method']):
        recover.append(dict(family=family,method=method,n_games=len(g),positive=int(g.assigned.sum()),auc=roc_auc_score(g.assigned,g.tag_score),average_precision=average_precision_score(g.assigned,g.tag_score)))
    recover=pd.DataFrame(recover); recover.to_csv(a.output/'tag_recovery_by_family.csv',index=False)
    rs=summarize(recover,['method'],['auc','average_precision']); rs.to_csv(a.output/'tag_recovery_summary.csv',index=False)
    # Macro over tag families, not letting a very common family dominate.
    metrics=['precision','recall','ndcg','first_relevant_rank']
    byfam=summarize(rr,['family','method'],metrics); byfam.to_csv(a.output/'retrieval_by_family.csv',index=False)
    sm=summarize(byfam,['method'],metrics); sm.to_csv(a.output/'retrieval_summary.csv',index=False)
    # Query-status split is descriptive: neighbors can still be development games.
    summarize(rr,['trained_on_game','method'],metrics).to_csv(a.output/'retrieval_by_training_status.csv',index=False)
    print(f'{n} covered games; {len(recover.family.unique())} eligible families; k={a.k}')
    print('\nTag recovery (macro by family):\n',rs.to_string(index=False))
    print('\nRelated-game retrieval (macro by family):\n',sm.to_string(index=False))
    print('Unmasked metadata is a leakage-positive diagnostic, not a fair competing model.')

if __name__=='__main__': main()
