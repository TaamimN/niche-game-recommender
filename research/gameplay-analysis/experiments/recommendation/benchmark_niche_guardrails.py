"""Evaluate relevance safeguards with Alex's age-adjusted niche percentiles.
Reuse the existing masked profiles; exploratory, not an independent test.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.recommendation.benchmark_metadata_baselines import FAMILIES, split_tags, norm, blocked, vectors
from experiments.recommendation.benchmark_multi_interest import metrics
from experiments.recommendation.benchmark_niche_calibration import read_catalog
from experiments.recommendation.benchmark_niche_ranking import rank

CONFIGS=[('weighted',0.,0.),('weighted',.15,0.),('weighted',.35,0.),
         ('diversified',0.,0.),('diversified',.15,0.),('diversified',.35,0.),
         ('relative_floor',.15,.6),('relative_floor',.35,.6),('relative_floor',.35,.8),
         ('per_favorite_top',.15,20),('per_favorite_top',.35,20),('per_favorite_top',.35,10)]
REPS=['combined_original_tfidf','tags_uniform','tags_sqrt_idf']
TARGETS=[0.,.5,1.]

def distinct_top(scores,eligible,ids,keys,n):
    js=np.flatnonzero(eligible); js=js[np.lexsort((ids[js],-scores[js]))]
    out=[]; seen=set()
    for j in js:
        if keys[j] not in seen:
            out.append(j); seen.add(keys[j])
            if len(out)==n: break
    return np.array(out,dtype=int)

def guarded_rank(s,eligible,ids,keys,niche,target,k,mode,w,param):
    allowed=eligible.copy(); relaxed=False
    if mode=='relative_floor':
        # Candidate must be at least a fraction of the best eligible match to ANY favorite.
        best=s[:,eligible].max(axis=1); active=best>0
        allowed=eligible & (np.any(s[active]>=param*best[active,None],axis=0) if active.any() else False)
    elif mode=='per_favorite_top':
        allowed=np.zeros(len(ids),dtype=bool)
        for sim in s:
            if sim[eligible].max()>0:
                allowed[distinct_top(sim,eligible & (sim>0),ids,keys,int(param))]=True
    if len(set(keys[allowed]))<k:
        # Relax only as needed to produce k distinct titles. Log every such event.
        relaxed=True
        seen=set(keys[allowed]); mx=s.max(axis=0)
        for j in distinct_top(mx,eligible & ~np.isin(keys,list(seen)),ids,keys,k-len(seen)):
            allowed[j]=True
    picks=rank(s,allowed,ids,keys,niche,target,k,w,'weighted' if mode=='weighted' else 'diversified')
    return picks, int(allowed.sum()), relaxed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('catalog','profiles','output'): p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--k',type=int,default=5); a=p.parse_args()
    if a.output.exists(): p.error('Output exists; use a new versioned directory')
    if not 1<=a.k<=20: p.error('k must be 1..20')
    c=read_catalog(a.catalog); ids=c.steam_app_id.to_numpy(); names=c.name.astype(str).str.strip().to_numpy(); keys=np.array([n.casefold() for n in names]); lookup={i:j for j,i in enumerate(ids)}
    niche=c.niche_score.to_numpy(); reviews=c.review_count.to_numpy(); tags=[split_tags(t) if pd.notna(t) else [] for t in c.tags]; combined=c.combined_features.astype(str).map(split_tags).tolist(); tagged=np.array([bool(t) for t in tags]); tagsets=[{norm(t) for t in ts} for ts in tags]
    profiles=pd.read_csv(a.profiles,dtype=str); assert not profiles.empty and not profiles.profile_id.duplicated().any()
    rows=[]; examples=[]; audit=[]
    def run(s,avail,rep,pid,triple,y=None):
        if len(set(keys[avail]))<a.k: raise ValueError('Too few distinct titles')
        for target in TARGETS:
            for mode,w,param in CONFIGS:
                picks,n_allowed,relaxed=guarded_rank(s,avail,ids,keys,niche,target,a.k,mode,w,param)
                assert len(set(keys[picks]))==a.k and avail[picks].all()
                common=dict(profile_id=pid,triple=triple,representation=rep,method=mode,niche_weight=w,guardrail=param,target=target)
                if y is None:
                    for i,j in enumerate(picks,1): examples.append(dict(**common,rank=i,steam_app_id=ids[j],name=names[j],niche_score=niche[j],review_count=reviews[j],max_similarity=s[:,j].max(),relaxed=relaxed))
                else:
                    rows.append(dict(**common,**metrics(y,avail,picks),target_error=float(np.abs(niche[picks]-target).mean()),median_reviews=float(np.median(reviews[picks])),mean_max_similarity=float(s[:,picks].max(axis=0).mean()),min_max_similarity=float(s[:,picks].max(axis=0).min()),eligible_before_pool=n_allowed,relaxed=int(relaxed)))
    for triple,group in profiles.groupby('triple',sort=True):
        fs=triple.split('+'); y=np.column_stack([[bool(set(FAMILIES[f][0])&t) for t in tagsets] for f in fs]); hide=lambda t:any(blocked(t,*FAMILIES[f]) for f in fs)
        for rep in REPS:
            docs=combined if rep.startswith('combined') else [sorted(set(t)) for t in tags]
            masked=[[t for t in d if not hide(t)] for d in docs]; assert not any(hide(t) for d in masked for t in d)
            audit.extend(dict(triple=triple,representation=rep,removed_token=t) for t in sorted({t for d in docs for t in d if hide(t)}))
            x=vectors(masked,rep)
            for profile in group.itertuples():
                q=np.array([lookup[int(i)] for i in profile.favorite_ids.split('|')]); avail=tagged&~np.isin(keys,keys[q]); s=np.clip((x[q]@x.T).toarray(),0,1)
                if (y[avail].sum(axis=0)==0).any(): raise ValueError('No eligible positives')
                run(s,avail,rep,profile.profile_id,triple,y)
        print(f'{triple}: {len(group)} profiles',flush=True)
    ex=[379720,413150,289070,620,367520]
    if all(i in lookup for i in ex):
        q=np.array([lookup[i] for i in ex]); avail=~np.isin(keys,keys[q])
        for rep in REPS:
            x=vectors(combined if rep.startswith('combined') else [sorted(set(t)) for t in tags],rep)
            run(np.clip((x[q]@x.T).toarray(),0,1),avail,rep,'example','unmasked')
    df=pd.DataFrame(rows); group=['representation','method','niche_weight','guardrail','target']; cols=['precision_at_k','ndcg_at_k','interest_coverage','all_interests_hit','target_error','median_reviews','mean_max_similarity','min_max_similarity','eligible_before_pool','relaxed']
    by=df.groupby(['triple']+group)[cols].mean().reset_index(); summary=by.groupby(group)[cols].mean().reset_index()
    a.output.mkdir(parents=True)
    for name,obj in [('summary',summary),('metrics_by_triple',by),('metrics_by_profile',df),('unmasked_examples',pd.DataFrame(examples)),('mask_audit',pd.DataFrame(audit))]: obj.to_csv(a.output/(name+'.csv'),index=False)
    cfg=dict(catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),profiles_sha256=hashlib.sha256(a.profiles.read_bytes()).hexdigest(),n_games=len(c),n_profiles=len(profiles),k=a.k,targets=TARGETS,configs=CONFIGS,representations=REPS,limitations='Same exploratory synthetic profiles; no user ratings, no independent test. Relative floors and per-favorite top lists constrain cosine similarity, not actual relevance. Zero-similarity favorites omitted from guardrails; insufficient candidate sets expanded and counted. Uses Alex exported percentiles; no release dates.')
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(f'{len(df):,} evaluations'); print(summary[(summary.representation=='tags_sqrt_idf')&(summary.target==1.)].to_string(index=False))
if __name__=='__main__': main()
