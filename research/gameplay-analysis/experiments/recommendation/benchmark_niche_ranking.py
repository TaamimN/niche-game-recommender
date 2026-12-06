"""Niche/relevance tradeoff on frozen synthetic profiles. Requires the two earlier benchmark scripts."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.recommendation.benchmark_metadata_baselines import FAMILIES, split_tags, norm, blocked, vectors
from experiments.recommendation.benchmark_multi_interest import metrics, REPRESENTATIONS

WEIGHTS=(0,.15,.35,.50,.75)
TARGETS=(0.,.5,1.)

def rank(s, eligible, ids, names, niche, target, k, weight, mode, pool_size=200):
    mean=s.mean(axis=0); mx=s.max(axis=0)
    rel=mean if mode!='diversified' else mx
    # Original upstream scores rounded to four decimals; fixed ID tie break for reproducibility.
    pool=np.flatnonzero(eligible)
    pool=pool[np.lexsort((ids[pool],-rel[pool]))][:pool_size]
    if mode=='constrained':
        # Keep the first 20 distinct titles by relevance, then rerank by niche match.
        unique=[]; seen=set()
        for j in pool:
            if names[j] not in seen: unique.append(j); seen.add(names[j])
            if len(unique)==20: break
        pool=np.array(unique,dtype=int)
    match=1-np.abs(niche-target); chosen=[]; seen=set(); covered=np.zeros(s.shape[0])
    while len(chosen)<k:
        avail=np.array([j for j in pool if names[j] not in seen],dtype=int)
        if not len(avail): raise ValueError('Not enough distinct eligible titles')
        if mode=='diversified':
            gain=np.maximum(s-covered[:,None],0).mean(axis=0)
            relevance=.5*mx+.5*gain
        else: relevance=np.round(mean,4)
        score=np.round((1-weight)*relevance+weight*match,6)
        j=int(avail[np.lexsort((ids[avail],-relevance[avail],-score[avail]))[0]])
        chosen.append(j); seen.add(names[j]); covered=np.maximum(covered,s[:,j])
    return np.array(chosen)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True); p.add_argument('--profiles',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--k',type=int,default=5); a=p.parse_args()
    if a.output.exists(): p.error('Output exists: use a new versioned directory')
    if not 1<=a.k<=20: p.error('k must be 1..20')
    c=pd.read_csv(a.catalog); required={'steam_app_id','name','tags','combined_features','niche_score','review_count'}
    if not required<=set(c): raise ValueError(f'Missing catalog columns: {required-set(c)}')
    ids=pd.to_numeric(c.steam_app_id,errors='raise'); assert ids.notna().all() and (ids%1==0).all() and not ids.duplicated().any()
    c.steam_app_id=ids.astype(int); c=c.sort_values('steam_app_id').reset_index(drop=True)
    ids=c.steam_app_id.to_numpy(); names=c.name.astype(str).str.strip().to_numpy(); keys=np.array([n.casefold() for n in names]); lookup={i:j for j,i in enumerate(ids)}
    niche=pd.to_numeric(c.niche_score,errors='raise').to_numpy(); reviews=pd.to_numeric(c.review_count,errors='raise').to_numpy()
    if not (np.isfinite(niche).all() and ((niche>=0)&(niche<=1)).all() and np.isfinite(reviews).all() and (reviews>=0).all()): raise ValueError('Invalid niche/review values')
    tags=[split_tags(t) if pd.notna(t) else [] for t in c.tags]; combined=c.combined_features.astype(str).map(split_tags).tolist(); tagged=np.array([bool(t) for t in tags]); tagsets=[{norm(t) for t in ts} for ts in tags]
    profiles=pd.read_csv(a.profiles,dtype=str); assert not profiles.profile_id.duplicated().any()
    rows=[]; examples=[]; audit=[]
    configs=[('weighted',w) for w in WEIGHTS]+[('constrained',.35),('constrained',.50),('diversified',0.),('diversified',.35)]
    def run(s,q,avail,rep,pid,triple,y=None,example=False):
        for target in TARGETS:
            for mode,w in configs:
                picks=rank(s,avail,ids,keys,niche,target,a.k,w,mode)
                assert len(set(keys[picks]))==a.k and avail[picks].all()
                common=dict(profile_id=pid,triple=triple,representation=rep,method=mode,niche_weight=w,target=target)
                if example:
                    for i,j in enumerate(picks,1): examples.append(dict(**common,rank=i,steam_app_id=ids[j],name=names[j],niche_score=niche[j],review_count=reviews[j],mean_similarity=s[:,j].mean(),max_similarity=s[:,j].max()))
                else:
                    rows.append(dict(**common,**metrics(y,avail,picks),mean_niche=float(niche[picks].mean()),mean_target_error=float(np.abs(niche[picks]-target).mean()),mean_log_reviews=float(np.log1p(reviews[picks]).mean()),median_reviews=float(np.median(reviews[picks])),mean_similarity=float(s[:,picks].mean()),mean_max_similarity=float(s[:,picks].max(axis=0).mean())))
    for triple, group in profiles.groupby('triple',sort=True):
        fs=triple.split('+'); y=np.column_stack([[bool(set(FAMILIES[f][0])&t) for t in tagsets] for f in fs]); hide=lambda t:any(blocked(t,*FAMILIES[f]) for f in fs)
        for rep in REPRESENTATIONS:
            docs=combined if rep.startswith('combined') else [sorted(set(t)) for t in tags]
            masked=[[t for t in d if not hide(t)] for d in docs]; assert not any(hide(t) for d in masked for t in d)
            audit.extend(dict(triple=triple,representation=rep,removed_token=t) for t in sorted({t for d in docs for t in d if hide(t)}))
            x=vectors(masked,rep)
            for p1 in group.itertuples():
                q=np.array([lookup[int(i)] for i in p1.favorite_ids.split('|')]); avail=tagged&~np.isin(keys,keys[q]); s=np.clip((x[q]@x.T).toarray(),0,1)
                if (y[avail].sum(axis=0)==0).any(): raise ValueError('No eligible positive candidates')
                run(s,q,avail,rep,p1.profile_id,triple,y)
        print(f'{triple}: {len(group)} profiles',flush=True)
    example_ids=[379720,413150,289070,620,367520]
    if all(i in lookup for i in example_ids):
        q=np.array([lookup[i] for i in example_ids]); avail=~np.isin(keys,keys[q]);
        for rep in REPRESENTATIONS:
            x=vectors(combined if rep.startswith('combined') else [sorted(set(t)) for t in tags],rep)
            run(np.clip((x[q]@x.T).toarray(),0,1),q,avail,rep,'example','unmasked',example=True)
    a.output.mkdir(parents=True); df=pd.DataFrame(rows); df.to_csv(a.output/'metrics_by_profile.csv',index=False); pd.DataFrame(examples).to_csv(a.output/'unmasked_examples.csv',index=False); pd.DataFrame(audit).to_csv(a.output/'mask_audit.csv',index=False)
    group=['representation','method','niche_weight','target']; cols=['precision_at_k','ndcg_at_k','interest_coverage','all_interests_hit','min_interest_hits','mean_interest_recall','mean_niche','mean_target_error','mean_log_reviews','median_reviews','mean_similarity','mean_max_similarity']
    by=df.groupby(['triple']+group)[cols].mean().reset_index(); by.to_csv(a.output/'metrics_by_triple.csv',index=False); summary=by.groupby(group)[cols].mean().reset_index(); summary.to_csv(a.output/'summary.csv',index=False)
    base=df[(df.method=='weighted')&(df.niche_weight==0)].set_index(['profile_id','representation','target'])[cols]; paired=df.join(base,on=['profile_id','representation','target'],rsuffix='_base')
    for col in cols: paired[col+'_delta']=paired[col]-paired[col+'_base']
    paired.groupby(group)[[col+'_delta' for col in cols]].mean().reset_index().to_csv(a.output/'paired_deltas.csv',index=False)
    cfg=dict(catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),profiles_sha256=hashlib.sha256(a.profiles.read_bytes()).hexdigest(),k=a.k,targets=TARGETS,configs=configs,representations=REPRESENTATIONS,candidate_pool=200,constrained_pool_unique_titles=20,limitations='Synthetic hidden-tag relevance; review counts and niche score are catalog proxies, not actual exposure. Excludes favorite titles, no dislikes, fixed ID tie break differs from upstream numpy argsort. Weighted mode reproduces backend formula, not full API. Diversified mode uses max-sim candidate pool and greedy marginal coverage. Macro by interest triple; no independent human evaluation.')
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8'); print(summary[summary.representation=='combined_original_tfidf'].to_string(index=False))
if __name__=='__main__': main()
