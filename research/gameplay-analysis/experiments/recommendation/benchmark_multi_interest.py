"""Synthetic multi-interest recommendation benchmark; requires benchmark_metadata_baselines.py beside this script."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.recommendation.benchmark_metadata_baselines import FAMILIES, split_tags, norm, blocked, vectors

TRIPLES = [('shooter','farming','strategy'), ('metroidvania','farming','strategy'),
           ('shooter','crafting','puzzle'), ('strategy','platforming','survival'),
           ('shooter','metroidvania','farming'), ('puzzle','crafting','strategy')]
REPRESENTATIONS = ['combined_original_tfidf','tags_uniform','tags_sqrt_idf']
METHODS = ['mean','maximum','top_two_mean','round_robin','coverage_greedy']

def rank_scores(s, eligible, k, method):
    """s: favorites x catalog, normalized cosine; no hidden labels used."""
    eligible=np.asarray(eligible,dtype=bool)
    if s.shape[1]!=len(eligible) or eligible.sum()<k: raise ValueError('Too few candidates')
    avg=s.mean(axis=0); mx=s.max(axis=0)
    if method in ('mean','maximum','top_two_mean'):
        score={'mean':avg,'maximum':mx,'top_two_mean':np.sort(s,axis=0)[-2:].mean(axis=0)}[method]
        return np.argsort(-np.where(eligible,score,-np.inf),kind='stable')[:k]
    chosen=[]; avail=eligible.copy()
    if method=='round_robin':
        # Order favorites as supplied, interleave their best unused candidate.
        for step in range(k):
            j=int(np.argmax(np.where(avail,s[step%s.shape[0]],-np.inf)))
            chosen.append(j); avail[j]=False
    elif method=='coverage_greedy':
        # Facility-location coverage across favorites, plus relevance to strongest favorite.
        covered=np.zeros(s.shape[0]); weight=.5
        for step in range(k):
            gain=np.maximum(s-covered[:,None],0).mean(axis=0)
            score=weight*mx+(1-weight)*gain
            j=int(np.argmax(np.where(avail,score,-np.inf)))
            chosen.append(j); avail[j]=False; covered=np.maximum(covered,s[:,j])
    else: raise ValueError(method)
    return np.array(chosen,dtype=int)

def metrics(y, eligible, picks):
    # y is catalog x hidden interests, not passed to ranker.
    h=y[picks]; all_rel=y[eligible]; k=len(picks); union=h.any(axis=1)
    counts=h.sum(axis=0); totals=all_rel.sum(axis=0); d=1/np.log2(np.arange(2,k+2))
    ideal=d[:min(k,int(all_rel.any(axis=1).sum()))].sum()
    return dict(precision_at_k=float(union.mean()), ndcg_at_k=float(union@d/ideal),
                interest_coverage=float((counts>0).mean()), all_interests_hit=int((counts>0).all()),
                min_interest_hits=int(counts.min()), mean_interest_recall=float((counts/totals).mean()),
                interest_hits='|'.join(map(str,counts)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--k',type=int,default=5); p.add_argument('--profiles-per-triple',type=int,default=30)
    p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    if a.k<3 or a.profiles_per_triple<1: p.error('k >= 3 and profiles-per-triple >= 1 required')
    if a.output.exists(): p.error('Output exists; choose a new versioned directory')
    c=pd.read_csv(a.catalog); required={'steam_app_id','name','tags','combined_features'}
    if not required<=set(c): raise ValueError(f'Missing columns: {required-set(c)}')
    ids=pd.to_numeric(c.steam_app_id,errors='raise')
    if ids.isna().any() or (ids%1!=0).any() or ids.duplicated().any(): raise ValueError('Invalid Steam IDs')
    c.steam_app_id=ids.astype(int); c=c.sort_values('steam_app_id').reset_index(drop=True)
    ids=c.steam_app_id.to_numpy(); names=c.name.astype(str).to_numpy()
    tags=[split_tags(t) if pd.notna(t) else [] for t in c.tags]; combined=c.combined_features.astype(str).map(split_tags).tolist()
    tagged=np.array([bool(t) for t in tags]); tagsets=[{norm(t) for t in ts} for ts in tags]
    rng=np.random.default_rng(a.seed); profiles=[]; rows=[]; rankings=[]; status=[]; audit=[]; examples=[]
    a.output.mkdir(parents=True)
    for triple in TRIPLES:
        key='+'.join(triple)
        y=np.column_stack([[bool(set(FAMILIES[f][0])&t) for t in tagsets] for f in triple])
        pools=[np.flatnonzero((y.sum(axis=1)==1)&y[:,i]&tagged) for i in range(3)]
        eligible_triple=min(map(len,pools))>=5 and tagged.sum()>=a.k+5
        status.append(dict(triple=key,eligible=eligible_triple,exclusive_counts='|'.join(str(len(x)) for x in pools),positive_counts='|'.join(map(str,y.sum(axis=0)))))
        if not eligible_triple: continue
        # Five favorites, drawn from three distinct tag families (2,2,1); vary the singleton and ordering.
        queries=[]; seen=set(); attempts=0
        while len(queries)<a.profiles_per_triple and attempts<100*a.profiles_per_triple:
            attempts+=1; single=len(queries)%3
            q=np.concatenate([rng.choice(pool,size=1 if i==single else 2,replace=False) for i,pool in enumerate(pools)])
            canon=tuple(sorted(q))
            if canon in seen: continue
            seen.add(canon); rng.shuffle(q); idx=f'{key}:{len(queries):03d}'
            queries.append((idx,q)); profiles.append(dict(profile_id=idx,triple=key,favorite_ids='|'.join(map(str,ids[q])),favorites=' | '.join(names[q])))
        for rep in REPRESENTATIONS:
            docs=combined if rep.startswith('combined') else [sorted(set(t)) for t in tags]
            def hide(t): return any(blocked(t,*FAMILIES[f]) for f in triple)
            removed=sorted({t for doc in docs for t in doc if hide(t)})
            masked=[[t for t in doc if not hide(t)] for doc in docs]
            assert not any(hide(t) for doc in masked for t in doc)
            audit.extend(dict(triple=key,representation=rep,removed_token=t) for t in removed)
            x=vectors(masked,rep)
            for pid,q in queries:
                s=(x[q]@x.T).toarray(); avail=tagged.copy(); avail[q]=False
                for method in METHODS:
                    picks=rank_scores(s,avail,a.k,method)
                    assert len(set(picks))==a.k and avail[picks].all()
                    result=metrics(y,avail,picks)
                    rows.append(dict(profile_id=pid,triple=key,representation=rep,method=method,**result))
                    for rank,j in enumerate(picks,1):
                        rankings.append(dict(profile_id=pid,representation=rep,method=method,rank=rank,steam_app_id=ids[j],name=names[j],matched_interests='|'.join(f for f,b in zip(triple,y[j]) if b),mean_similarity=s[:,j].mean(),max_similarity=s[:,j].max()))
        print(f'{key}: {len(queries)} profiles',flush=True)
    for name,data in [('profiles',profiles),('triple_coverage',status),('mask_audit',audit),('metrics_by_profile',rows),('rankings',rankings)]:
        pd.DataFrame(data).to_csv(a.output/(name+'.csv'),index=False)
    # Descriptive unmasked real-game example with known catalog IDs; not scored.
    example_ids=[379720,413150,289070,620,367520]
    q=np.flatnonzero(np.isin(ids,example_ids))
    if len(q)==len(example_ids):
        q=np.array([np.flatnonzero(ids==i)[0] for i in example_ids]); avail=np.ones(len(c),bool); avail[q]=False
        for rep in REPRESENTATIONS:
            x=vectors(combined if rep.startswith('combined') else [sorted(set(t)) for t in tags],rep); s=(x[q]@x.T).toarray()
            for method in METHODS:
                for rank,j in enumerate(rank_scores(s,avail,a.k,method),1):
                    examples.append(dict(representation=rep,method=method,rank=rank,steam_app_id=ids[j],name=names[j],best_matching_favorite=names[q[s[:,j].argmax()]],max_similarity=s[:,j].max(),mean_similarity=s[:,j].mean()))
    pd.DataFrame(examples).to_csv(a.output/'unmasked_example.csv',index=False)
    config=dict(catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),k=a.k,seed=a.seed,profiles_per_triple=a.profiles_per_triple,triples=TRIPLES,representations=REPRESENTATIONS,methods=METHODS,coverage_weight=.5,masking='All three target families masked globally before vector fitting. Known tags only used to sample synthetic profiles and score rankings.',limitations='Synthetic OR-relevance, not observed preferences. Same catalog used for unsupervised IDF and gallery. Correlated labels remain. Profile games repeat, so trials are not independent. No niche rerank, dislikes or gameplay data. Round robin depends on favorite order; fixed seeded permutation shared across methods.')
    (a.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    if not rows: print('No eligible triples; see triple_coverage.csv'); return
    df=pd.DataFrame(rows); cols=['precision_at_k','ndcg_at_k','interest_coverage','all_interests_hit','min_interest_hits','mean_interest_recall']
    by=df.groupby(['triple','representation','method'])[cols].mean().reset_index(); by.to_csv(a.output/'metrics_by_triple.csv',index=False)
    summary=by.groupby(['representation','method'])[cols].mean().reset_index(); summary.to_csv(a.output/'summary.csv',index=False)
    base=df[df.method=='mean'].set_index(['profile_id','representation'])[cols]
    paired=df.join(base,on=['profile_id','representation'],rsuffix='_mean')
    for col in cols: paired[col+'_delta']=paired[col]-paired[col+'_mean']
    paired.groupby(['triple','representation','method'])[[col+'_delta' for col in cols]].mean().reset_index().to_csv(a.output/'paired_deltas.csv',index=False)
    print(summary.to_string(index=False)); print('Synthetic proxy only; no real-user preferences measured.')
if __name__=='__main__': main()
