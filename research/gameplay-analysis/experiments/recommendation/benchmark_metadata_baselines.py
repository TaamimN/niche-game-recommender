"""Compare metadata representations on globally withheld Steam tag families.
Run from gameplay_pipeline_v2. No gameplay footage or relevance ratings required.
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
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score, average_precision_score

# Same target definitions as benchmark_missing_metadata.py (version 01).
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
METHODS = ['combined_original_tfidf','combined_unique_tfidf','combined_restored_tfidf',
           'tags_tfidf','tags_sqrt_idf','tags_uniform']
EXAMPLES = [105600,367520,413150,620,379720,782330,582010,289070]

def split_tags(s):
    # Exact Xavier tokenization, including repeated tokens.
    return [t.strip().lower() for t in str(s).split(',') if t.strip()]

def norm(s):
    return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',s).casefold()).split())

def identity(x): return x

def blocked(t, aliases, extra):
    t = norm(t)
    return t in aliases or any(x in t for x in extra)

def variants(combined,tags):
    # Restored retains malformed tokens, but adds every exact standalone tag.
    # This is conservative restoration, not a full reconstruction of lost separators.
    return {'combined_original_tfidf':combined,
            'combined_unique_tfidf':[sorted(set(d)) for d in combined],
            'combined_restored_tfidf':[sorted(set(c)|set(t)) for c,t in zip(combined,tags)],
            'tags_tfidf':[sorted(set(d)) for d in tags],
            'tags_sqrt_idf':[sorted(set(d)) for d in tags],
            'tags_uniform':[sorted(set(d)) for d in tags]}

def vectors(docs, method):
    if not any(docs):
        from scipy.sparse import csr_matrix
        return csr_matrix((len(docs),1),dtype=float)
    if method not in ('tags_sqrt_idf','tags_uniform'):
        return TfidfVectorizer(analyzer=identity,lowercase=False).fit_transform(docs)
    x=CountVectorizer(analyzer=identity,lowercase=False,binary=True).fit_transform(docs).astype(float)
    if method=='tags_sqrt_idf':
        df=np.asarray((x>0).sum(axis=0)).ravel()
        x=x.multiply(np.sqrt(1+np.log((1+x.shape[0])/(1+df)))).tocsr()
    return normalize(x,norm='l2')

def write(df,path): pd.DataFrame(df).to_csv(path,index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--k',type=int,default=5)
    p.add_argument('--min-class',type=int,default=10)
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists: choose a new versioned directory')
    if a.k<1 or a.min_class<2: p.error('Invalid k or min-class')
    c=pd.read_csv(a.catalog)
    if not {'steam_app_id','name','tags','combined_features'}<=set(c): raise ValueError('Missing catalog columns')
    ids=pd.to_numeric(c.steam_app_id,errors='raise')
    if ids.isna().any() or not (ids==ids.astype(int)).all() or ids.duplicated().any(): raise ValueError('Invalid Steam IDs')
    c['steam_app_id']=ids.astype(int)
    # Stable ascending Steam ID resolves exact ties consistently across methods.
    c=c.sort_values('steam_app_id').reset_index(drop=True)
    ids=c.steam_app_id.to_numpy(); names=c.name.astype(str).to_numpy()
    combined=c.combined_features.astype(str).map(split_tags).tolist()
    tags=[split_tags(x) if pd.notna(x) else [] for x in c.tags]
    docs=variants(combined,tags)
    ix=np.flatnonzero([bool(t) for t in tags]); n=len(ix)
    if n<=a.k or n<2*a.min_class: p.error('Not enough tagged games for k/min-class')
    a.output.mkdir(parents=True)
    audit=[]; counts=Counter()
    for i,(co,ta) in enumerate(zip(combined,tags)):
        missing=[t for t in ta if t not in set(co)]
        counts.update(missing)
        audit.append(dict(steam_app_id=ids[i],name=names[i],tag_count=len(ta),combined_count=len(co),combined_unique=len(set(co)),missing_tag_count=len(missing),missing_tags=' | '.join(missing),example_compounds=' | '.join(t for t in co if any(m in t for m in missing))))
    write(audit,a.output/'token_audit.csv')
    write([dict(tag=t,missing_occurrences=v) for t,v in counts.most_common()],a.output/'missing_tokens.csv')
    cfg=dict(catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),n_catalog=len(c),n_tagged=n,k=a.k,min_class=a.min_class,methods=METHODS,families=FAMILIES,
        evaluation='Global family masking in every representation before fitting vocabulary and IDF; whole combined tokens containing mask substrings removed. Ground truth is tag assignment from separate tags column. All tagged games are queries and gallery, excluding self. Neighbor votes use known tags of other games. Rank ties by Steam ID. Macro average by family.',
        limitations='Proxy labels, not human preference; correlated tags remain; whole-token removal may discard unrelated words in malformed combined tokens; restored combined retains malformed tokens; same catalog used to fit unsupervised vocabulary and evaluate retrieval; no niche rerank or visual data.')
    (a.output/'experiment.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    # Exact baseline verification on the unmasked combined feature representation.
    original=TfidfVectorizer(tokenizer=split_tags,token_pattern=None,lowercase=False).fit_transform(c.combined_features.astype(str))
    ours=vectors(docs['combined_original_tfidf'],'combined_original_tfidf')
    if original.shape!=ours.shape or (original-ours).nnz and np.max(np.abs((original-ours).data))>1e-10: raise AssertionError('Original TF-IDF mismatch')
    examples=[]; changes=[]; baseline=None
    for method in METHODS:
        x=vectors(docs[method],method)
        sim=(x@x.T).toarray(); np.fill_diagonal(sim,-np.inf)
        order=np.argsort(-sim,axis=1,kind='stable')[:,:a.k]
        if baseline is None: baseline=order.copy()
        changes.append(dict(method=method,top1_agreement=float(np.mean(order[:,0]==baseline[:,0])),mean_topk_overlap=float(np.mean([len(set(a1)&set(b1))/a.k for a1,b1 in zip(order,baseline)]))))
        for i in np.flatnonzero(np.isin(ids,EXAMPLES)):
            for rank,j in enumerate(order[i],1): examples.append(dict(query_steam_app_id=ids[i],query_name=names[i],method=method,rank=rank,candidate_steam_app_id=ids[j],candidate_name=names[j],cosine=sim[i,j]))
    write(examples,a.output/'unmasked_example_rankings.csv'); write(changes,a.output/'unmasked_rank_agreement.csv')
    rows=[]; status=[]; mask_audit=[]; query_rows=[]
    discount=1/np.log2(np.arange(2,a.k+2))
    for family,(aliases,extra) in FAMILIES.items():
        aliases=set(aliases)
        y=np.array([int(bool(aliases.intersection(norm(t) for t in tags[j]))) for j in ix]); pos=int(y.sum()); neg=n-pos
        eligible=min(pos,neg)>=a.min_class
        status.append(dict(family=family,positive=pos,negative=neg,eligible=eligible))
        if not eligible: continue
        for method in METHODS:
            d=docs[method]; vocab={t for seq in d for t in seq}; drop={t for t in vocab if blocked(t,aliases,extra)}
            masked=[[t for t in seq if t not in drop] for seq in d]
            assert not any(blocked(t,aliases,extra) for seq in masked for t in seq)
            mask_audit.extend(dict(family=family,method=method,removed_token=t) for t in sorted(drop))
            x=vectors(masked,method)[ix]; sim=(x@x.T).toarray(); np.fill_diagonal(sim,-np.inf)
            order=np.argsort(-sim,axis=1,kind='stable')[:,:a.k]
            if np.any(order==np.arange(n)[:,None]): raise AssertionError('Self included')
            labels=y[order]; hits=labels.sum(axis=1); vote=hits/a.k
            positive=np.flatnonzero(y); rel=pos-1; ideal=discount[:min(a.k,rel)].sum()
            ndcg=(labels[positive]@discount)/ideal
            precision=vote[positive]; recall=hits[positive]/rel
            auc=roc_auc_score(y,vote); ap=average_precision_score(y,vote)
            rows.append(dict(family=family,method=method,n_games=n,positive=pos,negative=neg,auc=auc,average_precision=ap,precision_at_k=precision.mean(),recall_at_k=recall.mean(),ndcg_at_k=ndcg.mean(),zero_vector_queries=int((np.asarray(x.getnnz(axis=1))==0).sum()),removed_token_types=len(drop)))
            for i in range(n):
                query_rows.append(dict(family=family,method=method,steam_app_id=ids[ix[i]],assigned=y[i],tag_score=vote[i],relevant_hits=int(hits[i]),ndcg_at_k=float((labels[i]@discount)/ideal) if y[i] else np.nan))
        print(f'{family}: {pos} positive, {neg} negative',flush=True)
    write(status,a.output/'family_coverage.csv'); write(mask_audit,a.output/'mask_audit.csv')
    if not rows:
        print('No eligible tag families; see family_coverage.csv'); return
    res=pd.DataFrame(rows); write(res,a.output/'metrics_by_family.csv'); write(query_rows,a.output/'metrics_by_query.csv')
    metrics=['auc','average_precision','precision_at_k','recall_at_k','ndcg_at_k']
    summary=res.groupby('method').agg(n_families=('family','size'),**{m:(m,'mean') for m in metrics}).reset_index()
    base=res[res.method==METHODS[0]].set_index('family')[metrics]
    paired=res.join(base,on='family',rsuffix='_baseline')
    for m in metrics: paired[m+'_delta']=paired[m]-paired[m+'_baseline']
    write(paired[['family','method']+[m+'_delta' for m in metrics]],a.output/'paired_deltas.csv')
    write(summary,a.output/'summary.csv')
    print('\nMacro averages across identical tag families:\n'+summary.to_string(index=False))
    print('Unmasked rankings are descriptive only. No user relevance labels or niche reranking.')

if __name__=='__main__': main()
