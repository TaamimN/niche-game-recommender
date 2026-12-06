"""Compare CLIP pooling methods using identical temporal partitions.
Run from gameplay_pipeline_v2; no CLIP inference or classifier refits.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import itertools
import json
import sys
from pathlib import Path

from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from data_io import load_features, load_annotations, align
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def normalize(a):
    a = np.asarray(a, dtype=float)
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.divide(a, norms, out=np.full_like(a, np.nan), where=norms > 1e-12)


def summarize(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0, mean=np.nan, sd=np.nan, p05=np.nan, p95=np.nan)
    return dict(n=len(a), mean=float(a.mean()), sd=float(a.std()),
                p05=float(np.quantile(a, .05)), p95=float(np.quantile(a, .95)))


def nearest(scores, exclude=None):
    scores = np.asarray(scores, dtype=float).copy()
    if exclude is not None: scores[exclude] = np.nan
    if not np.isfinite(scores).any(): return None
    best = np.nanmax(scores)
    hits = np.flatnonzero(np.isclose(scores, best, rtol=0, atol=1e-10))
    return int(hits[0]) if len(hits) == 1 else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--block-seconds', type=int, default=300)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--clusters', type=int, default=12)
    a = p.parse_args()
    if a.clusters < 2: p.error('Use at least two clusters')
    games = a.games
    if len(games) < 3 or len(set(games)) != len(games): p.error('Use at least three distinct games')
    if a.block_seconds < 1 or a.repeats < 1: p.error('Positive block size and repeat count required')
    if a.output.exists(): p.error('Output directory exists; use a fresh directory')
    table, x, m, model = load_features([Path('features') / (g+'.npz') for g in games])
    ann = load_annotations([Path('annotations') / (g+'.csv') for g in games])
    d, ix = align(table, ann)
    x = x[ix]
    # Stable row indices; within every session assign whole time blocks to A or B.
    d = d.reset_index(drop=True)
    d['block'] = d.timestamp_s.astype(int) // a.block_seconds
    groups = {}
    coverage = []
    manifest = pd.read_csv('recordings.csv', dtype=str, keep_default_na=False)
    if manifest.duplicated(['game_id','session_id']).any(): raise ValueError('Duplicate manifest keys')
    roles = {(r.game_id,r.session_id):r.role for r in manifest.itertuples()}
    for g in games:
        sessions = {}
        for s, sd in d[d.game_id.eq(g)].groupby('session_id', sort=True):
            blocks = [bd.index.to_numpy() for _,bd in sd.groupby('block',sort=True)]
            if len(blocks) < 2:
                raise ValueError(f'{g}/{s}: fewer than 2 occupied time blocks; try smaller --block-seconds')
            sessions[s] = blocks
            coverage.append(dict(game_id=g, session_id=s, role=roles.get((g,s),'missing_manifest'),
                                 included_frames=len(sd), occupied_blocks=len(blocks),
                                 first_timestamp_s=int(sd.timestamp_s.min()),last_timestamp_s=int(sd.timestamp_s.max())))
        if not sessions: raise ValueError(f'No included frames for {g}')
        groups[g] = sessions
    def pooled(selected):
        # Identical mean baseline; other statistics also weight sessions equally.
        means = np.stack([np.mean([x[idx].mean(axis=0) for idx in selected[g]],axis=0) for g in games])
        maxima = np.stack([np.mean([x[idx].max(axis=0) for idx in selected[g]],axis=0) for g in games])
        second = np.stack([np.mean([np.square(x[idx].astype(float)).mean(axis=0) for idx in selected[g]],axis=0) for g in games])
        sd = np.sqrt(np.maximum(second - np.square(means.astype(float)),0))
        # Equal weight for the mean and variability blocks, rather than allowing
        # their different magnitudes to determine the weighting accidentally.
        u = normalize(means)
        v = normalize(sd)
        # Constant footage has zero variability: represent that explicitly.
        v = np.nan_to_num(v, nan=0.)
        return {'raw_clip':u, 'max_pool':normalize(maxima),
                'mean_std':normalize(np.concatenate([u,v],axis=1))}

    def fit_vocabulary(selected, seed):
        # All games and their sessions contribute equal total weight.
        indices, weights = [], []
        for g in games:
            for idx in selected[g]:
                indices.extend(idx)
                weights.extend([1/(len(games)*len(selected[g])*len(idx))]*len(idx))
        if len(indices)<a.clusters:
            raise ValueError('Too few training frames for --clusters; reduce cluster count')
        km=KMeans(n_clusters=a.clusters, n_init=3, random_state=seed, max_iter=200)
        with threadpool_limits(limits=1):
            km.fit(x[indices], sample_weight=np.asarray(weights))
        return km

    def histogram(selected, km):
        with threadpool_limits(limits=1):
            assignments=km.predict(x)
        hist = np.stack([np.mean([np.bincount(assignments[idx],minlength=a.clusters)/len(idx)
                          for idx in selected[g]],axis=0) for g in games])
        return np.sqrt(hist), hist

    full = {g:[np.concatenate(blocks) for blocks in groups[g].values()] for g in games}
    full_v = pooled(full)
    full_mean = full_v['raw_clip'].mean(axis=0)
    full_v['centered_clip'] = normalize(full_v['raw_clip']-full_mean)
    full_km=fit_vocabulary(full,a.seed)
    full_v['cluster_hist'], full_hist = histogram(full,full_km)
    base_sim = {k:z@z.T for k,z in full_v.items()}
    if not all(np.isfinite(z).all() for z in full_v.values()):
        raise ValueError('Undefined full game vector; cannot compare')
    rng = np.random.default_rng(a.seed)
    pair_rows, game_rows, split_rows, cluster_rows = [], [], [], []
    for r in range(a.repeats):
        A,B = {},{}
        for g in games:
            A[g],B[g] = [],[]
            for s,blocks in groups[g].items():
                perm = rng.permutation(len(blocks)); mid=len(perm)//2
                ia=np.concatenate([blocks[j] for j in perm[:mid]])
                ib=np.concatenate([blocks[j] for j in perm[mid:]])
                assert not np.intersect1d(ia,ib).size
                A[g].append(ia); B[g].append(ib)
                split_rows.append(dict(repeat=r,game_id=g,session_id=s,frames_a=len(ia),frames_b=len(ib),
                                       blocks_a=mid,blocks_b=len(perm)-mid))
        av,bv=pooled(A),pooled(B)
        center=av['raw_clip'].mean(axis=0)
        av['centered_clip']=normalize(av['raw_clip']-center)
        bv['centered_clip']=normalize(bv['raw_clip']-center)
        # Fit one shared vocabulary using only A; assign both halves with it.
        # Separate RNG for k-means preserves the previous partition sequence.
        km=fit_vocabulary(A,(a.seed+r) % (2**32))
        av['cluster_hist'],ha=histogram(A,km)
        bv['cluster_hist'],hb=histogram(B,km)
        for i,g in enumerate(games):
            cluster_rows.append(dict(repeat=r,game_id=g,occupied_a=int((ha[i]>0).sum()),
                                     occupied_b=int((hb[i]>0).sum())))
        for k in av:
            aa,bb=av[k],bv[k]
            sa,sb,cross=aa@aa.T,bb@bb.T,aa@bb.T
            for i,j in itertools.combinations(range(len(games)),2):
                pair_rows.append(dict(repeat=r,method=k,game_a=games[i],game_b=games[j],
                                      full_cosine=base_sim[k][i,j],half_a=sa[i,j],half_b=sb[i,j],
                                      abs_difference=abs(sa[i,j]-sb[i,j])))
            for i,g in enumerate(games):
                na,nb,nfull=nearest(sa[i],i),nearest(sb[i],i),nearest(base_sim[k][i],i)
                # Match A to B, and B to A, allowing the correct game among candidates.
                same_a,same_b=nearest(cross[i]),nearest(cross[:,i])
                def eq(u,w): return float(u==w) if u is not None and w is not None else np.nan
                def margin(scores):
                    s=np.delete(scores,i); s=np.sort(s[np.isfinite(s)])
                    return float(s[-1]-s[-2]) if len(s)>=2 else np.nan
                game_rows.append(dict(repeat=r,method=k,game_id=g,self_similarity=cross[i,i],margin_a=margin(sa[i]),margin_b=margin(sb[i]),
                     nearest_a=games[na] if na is not None else '',nearest_b=games[nb] if nb is not None else '',
                     nearest_full=games[nfull] if nfull is not None else '',neighbor_agreement=eq(na,nb),
                     agreement_a_full=eq(na,nfull),agreement_b_full=eq(nb,nfull),
                     same_game_retrieval_a=eq(same_a,i),same_game_retrieval_b=eq(same_b,i)))
    pairs, gr = pd.DataFrame(pair_rows),pd.DataFrame(game_rows)
    ps=[]
    for keys,h in pairs.groupby(['method','game_a','game_b'],sort=False):
        s=summarize(h.abs_difference); spread=summarize(np.r_[h.half_a,h.half_b])
        ps.append(dict(zip(['method','game_a','game_b'],keys), full_cosine=h.full_cosine.iloc[0],
                       mean_abs_half_difference=s['mean'], half_cosine_p05=spread['p05'],half_cosine_p95=spread['p95'],valid_repeats=s['n']))
    gs=[]
    for keys,h in gr.groupby(['method','game_id'],sort=False):
        gs.append(dict(zip(['method','game_id'],keys),mean_self_similarity=h.self_similarity.mean(),
                       neighbor_agreement=h.neighbor_agreement.mean(),valid_neighbor_repeats=h.neighbor_agreement.count(),
                       agreement_with_full=pd.concat([h.agreement_a_full,h.agreement_b_full]).mean(),
                       same_game_retrieval=pd.concat([h.same_game_retrieval_a,h.same_game_retrieval_b]).mean(),
                       mean_top_margin=pd.concat([h.margin_a,h.margin_b]).mean()))
    gs=pd.DataFrame(gs); ps=pd.DataFrame(ps)
    a.output.mkdir(parents=True)
    for name,df in [('coverage',pd.DataFrame(coverage)),('pair_summary',ps),('game_summary',gs),
                    ('pair_repeats',pairs),('game_repeats',gr),('split_counts',pd.DataFrame(split_rows)),('cluster_repeats',pd.DataFrame(cluster_rows))]:
        df.to_csv(a.output/(name+'.csv'),index=False)
    for method,sim in base_sim.items():
        pd.DataFrame(sim,index=games,columns=games).to_csv(a.output/(method+'_full_cosine.csv'),index_label='game_id')
    pd.DataFrame(full_hist,index=games,columns=[f'cluster_{i}' for i in range(a.clusters)]).to_csv(a.output/'full_cluster_histograms.csv',index_label='game_id')
    (a.output/'experiment.json').write_text(json.dumps(dict(games=games,seed=a.seed,repeats=a.repeats,
        block_seconds=a.block_seconds,encoder=model,clusters=a.clusters,
        transform={'raw_clip':'Mean frames within session, equal session average, normalize.',
                   'centered_clip':'Mean pooling, fit mean of unit game vectors on A, apply unchanged to both halves and normalize.',
                   'max_pool':'Coordinatewise signed maximum within session, average session maxima, normalize.',
                   'mean_std':'Equal-session mean and population standard deviation using second moments; normalize mean and std blocks separately, concatenate, normalize.',
                   'cluster_hist':'Shared weighted Euclidean KMeans fitted on A frames only; equal game/session fit weights; assign A and B with same vocabulary, average session frequency histograms, square root. Similarity is Bhattacharyya coefficient.'},
        scope='Included reviewed/provisional frames only. Both halves contain same game identities. Full-cohort reference uses separate fitted mean/vocabulary and is descriptive only. Cluster identities can change across fits; compare rankings, not individual cluster coordinates. Empirical spread is not a confidence interval. No independent game or recommendation relevance evaluation.'),indent=2),encoding='utf-8')
    print(gs.round(3).to_string(index=False))
    print('\nMean absolute similarity difference (equal weight per game pair):')
    print(ps.groupby('method').mean_abs_half_difference.mean().round(3).to_string())
    print('\nSaved',a.output)

if __name__=='__main__': main()
