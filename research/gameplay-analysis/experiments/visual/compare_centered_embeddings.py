"""Compare raw and mean-centered CLIP game vectors using identical temporal partitions.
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
    a = p.parse_args()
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
        # As in the preceding experiment, weight sessions equally within each game.
        return normalize(np.stack([np.mean([x[idx].mean(axis=0) for idx in selected[g]],axis=0) for g in games]))
    full = {g:[np.concatenate(blocks) for blocks in groups[g].values()] for g in games}
    raw_full = pooled(full)
    full_mean = raw_full.mean(axis=0)
    full_centered = normalize(raw_full-full_mean)
    base_sim = {'raw_clip':raw_full@raw_full.T, 'centered_clip':full_centered@full_centered.T}
    if not np.isfinite(raw_full).all() or not np.isfinite(full_centered).all():
        raise ValueError('Undefined full game vector; cannot compare')
    rng = np.random.default_rng(a.seed)
    pair_rows, game_rows, split_rows, center_rows = [], [], [], []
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
        raw_a,raw_b=pooled(A),pooled(B)
        # A-only fit, applied unchanged to both A and B. Both halves contain the
        # same game identities; this is not unseen-game validation.
        center=raw_a.mean(axis=0)
        centered_a,centered_b=normalize(raw_a-center),normalize(raw_b-center)
        center_rows.append(dict(repeat=r, reference_norm=np.linalg.norm(center),
                                mean_shift=np.linalg.norm(center-raw_b.mean(axis=0))))
        for k,aa,bb in [('raw_clip',raw_a,raw_b),('centered_clip',centered_a,centered_b)]:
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
                    ('pair_repeats',pairs),('game_repeats',gr),('split_counts',pd.DataFrame(split_rows)),('center_repeats',pd.DataFrame(center_rows))]:
        df.to_csv(a.output/(name+'.csv'),index=False)
    for method,sim in base_sim.items():
        pd.DataFrame(sim,index=games,columns=games).to_csv(a.output/(method+'_full_cosine.csv'),index_label='game_id')
    np.save(a.output/'development_mean.npy',full_mean)
    (a.output/'experiment.json').write_text(json.dumps(dict(games=games,seed=a.seed,repeats=a.repeats,
        block_seconds=a.block_seconds,encoder=model,full_mean_norm=float(np.linalg.norm(full_mean)),
        transform='Pool frames within session, average sessions equally, unit-normalize game vectors; fit mean of unit game vectors on A only; subtract same A mean from A and B, normalize again. Full matrices use a separate full-cohort mean.',
        scope='Included reviewed/provisional frames only; same game identities in A and B; within-recording stability, not unseen-game or relevance validation. Full-cohort reference is descriptive only. Centering a tiny cohort mechanically induces negative similarities; larger spread is not evidence of improved relevance. Agreement with full compares to descriptive full-cohort reference. Quantiles are empirical resampling spread, not confidence intervals.'),indent=2),encoding='utf-8')
    print(gs.round(3).to_string(index=False))
    print('\nMean absolute similarity difference (equal weight per game pair):')
    print(ps.groupby('method').mean_abs_half_difference.mean().round(3).to_string())
    print('\nSaved',a.output)

if __name__=='__main__': main()
