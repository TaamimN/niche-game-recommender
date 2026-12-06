"""Build nonoverlapping, size-limited ZIPs of gameplay contact sheets.

Run once per frame pool; upload the numbered archives in order. Does not change
original frames, embeddings, annotations, or the existing extraction pipeline.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
import csv
import io
import json
import random
import re
import tempfile
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from schema import KEYS, LABELS


def timestamp(path):
    return int(path.stem.split('_')[-1])


def sheet(paths, quality):
    w, h, header = 640, 360, 30
    canvas = Image.new('RGB', (3*w, 3*(h+header)), 'black')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        try:
            font = ImageFont.truetype('arial.ttf', 16)
        except OSError:
            font = ImageFont.load_default()
    for i, path in enumerate(paths):
        with Image.open(path) as source:
            im = source.convert('RGB')
        im.thumbnail((w, h))
        x, y = (i % 3)*w, (i // 3)*(h+header)
        canvas.paste(im, (x+(w-im.width)//2, y+header+(h-im.height)//2))
        t = timestamp(path)
        draw.text((x+8, y+6), f'{path.stem} | {t//60:02d}:{t%60:02d}', font=font, fill='white')
    out = io.BytesIO()
    canvas.save(out, format='JPEG', quality=quality)
    return out.getvalue()


def make_zip(paths, quality, game, session, batch):
    out = io.BytesIO()
    manifest = io.StringIO(newline='')
    writer = csv.writer(manifest)
    writer.writerow(['game_id','session_id','frame_id','timestamp_s','sheet','cell'])
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for start in range(0, len(paths), 9):
            subset = paths[start:start+9]
            name = f'sheet_{start//9:03d}.jpg'
            z.writestr(name, sheet(subset, quality))
            for i, path in enumerate(subset, 1):
                writer.writerow([game, session, path.name, timestamp(path), name, i])
        z.writestr('frames_manifest.csv', manifest.getvalue())
        template = io.StringIO(newline='')
        fields = KEYS + ['timestamp_s','include','review_status'] + list(LABELS) + ['notes']
        tw = csv.DictWriter(template, fieldnames=fields); tw.writeheader()
        for path in paths:
            tw.writerow(dict(game_id=game,session_id=session,frame_id=path.name,timestamp_s=timestamp(path),include=1,review_status='unreviewed'))
        z.writestr('annotation_template.csv', template.getvalue())
        z.writestr('batch_info.json', json.dumps({'game_id':game,'session_id':session,'batch':batch,'frame_count':len(paths)}))
    return out.getvalue()


def interleave(groups, rng):
    """Round robin with randomized order each pass; exhaust every item once."""
    queues = [deque(g) for _, g in sorted(groups.items()) if g]
    out = []
    while queues:
        rng.shuffle(queues)
        for q in queues: out.append(q.popleft())
        queues = [q for q in queues if q]
    return out


def ordered_pool(pool, seed, block_seconds, clusters=None):
    rng = random.Random(seed)
    if block_seconds == 0:
        if clusters is not None: raise ValueError('Visual clustering needs temporal blocks.')
        pool = list(pool); rng.shuffle(pool); return pool
    blocks = defaultdict(list)
    for f in pool: blocks[timestamp(f)//block_seconds].append(f)
    for block, frames in blocks.items():
        if clusters is None:
            rng.shuffle(frames)
        else:
            by_cluster = defaultdict(list)
            for f in frames: by_cluster[clusters[f.name]].append(f)
            for group in by_cluster.values(): rng.shuffle(group)
            blocks[block] = interleave(by_cluster, rng)
    return interleave(blocks, rng)


def visual_clusters(cache, pool, game, session, n, seed):
    from data_io import read_cache
    from sklearn.cluster import KMeans
    table, x, _, _ = read_cache(cache)
    lookup = {(r.game_id,r.session_id,r.frame_id): i for i,r in enumerate(table.itertuples())}
    ix = [lookup.get((game,session,f.name)) for f in pool]
    if any(i is None for i in ix): raise ValueError('Feature cache lacks frames in the sampling pool.')
    if any(int(table.iloc[i].timestamp_s)!=timestamp(f) for i,f in zip(ix,pool)):
        raise ValueError('Cache timestamps do not match frame names.')
    labels = KMeans(n_clusters=min(n,len(pool)),random_state=seed,n_init=10).fit_predict(x[ix])
    return {f.name:int(c) for f,c in zip(pool,labels)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--game', required=True)
    p.add_argument('--session', default='run01')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-mib', type=float, default=10, help='Hard limit on each ZIP, in MiB (1 MiB = 1048576 bytes).')
    p.add_argument('--max-frames', type=int, default=90, help='Also limit the number of frames per archive.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--quality', type=int, default=90)
    p.add_argument('--skip-first-frames', type=int, default=0, help='Exclude this many earliest frames (for previously sent chronological sheets).')
    p.add_argument('--exclude-annotation', type=Path, nargs='*', default=[], help='Exclude matching IDs with review_status other than unreviewed; optional.')
    p.add_argument('--block-seconds', type=int, default=300, help='Balance fixed time blocks (default 300 seconds); 0 for pure random.')
    p.add_argument('--features', type=Path, help='Optional matching v2 cache for visual diversity within time blocks.')
    p.add_argument('--clusters', type=int, default=12)
    p.add_argument('--exclude-plan', type=Path, nargs='*', default=[], help='Exclude all IDs assigned to earlier batch plans, even if not annotated.')
    p.add_argument('--plan-only', action='store_true', help='Preserve assignments and evidence without rendering ZIPs.')
    a = p.parse_args()
    if not (0 < a.max_mib < float('inf')) or a.max_frames < 1 or not 1 <= a.quality <= 95 or a.skip_first_frames < 0:
        p.error('Invalid size, frame count, quality, or skip count.')
    if a.block_seconds < 0 or a.clusters < 1 or (a.features and not a.block_seconds): p.error('Invalid temporal/cluster settings.')
    if a.output.exists(): p.error('Output exists; reuse its numbered archives and batch_plan.csv instead of reshuffling.')
    if not a.frames.is_dir(): p.error('Frame folder does not exist.')
    paths = sorted((f for f in a.frames.iterdir() if f.is_file() and re.fullmatch(r'frame_\d+', f.stem) and f.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}), key=lambda f:(timestamp(f),f.name))
    if len({timestamp(f) for f in paths}) != len(paths): p.error('Duplicate timestamps in frame pool.')
    if a.skip_first_frames > len(paths): p.error('Skip exceeds pool size.')
    excluded = {f.name for f in paths[:a.skip_first_frames]}
    for file in a.exclude_annotation:
        with file.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                if row['game_id']==a.game and row['session_id']==a.session and row['review_status']!='unreviewed': excluded.add(row['frame_id'])
    for file in a.exclude_plan:
        with file.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                if row['game_id']==a.game and row['session_id']==a.session: excluded.add(row['frame_id'])
    pool = [f for f in paths if f.name not in excluded]
    if not pool: p.error('No remaining frames.')
    clusters = visual_clusters(a.features,pool,a.game,a.session,a.clusters,a.seed) if a.features else None
    pool = ordered_pool(pool,a.seed,a.block_seconds,clusters)
    limit = int(a.max_mib*1024*1024)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    # Build in a temporary sibling folder; a failure leaves no partial batch plan.
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp)/'batches'; stage.mkdir()
        rows=[]; offset=0; batch=1
        while offset < len(pool):
            n=min(a.max_frames,len(pool)-offset)
            while True:
                subset=pool[offset:offset+n]
                if a.plan_only: break
                payload=make_zip(subset,a.quality,a.game,a.session,batch)
                if len(payload)<=limit: break
                if n==1: raise ValueError('One contact sheet exceeds the size limit; increase --max-mib or reduce --quality.')
                n=max(1,n-9) if n>9 else n-1
            name=f'batch_{batch:03d}.zip'
            if not a.plan_only: (stage/name).write_bytes(payload)
            for index,f in enumerate(subset):
                rows.append([batch,name,a.game,a.session,f.name,timestamp(f),f'sheet_{index//9:03d}.jpg',index%9+1,timestamp(f)//a.block_seconds if a.block_seconds else '',clusters[f.name] if clusters is not None else ''])
            print(f'{name}: {n} frames' if a.plan_only else f'{name}: {n} frames, {len(payload)/1024**2:.2f} MiB')
            offset+=n;batch+=1
        with (stage/'batch_plan.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['batch','archive','game_id','session_id','frame_id','timestamp_s','sheet','cell','time_block','visual_cluster']);w.writerows(rows)
        (stage/'settings.json').write_text(json.dumps({'seed':a.seed,'block_seconds':a.block_seconds,'feature_cache':str(a.features) if a.features else None,'clusters':a.clusters if a.features else None,'max_mib':a.max_mib,'max_frames':a.max_frames,'quality':a.quality,'excluded_frame_ids':sorted(excluded),'pool_count':len(paths),'packed_count':len(pool)},indent=2),encoding='utf-8')
        assert len(rows)==len(pool)==len({r[4] for r in rows})
        if a.plan_only:
            from pipeline.annotation_batches import build_evidence
            # Evidence reads frames from the final analysis directory; stage sits inside a temp dir.
            # Pass the original frame directory explicitly through a temporary layout-free helper.
            build_evidence(stage,stage/'evidence',legacy=False,frames=a.frames)
        stage.rename(a.output)
    print(f'Packed {len(pool)} unique frames into {batch-1} archives. Excluded {len(paths)-len(pool)} frames.')
    print('Keep batch_plan.csv and permanent evidence. Do not regenerate this plan.')

if __name__=='__main__': main()
