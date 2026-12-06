"""Read-only adapter for the nine-game high_budget_curve_01 snapshot.
Pass the active gameplay_pipeline_v2 root explicitly. No new games are inferred.
"""
from pathlib import Path
import csv, hashlib, json

STEMS = {'nightreign':'Nightreign', 'terraria':'Terraria', 'hollow_knight':'HollowKnight', 'stardew_valley':'StardewValley', 'minecraft':'Minecraft', 'doom_eternal':'DoomEternal', 'portal_2':'Portal2', 'monster_hunter_world':'MonsterHunterWorld', 'civilization_6':'Civilization6'}
KEYS = ('game_id','session_id','frame_id')
TRAIN = frozenset(('nightreign','terraria','hollow_knight','stardew_valley','minecraft','doom_eternal'))
HOLDOUT = frozenset(('portal_2','monster_hunter_world','civilization_6'))

def image_path(root, game_id, session_id, frame_id):
    if game_id not in STEMS or session_id != 'run01':
        raise ValueError('Only the historical nine-game run01 snapshot is supported')
    if Path(frame_id).name != frame_id or '/' in frame_id or '\\' in frame_id or not frame_id.endswith('.jpg'):
        raise ValueError('Invalid frame filename')
    path = Path(root) / 'samples' / (STEMS[game_id]+'_analysis') / 'frames' / frame_id
    if not path.is_file(): raise FileNotFoundError(path)
    return path

def read_snapshot(root, config_path=None):
    """Return eligible annotation rows and local image paths; fail on changed masters."""
    root = Path(root)
    config_path = Path(config_path) if config_path else Path(__file__).parent/'benchmark'/'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    seen=set(); rows=[]
    for game in sorted(TRAIN|HOLDOUT):
        p=root/'annotations'/f'{game}.csv'
        with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest != config['master_hashes'][game]: raise ValueError(f'Changed master: {p}')
        with p.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                key=tuple(row[k] for k in KEYS)
                if key in seen or row['game_id']!=game: raise ValueError(f'Invalid key: {key}')
                seen.add(key)
                if row['include']=='1' and row['review_status'] in ('provisional','reviewed'):
                    rows.append((row,image_path(root,*key)))
    if len(rows)!=4373 or sum(row['game_id'] in TRAIN for row,_ in rows)!=3579: raise ValueError('Unexpected snapshot counts')
    return rows
