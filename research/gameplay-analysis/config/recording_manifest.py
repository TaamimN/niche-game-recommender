"""Authoritative game/session/asset registry. Existing processing engine handles one run01 per game."""
import csv
from pathlib import Path, PurePosixPath
import re
from config.workspace_paths import ROOT

GAME_FIELDS = ['game_id','game_title','steam_app_id','role','notes','identity_status','mapping_status','related_game_family','processing_enabled','profile_eligible','primary_recording_id']
SESSION_FIELDS = ['game_id','session_id','source_type','representativeness','contamination_notes','historical_role','historical_notes']
ASSET_FIELDS = ['recording_id','game_id','session_id','original_relative_path','processing_relative_path','legacy_projection_filename','parent_recording_id','clip_start_seconds','clip_end_seconds','source_page_url','direct_download_url','creator','license','permission_status','game_version','source_duration_seconds','local_duration_seconds','acquisition_status','identity_status','source_type','permission_notes','provenance','original_sha256','processing_sha256','conversion_settings']
PROJECTION_FIELDS = ['game_id','video_filename','steam_app_id','role','notes']

def read_table(path, fields):
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if r.fieldnames != fields: raise ValueError(f'Unexpected columns: {path}')
        rows=list(r)
    if any(None in row or None in row.values() for row in rows): raise ValueError(f'Malformed row: {path}')
    return rows

def unique(rows, key):
    out={}
    for r in rows:
        k=key(r)
        if k in out: raise ValueError(f'Duplicate registry identity: {k}')
        out[k]=r
    return out

def safe_relative(s):
    if not s: return
    p=PurePosixPath(s)
    if p.is_absolute() or '..' in p.parts or '\\' in s or ':' in s: raise ValueError(f'Unsafe recording path: {s}')

def load(root=ROOT):
    g=read_table(root/'config/games.csv',GAME_FIELDS)
    s=read_table(root/'config/sessions.csv',SESSION_FIELDS)
    a=read_table(root/'config/recordings.csv',ASSET_FIELDS)
    gg=unique(g,lambda r:r['game_id']); ss=unique(s,lambda r:(r['game_id'],r['session_id'])); aa=unique(a,lambda r:r['recording_id'])
    for k,r in gg.items():
        if not re.fullmatch(r'[a-z][a-z0-9_]*',k): raise ValueError(f'Invalid game ID: {k}')
        if r['steam_app_id'] and not re.fullmatch(r'[1-9][0-9]*',r['steam_app_id']): raise ValueError(f'Invalid Steam ID: {k}')
        if r['processing_enabled'] not in ('yes','no') or r['profile_eligible'] not in ('yes','no'): raise ValueError(f'Invalid eligibility: {k}')
        if r['profile_eligible']=='yes' and r['processing_enabled']!='yes': raise ValueError(f'Profile enabled without processing: {k}')
        if r['primary_recording_id'] not in aa or aa[r['primary_recording_id']]['game_id']!=k: raise ValueError(f'Invalid primary asset: {k}')
    for k,r in ss.items():
        if k[0] not in gg or not k[1]: raise ValueError(f'Invalid session: {k}')
    for k,r in aa.items():
        if not k or (r['game_id'],r['session_id']) not in ss: raise ValueError(f'Invalid asset/session: {k}')
        for col in ('original_relative_path','processing_relative_path','legacy_projection_filename'): safe_relative(r[col])
        p=r['parent_recording_id']
        if p:
            if p==k or p not in aa or (aa[p]['game_id'],aa[p]['session_id'])!=(r['game_id'],r['session_id']): raise ValueError(f'Invalid parent: {k}')
            if not 0<=float(r['clip_start_seconds'])<float(r['clip_end_seconds']): raise ValueError(f'Invalid clip bounds: {k}')
            visited={k}; ancestor=p
            while ancestor:
                if ancestor in visited or ancestor not in aa: raise ValueError(f'Invalid asset ancestry: {k}')
                visited.add(ancestor);ancestor=aa[ancestor]['parent_recording_id']
        elif r['clip_start_seconds'] or r['clip_end_seconds']: raise ValueError(f'Clip missing parent: {k}')
    return g,s,a

def projection(root=ROOT, profile_only=False):
    g,s,a=load(root); aa={r['recording_id']:r for r in a}; ss={(r['game_id'],r['session_id']):r for r in s}; rows=[]
    for r in g:
        if r['processing_enabled']!='yes' or (profile_only and r['profile_eligible']!='yes'): continue
        asset=aa[r['primary_recording_id']]
        if asset['session_id']!='run01' or asset['parent_recording_id']: raise ValueError(f"Current engine requires an original run01 asset: {r['game_id']}")
        # Legacy rows retain their exact historical ingestion mapping, including blank filenames.
        if asset['provenance']=='legacy_manifest': filename=asset['legacy_projection_filename']
        else:
            if asset['identity_status']!='verified' or asset['acquisition_status']!='locally_validated': raise ValueError(f"New recording not validated: {r['game_id']}")
            if asset['permission_status']!='established': raise ValueError(f"New recording permission not established: {r['game_id']}")
            if profile_only and (asset['source_type'] in ('supplemental','promotional','edited','targeted') or ss[(asset['game_id'],asset['session_id'])]['representativeness']!='representative'): raise ValueError(f"Supplemental asset cannot enter profiles: {r['game_id']}")
            filename=asset['processing_relative_path']
            if not re.fullmatch(r'[A-Za-z0-9_ -]+\.mp4',filename,re.I): raise ValueError(f"Current engine requires root MP4: {r['game_id']}")
        rows.append(dict(game_id=r['game_id'],video_filename=filename,steam_app_id=r['steam_app_id'],role=r['role'],notes=r['notes']))
    return rows
