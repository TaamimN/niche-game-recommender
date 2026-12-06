"""Create a blank annotation CSV for a new recording; never overwrite existing labels."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse,csv,re
from pathlib import Path
from schema import LABELS,KEYS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',required=True,type=Path);p.add_argument('--game',required=True);p.add_argument('--session',required=True);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    paths=sorted(f for f in a.frames.iterdir() if f.is_file() and re.fullmatch(r'frame_\d+',f.stem) and f.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    if not paths:p.error('No timestamped frame images found.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=KEYS+['timestamp_s','include','review_status']+list(LABELS)+['notes']);w.writeheader()
        for path in paths:w.writerow(dict(game_id=a.game,session_id=a.session,frame_id=path.name,timestamp_s=int(path.stem.split('_')[-1]),include=1,review_status='unreviewed'))
    print(f'Saved {len(paths)} blank rows to {a.output}')
if __name__=='__main__': main()
