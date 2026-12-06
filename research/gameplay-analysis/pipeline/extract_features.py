"""Extract and cache normalized image embeddings plus v2 prompt margins."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse,re
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from clip_backend import Encoder
from data_io import save_cache

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['frames','output']:p.add_argument('--'+k,type=Path,required=True)
    for k in ['game','session']:p.add_argument('--'+k,required=True)
    p.add_argument('--model',default='openai/clip-vit-base-patch32');p.add_argument('--batch-size',type=int,default=8)
    a=p.parse_args()
    if a.output.exists():p.error('Output exists; use a new filename.')
    if a.batch_size<1:p.error('Batch size must be positive.')
    paths=sorted(f for f in a.frames.glob('*') if f.is_file() and f.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    if not paths or any(not re.fullmatch(r'frame_\d+',f.stem) for f in paths):p.error('Use timestamped original frames, not contact sheets.')
    e=Encoder(a.model); xs=[]
    for start in range(0,len(paths),a.batch_size):
        images=[]
        for f in paths[start:start+a.batch_size]:
            with Image.open(f) as im:images.append(im.convert('RGB'))
        xs.append(e.images(images));print(f'{min(start+len(images),len(paths))}/{len(paths)} frames',flush=True)
    x=np.concatenate(xs); table=pd.DataFrame(dict(game_id=a.game,session_id=a.session,frame_id=[f.name for f in paths],timestamp_s=[int(f.stem.split('_')[-1]) for f in paths]))
    save_cache(a.output,table,x,e.margins(x),a.model);print('Saved',a.output)
if __name__=='__main__':main()
