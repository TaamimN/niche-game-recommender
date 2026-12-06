"""Reuse old normalized CLIP embeddings; recompute only v2 text prompt margins."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from data_io import read_cache,save_cache
from clip_backend import Encoder

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output already exists; never overwrite caches.')
    table,x,_,name=read_cache(a.input,legacy=True);encoder=Encoder(name)
    save_cache(a.output,table,x,encoder.margins(x),name)
    print(f'Reused {len(x)} image embeddings; saved {a.output}')
if __name__=='__main__':main()
