"""Read an archived similarity matrix, not a new inference run."""
import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--game-a',required=True); p.add_argument('--game-b',required=True)
p.add_argument('--representation',choices=['raw_clip','centered_clip','zero_shot','logistic'],default='raw_clip')
p.add_argument('--batch',choices=['batch_iteration_03_verified','batch_iteration_03_mhw'],default='batch_iteration_03_verified')
a=p.parse_args(); root=Path(__file__).resolve().parents[1]
f=root/'artifacts/profiles'/a.batch/(a.representation+'_cosine.csv'); d=pd.read_csv(f,index_col=0)
if a.game_a not in d.index or a.game_b not in d.columns: p.error('Requested pair unavailable; missing similarity is not zero.')
print(f'{a.batch} / {a.representation}: {a.game_a} vs {a.game_b} = {d.loc[a.game_a,a.game_b]:.8f} (archived cosine, not a preference probability)')
