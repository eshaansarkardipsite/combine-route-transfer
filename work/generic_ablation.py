from pathlib import Path
import numpy as np
import pandas as pd
from game_speed_validate import evaluate_game

O=Path("work/research")
frame=pd.read_csv(O/"route_specific_cohort.csv")
frame=frame[frame.groupby("nfl_id").route.transform("size")>=2].reset_index(drop=True)
for generic,scale in [(False,"raw"),(True,"raw"),(False,"standardized"),(True,"standardized")]:
    p=evaluate_game(10,target="separation",frame=frame,include_generic=generic,feature_scale=scale)
    e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
    z=(e.base-e.matched).to_numpy()
    rng=np.random.default_rng(42)
    boot=z[rng.integers(0,len(z),(10000,len(z)))].mean(axis=1)
    print("Include generic by route",generic,"Feature scale",scale,"RMSE",np.sqrt(e.mean()).to_dict(),
          "MSE gain",z.mean(),"CI",np.quantile(boot,[.025,.975]))
