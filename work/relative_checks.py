from pathlib import Path
import numpy as np
import pandas as pd
from robust_relative import evaluate

O=Path("work/research")
def gain(p):
    e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
    return (e.base-e.matched).to_numpy()
observed=gain(evaluate()).mean()
null=[gain(evaluate(seed=s)).mean() for s in range(199)]
print("Exploratory within-player shuffle p",(1+sum(v>=observed for v in null))/200)
pd.DataFrame({"gain":null}).to_csv(O/"relative_permutations.csv",index=False)
for route in ["GO","HITCH","OUT","SLANT"]:
    p=evaluate(exclude=route)
    e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
    print("Exclude",route,"players",len(e),"RMSE",np.sqrt(e.mean()).round(5).to_dict())
