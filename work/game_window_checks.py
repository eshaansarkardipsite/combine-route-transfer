from pathlib import Path
import numpy as np
import pandas as pd
from game_speed_validate import evaluate_game

O=Path("work/research")
windows=pd.read_csv(O/"game_speed_windows.csv")
summaries=[]
for window in [1.,1.5,2.]:
    frame=windows[windows.window==window].reset_index(drop=True)
    p=evaluate_game(10,frame=frame)
    e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
    z=(e.base-e.matched).to_numpy()
    rng=np.random.default_rng(42)
    boot=z[rng.integers(0,len(z),(10000,len(z)))].mean(axis=1)
    summaries.append(dict(seconds=window,players=len(e),plays=int(frame.n_speed.sum()),
        base_rmse=np.sqrt(e.base.mean()),matched_rmse=np.sqrt(e.matched.mean()),
        mse_gain=z.mean(),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
summary=pd.DataFrame(summaries)
print("Early game speed window sensitivity")
print(summary.to_string(index=False))
summary.to_csv(O/"game_window_sensitivity.csv",index=False)
