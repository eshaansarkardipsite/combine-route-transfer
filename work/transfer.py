from pathlib import Path
import numpy as np
import pandas as pd

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
cohort=pd.read_csv(O/"player_cohort.csv")
cohort=cohort[(cohort.n>=50)&cohort.transition_time.notna()]
cols=["game_id","play_id","nfl_id","lined_up_position","pass_result","pressure_allowed","play_nullified_by_penalty"]
games=pd.read_csv(D/"games.csv")[["game_id","season","season_type"]]
parts=[]
for chunk in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    chunk=chunk[chunk.nfl_id.isin(cohort.nfl_id)]
    if len(chunk): parts.append(chunk)
pp=pd.concat(parts).merge(games,on="game_id").merge(cohort[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.lined_up_position.isin(["C","G","T"])
      &pp.pass_result.isin(["C","I","S","IN"])&pp.pressure_allowed.notna()&(pp.play_nullified_by_penalty=="N")]
keys=["game_id","play_id","nfl_id"]
idx=pd.MultiIndex.from_frame(pp[keys].drop_duplicates())
frames=[]
for year in [2023,2024,2025]:
    for ch in pd.read_csv(D/f"game_tracking_{year}.csv",usecols=keys+["time","x","y","event"],chunksize=250000):
        keep=pd.MultiIndex.from_frame(ch[keys]).isin(idx)
        if keep.any(): frames.append(ch.loc[keep].copy())
f=pd.concat(frames,ignore_index=True).sort_values(keys+["time"])
print("frames",len(f),"events",f.event.value_counts().head(15).to_dict())
# Three-frame displacement vectors reduce sensitivity to coordinate rounding.
g=f.groupby(keys,sort=False)
x0=g.x.shift(3); y0=g.y.shift(3)
x1=g.x.shift(-3); y1=g.y.shift(-3)
ux=f.x-x0; uy=f.y-y0
vx=x1-f.x; vy=y1-f.y
u=np.hypot(ux,uy); v=np.hypot(vx,vy)
cos=(ux*vx+uy*vy)/(u*v).replace(0,np.nan)
turn=(cos<0)&(u/.3>=.75)&(v/.3>=.75)
f["turn"]=turn.astype(int)
f["retention"]=(v/u.replace(0,np.nan)).where(turn).clip(0,3)
# Collapse adjacent detections of the same turn within a play to one play summary.
play=f.groupby(keys,sort=False).agg(turns=("turn","sum"),retention=("retention","median")).reset_index()
play=play[play.turns>0]
player=play.groupby("nfl_id").agg(game_retention=("retention","median"),turn_plays=("turns","size")).reset_index()
res=cohort.merge(player,on="nfl_id")
res.to_csv(O/"transfer_players.csv",index=False)
from scipy.stats import spearmanr
print("players with game turns",len(res),"plays",len(play))
print("Spearman combine transition vs game retention",spearmanr(res.transition_time,res.game_retention))
