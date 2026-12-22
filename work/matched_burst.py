from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
players=pd.read_csv(D/"players.csv")
c=pd.read_csv(D/"combine_tracking.csv")
c=c[(c.entity_type=="PLAYER")&(c.drill_type=="SKILL_DRILLS_DL")&(c.drill_name=="PASS_RUSH_DRILL")]
def first_yard(g, game=False):
    g=g.sort_values("time").drop_duplicates("time")
    if len(g)<10: return (np.nan,np.nan)
    t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    xy=g[["x","y"]].to_numpy(float)
    if not np.isfinite(xy).all() or np.any(np.diff(t)<=0) or np.max(np.diff(t))>.25:
        return (np.nan,np.nan)
    xy=gaussian_filter1d(xy,1,axis=0,mode="nearest")
    speed=np.linalg.norm(np.gradient(xy,t,axis=0),axis=1)
    onset=np.flatnonzero((speed[:-2]>=.5)&(speed[1:-1]>=.5)&(speed[2:]>=.5))
    if not len(onset): return (np.nan,np.nan)
    start=max(0,int(onset[0])-1)
    dist=np.linalg.norm(xy-xy[start],axis=1)
    hit=np.flatnonzero((np.arange(len(t))>start)&(dist>=1))
    if not len(hit): return (np.nan,np.nan)
    j=int(hit[0])
    cross=t[j-1]+(1-dist[j-1])/(dist[j]-dist[j-1])*(t[j]-t[j-1])
    return (cross-t[start],t[start])

rows=[]
for (pid,e,a),g in c.groupby(["nfl_id","event_id","attempt"]):
    duration,_=first_yard(g)
    if np.isfinite(duration): rows.append((pid,duration))
feat=pd.DataFrame(rows,columns=["nfl_id","combine_burst"]).groupby("nfl_id").median().reset_index()
keys=["game_id","play_id","nfl_id"]
cols=keys+["lined_up_position","pass_result","play_nullified_by_penalty"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(feat.nfl_id)])
pp=pd.concat(parts).merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp.merge(players[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.lined_up_position.isin(["EDGE","INTERIOR_LINE"])
      &pp.pass_result.isin(["C","I","S","IN"])&pp.play_nullified_by_penalty.eq("N")]
idx=pd.MultiIndex.from_frame(pp[keys].drop_duplicates())
frames=[]
for year in [2023,2024,2025]:
    for ch in pd.read_csv(D/f"game_tracking_{year}.csv",usecols=keys+["time","x","y","event"],chunksize=250000):
        mask=pd.MultiIndex.from_frame(ch[keys]).isin(idx)
        if mask.any(): frames.append(ch.loc[mask].copy())
f=pd.concat(frames,ignore_index=True)
snaps=f[f.event.eq("ball_snap")][keys+["time"]].drop_duplicates(keys).rename(columns={"time":"snap"})
f=f.merge(snaps,on=keys)
f["elapsed"]=(pd.to_datetime(f.time)-pd.to_datetime(f.snap)).dt.total_seconds()
f=f[f.elapsed.between(0,1.8)]
rows=[]
for key,g in f.groupby(keys,sort=False):
    duration,reaction=first_yard(g,True)
    if np.isfinite(duration) and duration<=1.2:
        rows.append((key[2],duration,reaction))
game=pd.DataFrame(rows,columns=["nfl_id","game_burst","reaction"])
out=game.groupby("nfl_id").agg(n=("game_burst","size"),game_burst=("game_burst","median"),
                               reaction=("reaction","median")).reset_index()
d=players.merge(pd.read_csv(D/"combine_results.csv").drop(columns="draft_year"),on="nfl_id")
d=d.merge(feat,on="nfl_id").merge(out,on="nfl_id")
d=d[d.n>=30].copy()
print("Matched burst players",len(d),d.groupby("draft_year").size().to_dict(),"plays",len(game))
print(d[["combine_burst","game_burst","reaction"]].describe().to_string())
print("Spearman",spearmanr(d.combine_burst,d.game_burst))
nums=["combine_weight","ten_yd_split","forty","three_cone","short_shuttle"]
pred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,ns in [("baseline",nums),("tracking",nums+["combine_burst"])]:
        prep=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),ns),
                                ("pos",OneHotEncoder(handle_unknown="ignore"),["nfl_position"])])
        model=make_pipeline(prep,Ridge(alpha=10))
        model.fit(train,train.game_burst)
        for pid,y,p in zip(test.nfl_id,test.game_burst,model.predict(test)):
            pred.append(dict(nfl_id=pid,year=year,model=name,observed=y,predicted=p))
pred=pd.DataFrame(pred)
pred["sqerr"]=(pred.observed-pred.predicted)**2
print(pred.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
print("Pooled RMSE",pred.groupby("model").sqerr.mean().pow(.5).to_dict())
d.to_csv(O/"matched_burst_cohort.csv",index=False)
pred.to_csv(O/"matched_burst_predictions.csv",index=False)
