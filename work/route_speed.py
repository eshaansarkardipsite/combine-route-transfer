from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
players=pd.read_csv(D/"players.csv")
wr=players[players.nfl_position=="WR"].copy()
combine=pd.read_csv(D/"combine_results.csv").drop(columns="draft_year")
c=pd.read_csv(D/"combine_tracking.csv")
c=c[(c.entity_type=="PLAYER")&(c.drill_type=="FORTY_YARD_DASH")&c.nfl_id.isin(wr.nfl_id)]
rows=[]
for (pid,e,a),g in c.groupby(["nfl_id","event_id","attempt"]):
    g=g.sort_values("time").drop_duplicates("time")
    if len(g)<30: continue
    t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    if np.any(np.diff(t)<=0) or np.max(np.diff(t))>.25: continue
    xy=gaussian_filter1d(g[["x","y"]].to_numpy(float),1,axis=0,mode="nearest")
    _,s,v=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
    axis=v[0]
    proj=(xy-xy[0])@axis
    if proj[-1]<0: proj=-proj
    def crossing(y):
        hits=np.flatnonzero(proj>=y)
        if not len(hits) or hits[0]==0: return np.nan
        j=hits[0]
        return t[j-1]+(y-proj[j-1])/(proj[j]-proj[j-1])*(t[j]-t[j-1])
    t10,t20,t30=map(crossing,[10,20,30])
    if not np.isfinite([t10,t20,t30]).all() or not (0<t10<t20<t30): continue
    rows.append(dict(nfl_id=pid,early_speed=10/(t20-t10),late_speed=10/(t30-t20),
                     speed_gain=10/(t30-t20)-10/(t20-t10),duration=t30))
feat=pd.DataFrame(rows).groupby("nfl_id").median(numeric_only=True).reset_index()
feat.to_csv(O/"route_speed_combine.csv",index=False)
cols=["game_id","play_id","nfl_id","route_ran","play_nullified_by_penalty","pass_result","separation_at_pass_forward"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(wr.nfl_id)&ch.route_ran.eq("GO")])
pp=pd.concat(parts).merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp.merge(wr[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.play_nullified_by_penalty.eq("N")
      &pp.pass_result.isin(["C","I","S","IN"])]
keys=["game_id","play_id","nfl_id"]
idx=pd.MultiIndex.from_frame(pp[keys].drop_duplicates())
frames=[]
for year in [2023,2024,2025]:
    for ch in pd.read_csv(D/f"game_tracking_{year}.csv",usecols=keys+["time","x","y","event"],chunksize=250000):
        mask=pd.MultiIndex.from_frame(ch[keys]).isin(idx)
        if mask.any(): frames.append(ch.loc[mask].copy())
f=pd.concat(frames,ignore_index=True).sort_values(keys+["time"]).reset_index(drop=True)
snap=f[f.event.eq("ball_snap")][keys+["time"]].drop_duplicates(keys).rename(columns={"time":"snap"})
throw=f[f.event.eq("pass_forward")][keys+["time"]].drop_duplicates(keys).rename(columns={"time":"throw"})
f=f.merge(snap,on=keys,how="inner").merge(throw,on=keys,how="left")
f["elapsed"]=(pd.to_datetime(f.time)-pd.to_datetime(f.snap)).dt.total_seconds()
f["to_throw"]=(pd.to_datetime(f.throw)-pd.to_datetime(f.snap)).dt.total_seconds()
f=f[(f.elapsed>=0)&(f.elapsed<=2.5)&(f.to_throw.isna()|(f.elapsed<=f.to_throw))].copy()
g=f.groupby(keys,sort=False)
dt=f.elapsed-g.elapsed.shift(3)
speed=np.hypot(f.x-g.x.shift(3),f.y-g.y.shift(3))/dt.replace(0,np.nan)
f["speed"]=speed.where(dt.between(.25,.35)&speed.between(0,13))
f["early"]=f.speed.where(f.elapsed<=1.5)
f["late"]=f.speed.where(f.elapsed>=1.8)
plays=f.groupby(keys).agg(peak_speed=("early","max"),frames=("early","count"),
    late_speed_game=("late","median"),late_frames=("late","count")).reset_index()
plays=plays[(plays.frames>=8)&(plays.late_frames>=6)]
out=plays.groupby("nfl_id").agg(n=("peak_speed","count"),
    game_speed=("peak_speed",lambda x:x.quantile(.9)),
    game_late_speed=("late_speed_game",lambda x:x.quantile(.9))).reset_index()
d=wr.merge(combine,on="nfl_id").merge(feat,on="nfl_id").merge(out,on="nfl_id")
d=d[d.n>=10].copy()
print("Eligible",len(d),d.groupby("draft_year").size().to_dict())
print(d[["forty","ten_yd_split","late_speed","speed_gain","game_speed","n"]].describe().to_string())
print("Spearman late speed vs game",spearmanr(d.late_speed,d.game_speed))
nums=["combine_weight","forty","ten_yd_split"]
pred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,ns in [("baseline",nums),("tracking",nums+["late_speed"])]:
        model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10))
        model.fit(train[ns],train.game_speed)
        for pid,y,p in zip(test.nfl_id,test.game_speed,model.predict(test[ns])):
            pred.append(dict(nfl_id=pid,year=year,model=name,observed=y,predicted=p))
pred=pd.DataFrame(pred)
pred["sqerr"]=(pred.observed-pred.predicted)**2
print(pred.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
print("Pooled RMSE",pred.groupby("model").sqerr.mean().pow(.5).to_dict())
print("Late speed correlation",spearmanr(d.late_speed,d.game_late_speed))
print(d.groupby("draft_year")[["game_speed","game_late_speed","late_speed"]].mean().to_string())
latepred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,ns in [("baseline",nums),("tracking",nums+["late_speed"])]:
        model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10))
        model.fit(train[ns],train.game_late_speed)
        for pid,y,p in zip(test.nfl_id,test.game_late_speed,model.predict(test[ns])):
            latepred.append(dict(nfl_id=pid,year=year,model=name,observed=y,predicted=p))
latepred=pd.DataFrame(latepred)
latepred["sqerr"]=(latepred.observed-latepred.predicted)**2
print("Late pooled RMSE",latepred.groupby("model").sqerr.mean().pow(.5).to_dict())
latepred.to_csv(O/"route_late_predictions.csv",index=False)
d.to_csv(O/"route_speed_cohort.csv",index=False)
pred.to_csv(O/"route_speed_predictions.csv",index=False)
