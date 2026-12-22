from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
def cut(g):
    g=g.sort_values("time").drop_duplicates("time")
    if len(g)<12: return None
    t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    if np.any(np.diff(t)<=0) or np.max(np.diff(t))>.25: return None
    xy=gaussian_filter1d(g[["x","y"]].to_numpy(float),1,axis=0,mode="nearest")
    a=xy[3:-3]-xy[:-6]
    b=xy[6:]-xy[3:-3]
    u=np.linalg.norm(a,axis=1); v=np.linalg.norm(b,axis=1)
    dt1=t[3:-3]-t[:-6]; dt2=t[6:]-t[3:-3]
    valid=(dt1>=.25)&(dt1<=.35)&(dt2>=.25)&(dt2<=.35)&(u/dt1>=1.5)&(u*v>1e-6)
    cos=np.divide((a*b).sum(axis=1),u*v,out=np.ones_like(u),where=u*v>1e-6)
    angle=np.arccos(np.clip(cos,-1,1))*180/np.pi
    valid&=(angle>=60)&(v/dt2<=13)&(u/dt1<=13)
    if not valid.any(): return None
    i=np.argmax(np.where(valid,angle,-1))
    return (float((v[i]/dt2[i])/(u[i]/dt1[i])),float(angle[i]),float(u[i]/dt1[i]))

players=pd.read_csv(D/"players.csv")
wr=players[players.nfl_position=="WR"]
c=pd.read_csv(D/"combine_tracking.csv")
c=c[(c.entity_type=="PLAYER")&c.nfl_id.isin(wr.nfl_id)&c.drill_name.eq("COMEBACK_ROUTE_RIGHT")]
rows=[]
for (pid,e,a),g in c.groupby(["nfl_id","event_id","attempt"]):
    v=cut(g)
    if v is not None: rows.append((pid,*v))
feat=pd.DataFrame(rows,columns=["nfl_id","combine_retention","angle","entry_speed"])
feat=feat.groupby("nfl_id").median().reset_index()
keys=["game_id","play_id","nfl_id"]
cols=keys+["route_ran","play_nullified_by_penalty","separation_at_pass_forward"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(feat.nfl_id)&ch.route_ran.eq("HITCH")])
pp=pd.concat(parts).merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp.merge(wr[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.play_nullified_by_penalty.eq("N")]
idx=pd.MultiIndex.from_frame(pp[keys].drop_duplicates())
frames=[]
for year in [2023,2024,2025]:
    for ch in pd.read_csv(D/f"game_tracking_{year}.csv",usecols=keys+["time","x","y","event"],chunksize=250000):
        mask=pd.MultiIndex.from_frame(ch[keys]).isin(idx)
        if mask.any(): frames.append(ch.loc[mask].copy())
f=pd.concat(frames,ignore_index=True)
snap=f[f.event.eq("ball_snap")][keys+["time"]].drop_duplicates(keys).rename(columns={"time":"snap"})
throw=f[f.event.eq("pass_forward")][keys+["time"]].drop_duplicates(keys).rename(columns={"time":"throw"})
f=f.merge(snap,on=keys).merge(throw,on=keys)
f["elapsed"]=(pd.to_datetime(f.time)-pd.to_datetime(f.snap)).dt.total_seconds()
f["until_throw"]=(pd.to_datetime(f.throw)-pd.to_datetime(f.snap)).dt.total_seconds()
f=f[(f.elapsed>=0)&(f.elapsed<=f.until_throw)&(f.elapsed<=4)]
rows=[]
for key,g in f.groupby(keys,sort=False):
    v=cut(g)
    if v is not None: rows.append((*key,*v))
game=pd.DataFrame(rows,columns=keys+["game_retention","game_angle","game_entry"])
out=game.groupby("nfl_id").agg(n=("game_retention","size"),game_retention=("game_retention","median")).reset_index()
d=wr.merge(pd.read_csv(D/"combine_results.csv").drop(columns="draft_year"),on="nfl_id").merge(feat,on="nfl_id").merge(out,on="nfl_id")
d=d[d.n>=10].copy()
print("Cut cohort",len(d),d.groupby("draft_year").size().to_dict(),"game cuts",len(game))
if len(d)<15: raise ValueError("Insufficient cut cohort")
print("Spearman",spearmanr(d.combine_retention,d.game_retention))
nums=["combine_weight","ten_yd_split","forty","three_cone","short_shuttle"]
pred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,ns in [("baseline",nums),("tracking",nums+["combine_retention"])]:
        model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10))
        model.fit(train[ns],train.game_retention)
        for pid,y,p in zip(test.nfl_id,test.game_retention,model.predict(test[ns])):
            pred.append(dict(nfl_id=pid,year=year,model=name,observed=y,predicted=p))
pred=pd.DataFrame(pred); pred["sqerr"]=(pred.observed-pred.predicted)**2
print(pred.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
print("Pooled RMSE",pred.groupby("model").sqerr.mean().pow(.5).to_dict())
d.to_csv(O/"cut_cohort.csv",index=False)
pred.to_csv(O/"cut_predictions.csv",index=False)
