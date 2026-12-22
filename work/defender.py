from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
players=pd.read_csv(D/"players.csv")
c=pd.read_csv(D/"combine_tracking.csv")
c=c[(c.entity_type=="PLAYER")&(c.drill_type=="SKILL_DRILLS_DL")&(c.drill_name=="PASS_RUSH_DRILL")]
rows=[]
for (pid,e,a),g in c.groupby(["nfl_id","event_id","attempt"]):
    g=g.sort_values("time").drop_duplicates("time")
    if len(g)<10: continue
    t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    xy=gaussian_filter1d(g[["x","y"]].to_numpy(float),1,axis=0,mode="nearest")
    if np.any(np.diff(t)<=0) or np.max(np.diff(t))>.25: continue
    speed=np.linalg.norm(np.gradient(xy,t,axis=0),axis=1)
    starts=np.flatnonzero((speed[:-2]>=.5)&(speed[1:-1]>=.5)&(speed[2:]>=.5))
    if not len(starts): continue
    start=max(0,int(starts[0])-1)
    dist=np.linalg.norm(xy-xy[start],axis=1)
    hits=np.flatnonzero((np.arange(len(t))>start)&(dist>=1))
    if not len(hits): continue
    j=int(hits[0])
    if j<=start or dist[j]==dist[j-1]: continue
    cross=t[j-1]+(1-dist[j-1])/(dist[j]-dist[j-1])*(t[j]-t[j-1])
    rows.append(dict(nfl_id=pid,event_id=e,attempt=a,burst_time=cross-t[start]))
attempt=pd.DataFrame(rows)
feat=attempt.groupby("nfl_id").agg(burst_time=("burst_time","median"),attempts=("burst_time","count")).reset_index()
cols=["game_id","play_id","nfl_id","lined_up_position","player_get_off","pass_result","play_nullified_by_penalty"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(feat.nfl_id)])
pp=pd.concat(parts).merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp.merge(players[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.lined_up_position.isin(["EDGE","INTERIOR_LINE"])
      &pp.pass_result.isin(["C","I","S","IN"])&(pp.play_nullified_by_penalty=="N")
      &pp.player_get_off.between(.1,2)]
out=pp.groupby("nfl_id").agg(n=("player_get_off","count"),getoff=("player_get_off","median")).reset_index()
d=players.merge(pd.read_csv(D/"combine_results.csv").drop(columns="draft_year"),on="nfl_id").merge(feat,on="nfl_id").merge(out,on="nfl_id")
d=d[d.n>=50].copy()
print("DL eligible",len(d),d.groupby("draft_year").size().to_dict())
print("burst",d.burst_time.describe().to_string(),"getoff",d.getoff.describe().to_string())
nums=["combine_weight","ten_yd_split","forty","three_cone","short_shuttle","vertical","broad_jump"]
pred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,ns in [("baseline",nums),("tracking",nums+["burst_time"])]:
        prep=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),ns),
                               ("pos",OneHotEncoder(handle_unknown="ignore"),["nfl_position"])])
        model=make_pipeline(prep,Ridge(alpha=10))
        model.fit(train,train.getoff)
        for pid,y,p in zip(test.nfl_id,test.getoff,model.predict(test)):
            pred.append(dict(nfl_id=pid,year=year,model=name,observed=y,predicted=p))
pred=pd.DataFrame(pred); pred["sqerr"]=(pred.observed-pred.predicted)**2
print(pred.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
print("overall RMSE",pred.groupby("model").sqerr.mean().pow(.5).to_dict())
print("correlation",spearmanr(d.burst_time,d.getoff))
d.to_csv(O/"defender_cohort.csv",index=False)
pred.to_csv(O/"defender_predictions.csv",index=False)
