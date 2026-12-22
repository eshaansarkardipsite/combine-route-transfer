from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
mapping={"GO_ROUTE_RIGHT":"GO","CURL_ROUTE_RIGHT":"HITCH",
         "SPEED_OUT_ROUTE_LEFT":"OUT","SLANT_ROUTE_LEFT":"SLANT"}
players=pd.read_csv(D/"players.csv")
wr=players[players.nfl_position=="WR"]
c=pd.read_csv(D/"combine_tracking.csv")
c=c[(c.entity_type=="PLAYER")&c.nfl_id.isin(wr.nfl_id)&c.drill_name.isin(mapping)]
rows=[]
for (pid,e,a,name),g in c.groupby(["nfl_id","event_id","attempt","drill_name"]):
    g=g.sort_values("time").drop_duplicates("time")
    if len(g)<15: continue
    t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    if np.any(np.diff(t)<=0) or np.max(np.diff(t))>.25: continue
    xy=gaussian_filter1d(g[["x","y"]].to_numpy(float),1,axis=0,mode="nearest")
    speed=np.linalg.norm(np.gradient(xy,t,axis=0),axis=1)
    moving=speed[(speed>=.75)&(speed<=13)]
    if len(moving)<8: continue
    rows.append(dict(nfl_id=pid,route=mapping[name],route_speed=np.quantile(moving,.9)))
feat=pd.DataFrame(rows).groupby(["nfl_id","route"]).median().reset_index()
feat.to_csv(O/"route_specific_features.csv",index=False)
keys=["game_id","play_id","nfl_id"]
cols=keys+["route_ran","separation_at_pass_forward","team_coverage_man_zone","down","yards_to_go",
           "offense_formation","play_nullified_by_penalty","pass_result"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(wr.nfl_id)&ch.route_ran.isin(mapping.values())])
pp=pd.concat(parts).merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp.merge(wr[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.play_nullified_by_penalty.eq("N")
      &pp.pass_result.isin(["C","I","S","IN"])&pp.separation_at_pass_forward.notna()].copy()
pp["man"]=pp.team_coverage_man_zone.eq("MAN_COVERAGE").astype(float)
pp["zone"]=pp.team_coverage_man_zone.eq("ZONE_COVERAGE").astype(float)
out=pp.groupby(["nfl_id","route_ran"]).agg(n=("separation_at_pass_forward","size"),
    separation=("separation_at_pass_forward","mean"),man=("man","mean"),zone=("zone","mean"),
    down=("down","mean"),distance=("yards_to_go","mean")).reset_index().rename(columns={"route_ran":"route"})
d=out.merge(feat,on=["nfl_id","route"]).merge(wr[["nfl_id","draft_year"]],on="nfl_id")
d=d.merge(pd.read_csv(D/"combine_results.csv").drop(columns="draft_year"),on="nfl_id")
d=d[d.n>=10].copy()
print("Players",d.nfl_id.nunique(),"player-route rows",len(d),"routes",d.groupby("route").size().to_dict())
nums=["combine_weight","forty","ten_yd_split","three_cone","short_shuttle","man","zone","down","distance"]
pred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,ns in [("baseline",nums),("tracking",nums+["route_speed"])]:
        prep=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),ns),
                                ("route",OneHotEncoder(handle_unknown="ignore"),["route"])])
        model=make_pipeline(prep,Ridge(alpha=10))
        model.fit(train,train.separation)
        for pid,route,y,p in zip(test.nfl_id,test.route,test.separation,model.predict(test)):
            pred.append(dict(nfl_id=pid,route=route,year=year,model=name,observed=y,predicted=p))
pred=pd.DataFrame(pred); pred["sqerr"]=(pred.observed-pred.predicted)**2
print(pred.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
print("Pooled RMSE",pred.groupby("model").sqerr.mean().pow(.5).to_dict())
print("By route",pred.groupby(["route","model"]).sqerr.mean().pow(.5).to_string())
d.to_csv(O/"route_specific_cohort.csv",index=False)
pred.to_csv(O/"route_specific_predictions.csv",index=False)
