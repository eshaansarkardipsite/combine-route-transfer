from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from recovery import transitions

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
players=pd.read_csv(D/"players.csv")
wr=players[players.nfl_position=="WR"]
c=pd.read_csv(D/"combine_tracking.csv")
c=c[(c.entity_type=="PLAYER")&(c.drill_name=="COMEBACK_ROUTE_RIGHT")&c.nfl_id.isin(wr.nfl_id)]
rows=[]
for (pid,e,a),g in c.groupby(["nfl_id","event_id","attempt"]):
    t=transitions(g)
    rows.append(dict(nfl_id=pid,turn_time=np.median(t) if t else np.nan))
attempt=pd.DataFrame(rows)
features=attempt.groupby("nfl_id").agg(turn_time=("turn_time","median"),valid_attempts=("turn_time","count")).reset_index()
cols=["game_id","play_id","nfl_id","route_ran","separation_at_pass_forward","play_nullified_by_penalty"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(wr.nfl_id)&(ch.route_ran=="HITCH")])
pp=pd.concat(parts).merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp.merge(wr[["nfl_id","draft_year"]],on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&(pp.play_nullified_by_penalty=="N")]
out=pp.groupby("nfl_id").agg(n=("separation_at_pass_forward","count"),
    separation=("separation_at_pass_forward","mean")).reset_index()
d=wr.merge(pd.read_csv(D/"combine_results.csv").drop(columns="draft_year"),on="nfl_id").merge(features,on="nfl_id").merge(out,on="nfl_id")
d=d[(d.n>=20)&d.turn_time.notna()].copy()
print("WR eligible",len(d),d.groupby("draft_year").size().to_dict())
print("turn time",d.turn_time.describe().to_string(),"separation",d.separation.describe().to_string())
nums=["combine_weight","ten_yd_split","forty","three_cone","short_shuttle","vertical","broad_jump"]
pred=[]
for year in sorted(d.draft_year.unique()):
    train=d[d.draft_year!=year]; test=d[d.draft_year==year]
    for name,cols in [("baseline",nums),("tracking",nums+["turn_time"])]:
        model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10))
        model.fit(train[cols],train.separation)
        for pid,y,p in zip(test.nfl_id,test.separation,model.predict(test[cols])):
            pred.append(dict(nfl_id=pid,year=year,model=name,observed=y,predicted=p))
pred=pd.DataFrame(pred)
pred["sqerr"]=(pred.observed-pred.predicted)**2
print(pred.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
print("overall RMSE",pred.groupby("model").sqerr.mean().pow(.5).to_dict())
print("correlation",spearmanr(d.turn_time,d.separation))
d.to_csv(O/"receiver_cohort.csv",index=False)
pred.to_csv(O/"receiver_predictions.csv",index=False)
