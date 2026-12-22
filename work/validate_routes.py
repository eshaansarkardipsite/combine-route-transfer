from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

O=Path("work/research")
d=pd.read_csv(O/"route_specific_cohort.csv")
feat=pd.read_csv(O/"route_specific_features.csv")
nums=["combine_weight","combine_height","hand_size","arm_length","wing_span","forty",
      "ten_yd_split","three_cone","short_shuttle","vertical","broad_jump",
      "man","zone","down","distance"]
years=sorted(d.draft_year.unique())
folds=[]
for year in years:
    train_ids=set(d.loc[d.draft_year!=year,"nfl_id"])
    f=feat.copy()
    stats=f[f.nfl_id.isin(train_ids)].groupby("route").route_speed.agg(["mean","std"])
    f=f.join(stats,on="route")
    f["z"]=(f.route_speed-f["mean"])/f["std"]
    f["generic"]=f.groupby("nfl_id").z.transform("mean")
    f["specific"]=f.z-f.generic
    df=d.merge(f[["nfl_id","route","generic","specific"]],on=["nfl_id","route"])
    # Include route by coverage interaction in all models.
    df["route_man"]=df.route+"_"+(df.man>df.zone).astype(str)
    folds.append((year,df))

def evaluate(mode,seed=None):
    pred=[]
    rng=np.random.default_rng(seed)
    for year,df in folds:
        df=df.copy()
        if seed is not None:
            # Shuffle route-specific deviations within each player, keeping generic ability fixed.
            df["specific"]=df.groupby("nfl_id").specific.transform(lambda s:rng.permutation(s.to_numpy()))
        train=df[df.draft_year!=year]; test=df[df.draft_year==year]
        ns=nums+({"base":[],"generic":["generic"],"matched":["generic","specific"]}[mode])
        prep=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),ns),
            ("cat",OneHotEncoder(handle_unknown="ignore"),["route","route_man"])])
        model=make_pipeline(prep,Ridge(alpha=10))
        model.fit(train,train.separation)
        for pid,route,y,p in zip(test.nfl_id,test.route,test.separation,model.predict(test)):
            pred.append(dict(nfl_id=pid,route=route,year=year,model=mode,sqerr=(y-p)**2))
    return pd.DataFrame(pred)

p=pd.concat([evaluate(m) for m in ["base","generic","matched"]])
p.to_csv(O/"route_validation_predictions.csv",index=False)
err=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
print("Player-weighted RMSE",np.sqrt(err.mean()).to_dict())
print("Row-weighted RMSE",p.groupby("model").sqerr.mean().pow(.5).to_dict())
delta=(err.generic-err.matched).to_numpy()
rng=np.random.default_rng(2026)
boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
print("MSE improvement matched vs generic",delta.mean(),"95% paired player bootstrap",np.quantile(boot,[.025,.975]))
null=[]
for seed in range(199):
    q=evaluate("matched",seed).groupby("nfl_id").sqerr.mean()
    null.append(float((err.generic-q).mean()))
print("Within-player shuffle p", (1+sum(v>=delta.mean() for v in null))/(1+len(null)),
      "null mean",np.mean(null))
pd.DataFrame({"improvement":null}).to_csv(O/"route_permutation.csv",index=False)
