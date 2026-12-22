from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

O=Path("work/research")
d=pd.read_csv(O/"route_specific_cohort.csv")
d=d[d.groupby("nfl_id").route.transform("size")>=2].copy()
routes=["GO","HITCH","OUT","SLANT"]
pred=[]
def evaluate(seed=None,alpha=10):
    rng=np.random.default_rng(seed)
    output=[]
    for year in sorted(d.draft_year.unique()):
        df=d.copy()
        # Imputation and scaling parameters are learned using training players.
        train=df.draft_year!=year
        base=["forty","ten_yd_split","combine_weight","three_cone","short_shuttle"]
        imp=SimpleImputer(strategy="median")
        b=imp.fit_transform(df.loc[train,base])
        imp_values=imp.transform(df[base])
        scale=StandardScaler().fit(b)
        imp_values=scale.transform(imp_values)
        route=np.column_stack([(df.route==r).astype(float) for r in routes])
        context=df[["man","zone","down","distance"]].to_numpy(float)
        # Route effects and route-specific conventional measurements.
        x=np.column_stack([route,context,(route[:,:,None]*imp_values[:,None,:]).reshape(len(df),-1)])
        speed=df.route_speed.to_numpy().copy()
        if seed is not None:
            df["shuffled"]=speed
            speed=df.groupby("nfl_id").shuffled.transform(lambda s:rng.permutation(s.to_numpy())).to_numpy()
        # Center all variables within each player to remove stable player differences.
        X=pd.DataFrame(x,index=df.index)
        X=X-X.groupby(df.nfl_id).transform("mean")
        z=pd.Series(speed,index=df.index)
        z=z-z.groupby(df.nfl_id).transform("mean")
        z=z/max(float(z.loc[train].std()),1e-8)
        y=df.separation-df.groupby("nfl_id").separation.transform("mean")
        weights=1/df.groupby("nfl_id").route.transform("size")
        for name,mat in [("base",X.to_numpy()),("matched",np.column_stack([X,z]))]:
            model=Ridge(alpha=alpha,fit_intercept=False).fit(mat[train],y.loc[train],sample_weight=weights.loc[train])
            yp=model.predict(mat[~train])
            for pid,r,truth,p in zip(df.loc[~train,"nfl_id"],df.loc[~train,"route"],y.loc[~train],yp):
                output.append(dict(nfl_id=pid,route=r,year=year,model=name,sqerr=(truth-p)**2))
    return pd.DataFrame(output)
if __name__=="__main__":
    p=evaluate()
    p.to_csv(O/"within_player_predictions.csv",index=False)
    err=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
    print("Players",len(err),"RMSE",np.sqrt(err.mean()).to_dict())
    delta=(err.base-err.matched).to_numpy()
    rng=np.random.default_rng(42)
    boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
    print("MSE gain",delta.mean(),"CI",np.quantile(boot,[.025,.975]))
    null=[]
    for seed in range(199):
        q=evaluate(seed).groupby(["nfl_id","model"]).sqerr.mean().unstack()
        null.append((q.base-q.matched).mean())
    print("Permutation p",(1+sum(v>=delta.mean() for v in null))/200)
