from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge

O=Path("work/research")
game_data=pd.read_csv(O/"game_route_speed_cohort.csv").reset_index(drop=True)
routes=["GO","HITCH","OUT","SLANT"]

def evaluate_game(alpha=10,target="game_speed",frame=None,include_generic=True,feature_scale="standardized"):
    d=game_data if frame is None else frame.reset_index(drop=True)
    rows=[]
    for year in sorted(d.draft_year.unique()):
        train=(d.draft_year!=year).to_numpy()
        base=["forty","ten_yd_split","combine_weight","three_cone","short_shuttle","vertical","broad_jump"]
        im=SimpleImputer(strategy="median")
        im.fit(d.loc[train,base])
        b=im.transform(d[base])
        b=StandardScaler().fit(b[train]).transform(b)
        r=np.column_stack([(d.route==v).astype(float) for v in routes])
        context=d[["man","zone","down","distance"]].to_numpy(float)
        context=StandardScaler().fit(context[train]).transform(context)
        means=d.loc[train].groupby("route").route_speed.mean()
        stds=d.loc[train].groupby("route").route_speed.std()
        z=(d.route_speed-d.route.map(means))/d.route.map(stds)
        generic=z.groupby(d.nfl_id).transform("mean").to_numpy()
        specific=z.to_numpy()-generic
        x=np.column_stack([context,(r[:,:,None]*b[:,None,:]).reshape(len(d),-1)])
        if include_generic:
            x=np.column_stack([x,r*generic[:,None]])
        def center(a):
            f=pd.DataFrame(a)
            return (f-f.groupby(d.nfl_id).transform("mean")).to_numpy()
        x=center(x); r=center(r)
        if feature_scale=="raw":
            specific=(d.route_speed-d.route.map(means)).to_numpy()
        specific=center(specific).reshape(-1,1)
        if feature_scale=="standardized":
            specific=specific/max(float(specific[train].std()),1e-8)
        y=(d[target]-d.groupby("nfl_id")[target].transform("mean")).to_numpy()
        w=(1/d.groupby("nfl_id").route.transform("size")).to_numpy()
        sw=np.sqrt(w[train])[:,None]
        rw=r[train]*sw
        for name,xx in [("base",x),("matched",np.column_stack([x,specific]))]:
            cx=np.linalg.lstsq(rw,xx[train]*sw,rcond=None)[0]
            cy=np.linalg.lstsq(rw,y[train]*sw[:,0],rcond=None)[0]
            xr=xx-r@cx
            fit=Ridge(alpha=alpha,fit_intercept=False).fit(
                xr[train],(y-r@cy)[train],sample_weight=w[train])
            yp=(r@cy+fit.predict(xr))[~train]
            for pid,route,truth,pred in zip(d.loc[~train,"nfl_id"],d.loc[~train,"route"],y[~train],yp):
                rows.append(dict(nfl_id=pid,route=route,year=year,model=name,
                                 observed=truth,predicted=pred,sqerr=(truth-pred)**2))
    return pd.DataFrame(rows)

if __name__=="__main__":
    for alpha in [1,10,100]:
        p=evaluate_game(alpha)
        e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
        delta=(e.base-e.matched).to_numpy()
        rng=np.random.default_rng(42)
        boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
        print("alpha",alpha,"players",len(e),"RMSE",np.sqrt(e.mean()).to_dict(),
              "MSE gain",delta.mean(),"CI",np.quantile(boot,[.025,.975]))
        if alpha==10:
            p.to_csv(O/"game_speed_predictions.csv",index=False)
            print(p.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
