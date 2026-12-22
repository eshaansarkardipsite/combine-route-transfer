from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge

O=Path("work/research")
data=pd.read_csv(O/"route_specific_cohort.csv")
routes=["GO","HITCH","OUT","SLANT"]
def evaluate(min_plays=10,alpha=10,seed=None,exclude=None):
    d=data[data.n>=min_plays].copy()
    if exclude is not None: d=d[d.route!=exclude]
    d=d[d.groupby("nfl_id").route.transform("size")>=2].reset_index(drop=True)
    rng=np.random.default_rng(seed)
    rows=[]
    for year in sorted(d.draft_year.unique()):
        train=(d.draft_year!=year).to_numpy()
        test=~train
        base=["forty","ten_yd_split","combine_weight","three_cone","short_shuttle","vertical","broad_jump"]
        im=SimpleImputer(strategy="median")
        b=im.fit_transform(d.loc[train,base])
        b=StandardScaler().fit(b).transform(im.transform(d[base]))
        r=np.column_stack([(d.route==v).astype(float) for v in routes])
        context=d[["man","zone","down","distance"]].to_numpy(float)
        context=StandardScaler().fit(context[train]).transform(context)
        x=np.column_stack([context,(r[:,:,None]*b[:,None,:]).reshape(len(d),-1)])
        speed=d.route_speed.copy()
        means=d.loc[train].groupby("route").route_speed.mean()
        speed=speed-d.route.map(means)
        if seed is not None:
            tmp=d[["nfl_id"]].copy()
            tmp["speed"]=speed
            speed=tmp.groupby("nfl_id").speed.transform(lambda s:rng.permutation(s.to_numpy()))
        x=np.column_stack([x,speed])
        # Center within player using the same set of observed routes for every model.
        def center(a):
            z=pd.DataFrame(a)
            return (z-z.groupby(d.nfl_id).transform("mean")).to_numpy()
        x=center(x); r=center(r)
        y=(d.separation-d.groupby("nfl_id").separation.transform("mean")).to_numpy()
        w=(1/d.groupby("nfl_id").route.transform("size")).to_numpy()
        # Route effects are unpenalized. Fit their projection on training rows only.
        sw=np.sqrt(w[train])[:,None]
        rw=r[train]*sw
        for name,xx in [("base",x[:,:-1]),("matched",x)]:
            coef_x=np.linalg.lstsq(rw,xx[train]*sw,rcond=None)[0]
            coef_y=np.linalg.lstsq(rw,y[train]*sw[:,0],rcond=None)[0]
            xr=xx-r@coef_x
            yr=y-r@coef_y
            fit=Ridge(alpha=alpha,fit_intercept=False).fit(xr[train],yr[train],sample_weight=w[train])
            yp=(r@coef_y+fit.predict(xr))[test]
            for pid,route,truth,p in zip(d.loc[test,"nfl_id"],d.loc[test,"route"],y[test],yp):
                rows.append(dict(nfl_id=pid,route=route,year=year,model=name,sqerr=(truth-p)**2))
    return pd.DataFrame(rows)

if __name__=="__main__":
    for minimum in [10,20]:
        for alpha in [1,10,100]:
            p=evaluate(minimum,alpha)
            e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
            delta=(e.base-e.matched).to_numpy()
            rng=np.random.default_rng(42)
            boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
            print("min",minimum,"alpha",alpha,"n",len(e),"RMSE",np.sqrt(e.mean()).round(5).to_dict(),
                  "gain CI",np.quantile(boot,[.025,.975]).round(5))
    p=evaluate()
    p.to_csv(O/"relative_robust_predictions.csv",index=False)
    print(p.groupby(["year","model"]).sqerr.mean().pow(.5).to_string())
