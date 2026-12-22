"""Portable ridge model for retrospective, within-receiver route comparisons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROUTES=["GO","HITCH","OUT","SLANT"]
BASE=["forty","ten_yd_split","combine_weight","three_cone","short_shuttle","vertical","broad_jump"]
CONTEXT=["man","zone","down","distance"]

def _center(a, groups):
    f=pd.DataFrame(a)
    return (f-f.groupby(np.asarray(groups)).transform("mean")).to_numpy()

def _design(frame, state):
    d=frame.reset_index(drop=True)
    b=d[BASE].to_numpy(float)
    b=np.where(np.isnan(b),np.array(state["median"]),b)
    b=(b-np.array(state["base_mean"]))/np.array(state["base_scale"])
    context=(d[CONTEXT].to_numpy(float)-np.array(state["context_mean"]))/np.array(state["context_scale"])
    r=np.column_stack([(d.route==v).astype(float) for v in ROUTES])
    z=(d.route_speed-d.route.map(state["speed_mean"]))/d.route.map(state["speed_std"])
    generic=z.groupby(d.nfl_id).transform("mean").to_numpy()
    raw=(d.route_speed-d.route.map(state["speed_mean"])).to_numpy()
    x=np.column_stack([context,(r[:,:,None]*b[:,None,:]).reshape(len(d),-1),
                       r*generic[:,None],raw])
    return _center(x,d.nfl_id),_center(r,d.nfl_id)

def fit_model(frame, alpha=10):
    d=frame[frame.groupby("nfl_id").route.transform("size")>=2].reset_index(drop=True)
    im=SimpleImputer(strategy="median").fit(d[BASE])
    bscale=StandardScaler().fit(im.transform(d[BASE]))
    cscale=StandardScaler().fit(d[CONTEXT])
    stats=d.groupby("route").route_speed.agg(["mean","std"])
    state=dict(format_version=1,routes=ROUTES,base_columns=BASE,context_columns=CONTEXT,
        alpha=alpha,median=im.statistics_.tolist(),base_mean=bscale.mean_.tolist(),
        base_scale=bscale.scale_.tolist(),context_mean=cscale.mean_.tolist(),
        context_scale=cscale.scale_.tolist(),speed_mean=stats["mean"].to_dict(),
        speed_std=stats["std"].to_dict())
    x,r=_design(d,state)
    y=(d.separation-d.groupby("nfl_id").separation.transform("mean")).to_numpy()
    w=(1/d.groupby("nfl_id").route.transform("size")).to_numpy()
    sw=np.sqrt(w)[:,None]
    cx=np.linalg.lstsq(r*sw,x*sw,rcond=None)[0]
    cy=np.linalg.lstsq(r*sw,y*sw[:,0],rcond=None)[0]
    fit=Ridge(alpha=alpha,fit_intercept=False).fit(x-r@cx,y-r@cy,sample_weight=w)
    state["coefficients"]=fit.coef_.tolist()
    state["route_coefficients"]=(cy-cx@fit.coef_).tolist()
    return state

def predict_model(frame, state):
    """Return relative separation in yards for each supplied player-route row."""
    if not set(frame.route).issubset(ROUTES):
        raise ValueError("Unknown route")
    if frame.groupby("nfl_id").route.transform("size").min()<2:
        raise ValueError("Each player group needs at least two routes")
    x,r=_design(frame,state)
    return x@np.array(state["coefficients"])+r@np.array(state["route_coefficients"])

def save_model(frame, destination):
    state=fit_model(frame)
    Path(destination).write_text(json.dumps(state,indent=2,allow_nan=False),encoding="utf-8")
    return state
