from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
O.mkdir(parents=True,exist_ok=True)

def transitions(g, sigma=1.0, threshold=.75):
    g=g.sort_values("time").drop_duplicates("time")
    if len(g)<12: return []
    t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    xy=g[["x","y"]].to_numpy(float)
    if not np.isfinite(xy).all() or np.any(np.diff(t)<=0) or np.max(np.diff(t))>.25: return []
    xy=gaussian_filter1d(xy,sigma,axis=0,mode="nearest")
    # Principal movement axis is a drill-relative proxy, not field lateral direction.
    _,s,v=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
    if s[0]<.4: return []
    axis=v[0]
    pos=xy@axis
    vel=np.gradient(pos,t)
    state=np.where(vel>=threshold,1,np.where(vel<=-threshold,-1,0))
    strong=np.flatnonzero(state)
    out=[]
    for a,b in zip(strong[:-1],strong[1:]):
        if state[a]==state[b] or t[b]-t[a]>1.2: continue
        left=np.flatnonzero((t>=t[a]-.4)&(t<=t[a])&(state==state[a]))
        right=np.flatnonzero((t>=t[b])&(t<=t[b]+.4)&(state==state[b]))
        if len(left)<3 or len(right)<3: continue
        if abs(pos[a]-pos[left[0]])<.15 or abs(pos[right[-1]]-pos[b])<.15: continue
        out.append(float(t[b]-t[a]))
    return out

def main():
    players=pd.read_csv(D/"players.csv")
    ol=players[players.nfl_position.isin(["C","G","T"])].copy()
    combine=pd.read_csv(D/"combine_results.csv")
    tr=pd.read_csv(D/"combine_tracking.csv")
    tr=tr[(tr.entity_type=="PLAYER") & tr.drill_name.isin(["PASS_PRO-MIRROR_DRILL","PASS_PRO_MIRROR_DRILL"])]
    rows=[]
    for (pid,e,attempt),g in tr.groupby(["nfl_id","event_id","attempt"]):
        turns=transitions(g)
        rows.append(dict(nfl_id=pid,event_id=e,attempt=attempt,n_turns=len(turns),
                         transition_time=np.median(turns) if turns else np.nan))
    attempts=pd.DataFrame(rows)
    attempts.to_csv(O/"mirror_attempts.csv",index=False)
    feat=attempts.groupby("nfl_id").agg(transition_time=("transition_time","median"),
        valid_attempts=("transition_time","count"),turns=("n_turns","sum")).reset_index()
    cols=["game_id","play_id","nfl_id","lined_up_position","pass_result","pressure_allowed",
          "play_nullified_by_penalty"]
    parts=[]
    for chunk in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
        parts.append(chunk[chunk.nfl_id.isin(ol.nfl_id)])
    pp=pd.concat(parts,ignore_index=True)
    games=pd.read_csv(D/"games.csv")[["game_id","season","season_type"]]
    pp=pp.merge(games,on="game_id",validate="many_to_one").merge(
        ol[["nfl_id","draft_year","nfl_position"]],on="nfl_id",validate="many_to_one")
    pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)]
    n_rookie=len(pp)
    pp=pp[pp.lined_up_position.isin(["C","G","T"]) & pp.pass_result.isin(["C","I","S","IN"])
          & pp.pressure_allowed.notna() & (pp.play_nullified_by_penalty=="N")].copy()
    pp["pressure_allowed"]=pp.pressure_allowed.astype(int)
    agg=pp.groupby("nfl_id").agg(n=("pressure_allowed","size"),k=("pressure_allowed","sum")).reset_index()
    data=ol.merge(combine.drop(columns=["draft_year"],errors="ignore"),on="nfl_id",how="left",validate="one_to_one")
    data=data.merge(feat,on="nfl_id",how="left").merge(agg,on="nfl_id",how="left")
    data.to_csv(O/"player_cohort.csv",index=False)
    d=data[(data.n>=50)&data.transition_time.notna()].copy()
    d["rate"]=d.k/d.n
    print("OL",len(ol),"mirror",len(feat),"rookie rows",n_rookie,"eligible snaps",len(pp),
          "eligible players",len(d),"by year",d.groupby("draft_year").size().to_dict())
    print("transition",d.transition_time.describe().to_string())
    numeric=["combine_weight","ten_yd_split","forty","three_cone","short_shuttle","vertical","broad_jump"]
    predictions=[]
    for year in sorted(d.draft_year.unique()):
        train=d[d.draft_year!=year]; test=d[d.draft_year==year]
        for model,nums in [("baseline",numeric),("tracking",numeric+["transition_time"])]:
            prep=ColumnTransformer([
                ("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),nums),
                ("pos",OneHotEncoder(handle_unknown="ignore"),["nfl_position"])])
            x=prep.fit_transform(train)
            xt=prep.transform(test)
            # Two weighted observations per player represent the observed binomial rate.
            from scipy.sparse import vstack, issparse
            xx=vstack([x,x]) if issparse(x) else np.vstack([x,x])
            y=np.r_[np.ones(len(train)),np.zeros(len(train))]
            weights=np.r_[train.k/train.n,1-train.k/train.n]*100
            fit=LogisticRegression(C=.1,max_iter=2000).fit(xx,y,sample_weight=weights)
            prob=fit.predict_proba(xt)[:,1]
            for pid,n,k,pred in zip(test.nfl_id,test.n,test.k,prob):
                predictions.append(dict(nfl_id=pid,year=year,model=model,n=int(n),k=int(k),p=float(pred)))
    pred=pd.DataFrame(predictions)
    pred.to_csv(O/"heldout_predictions.csv",index=False)
    scores=[]
    for (year,model),g in pred.groupby(["year","model"]):
        p=np.clip(g.p.to_numpy(),1e-8,1-1e-8); r=(g.k/g.n).to_numpy()
        ll=-(r*np.log(p)+(1-r)*np.log(1-p))
        bs=r*(1-p)**2+(1-r)*p**2
        scores.append(dict(year=int(year),model=model,players=len(g),log_loss=float(ll.mean()),brier=float(bs.mean())))
    score=pd.DataFrame(scores)
    score.to_csv(O/"scores.csv",index=False)
    print(score.to_string(index=False))
    fig,ax=plt.subplots(figsize=(7,4))
    for name,g in score.groupby("model"):
        ax.plot(g.year,g.log_loss,marker="o",label=name)
    ax.set(xlabel="Held-out draft class",ylabel="Player-weighted log loss",title="Pass protection: held-out model comparison")
    ax.set_xticks(sorted(d.draft_year.unique())); ax.legend(); fig.tight_layout()
    fig.savefig(O/"heldout_comparison.png",dpi=160); plt.close(fig)

if __name__=="__main__": main()
