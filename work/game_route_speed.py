from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
cohort=pd.read_csv(O/"route_specific_cohort.csv")
cohort=cohort[cohort.groupby("nfl_id").route.transform("size")>=2].copy()
keys=cohort[["nfl_id","route","draft_year"]].rename(columns={"route":"route_ran"})
cols=["game_id","play_id","nfl_id","route_ran","team_coverage_man_zone","down",
      "yards_to_go","play_nullified_by_penalty","pass_result","separation_at_pass_forward"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(keys.nfl_id)])
pp=pd.concat(parts).merge(keys,on=["nfl_id","route_ran"])
pp=pp.merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type"]],on="game_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.play_nullified_by_penalty.eq("N")
      &pp.pass_result.isin(["C","I","S","IN"])&pp.separation_at_pass_forward.notna()].copy()
k=["game_id","play_id","nfl_id"]
pp=pp.drop_duplicates(k)
parts=[]
for year in sorted(pp.season.unique()):
    ids=set(pp.loc[pp.season==year,"nfl_id"])
    for ch in pd.read_csv(D/f"game_tracking_{year}.csv",usecols=k+["time","x","y","event"],chunksize=250000):
        z=ch[ch.nfl_id.isin(ids)]
        if len(z):
            z=z.merge(pp.loc[pp.season==year,k],on=k,how="inner")
            if len(z): parts.append(z)
tracking=pd.concat(parts,ignore_index=True)
print("Eligible plays",len(pp),"tracked rows",len(tracking),flush=True)
rows=[]
for key,g in tracking.groupby(k,sort=False):
    g=g.sort_values("time").drop_duplicates("time")
    snap=g.loc[g.event.eq("ball_snap"),"time"]
    release=g.loc[g.event.eq("pass_forward"),"time"]
    if snap.empty or release.empty: continue
    snap=pd.Timestamp(snap.iloc[0]); release=pd.Timestamp(release.iloc[0])
    t=(pd.to_datetime(g.time)-snap).dt.total_seconds().to_numpy()
    for window in [1.,1.5,2.]:
        if release-snap<pd.Timedelta(seconds=window): continue
        keep=(t>=0)&(t<=window)
        tw=t[keep]; xy=g.loc[keep,["x","y"]].to_numpy(float)
        if len(tw)<int(window*10)-1 or tw[0]>.11 or tw[-1]<window-.11 or np.max(np.diff(tw))>.15: continue
        xy=gaussian_filter1d(xy,1,axis=0,mode="nearest")
        speed=np.linalg.norm(np.gradient(xy,tw,axis=0),axis=1)
        valid=speed[(speed>=.75)&(speed<=13)]
        if len(valid)<8: continue
        rows.append(dict(zip(k,key))|{"window":window,"game_speed":np.quantile(valid,.9)})
out=pd.DataFrame(rows).merge(pp,on=k)
out["man"]=out.team_coverage_man_zone.eq("MAN_COVERAGE").astype(float)
out["zone"]=out.team_coverage_man_zone.eq("ZONE_COVERAGE").astype(float)
agg=out.groupby(["nfl_id","route_ran","window"]).agg(n_speed=("game_speed","size"),
    game_speed=("game_speed","mean"),man=("man","mean"),zone=("zone","mean"),
    down=("down","mean"),distance=("yards_to_go","mean")).reset_index().rename(columns={"route_ran":"route"})
all_d=cohort.drop(columns=["man","zone","down","distance"]).merge(agg,on=["nfl_id","route"])
all_d=all_d[all_d.n_speed>=10]
all_d=all_d[all_d.groupby(["nfl_id","window"]).route.transform("size")>=2]
all_d.to_csv(O/"game_speed_windows.csv",index=False)
d=all_d[all_d.window==1.5].copy()
d.to_csv(O/"game_route_speed_cohort.csv",index=False)
print("Matched players",d.nfl_id.nunique(),"rows",len(d),"plays",d.n_speed.sum(),flush=True)
