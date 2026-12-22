from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

def make_trace_figure(tracking, plays, cohort, data_dir, out_dir):
    mapping={"GO_ROUTE_RIGHT":"GO","CURL_ROUTE_RIGHT":"HITCH",
             "SPEED_OUT_ROUTE_LEFT":"OUT","SLANT_ROUTE_LEFT":"SLANT"}
    counts=cohort.groupby("nfl_id").agg(routes=("route","size"),plays=("n_speed","sum"))
    candidates=counts[counts.routes==4].reset_index().sort_values(["plays","nfl_id"],ascending=[False,True])
    if candidates.empty:
        print("No receiver with four eligible routes for the illustration.")
        return
    pid=candidates.nfl_id.iloc[0]
    grid=np.linspace(0,1.5,16)
    combine=pd.read_csv(data_dir/"combine_tracking.csv")
    combine=combine[(combine.nfl_id==pid)&combine.entity_type.eq("PLAYER")&combine.drill_name.isin(mapping)]
    game=tracking[tracking.nfl_id==pid].merge(
        plays[["game_id","play_id","nfl_id","route_ran"]],on=["game_id","play_id","nfl_id"])

    def curve(g,anchor=None):
        g=g.sort_values("time").drop_duplicates("time")
        if len(g)<10: return None
        t=(pd.to_datetime(g.time)-pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
        if np.max(np.diff(t))>.15: return None
        xy=gaussian_filter1d(g[["x","y"]].to_numpy(float),1,axis=0,mode="nearest")
        speed=np.linalg.norm(np.gradient(xy,t,axis=0),axis=1)
        if anchor=="snap":
            event=g.loc[g.event.eq("ball_snap"),"time"]
            release=g.loc[g.event.eq("pass_forward"),"time"]
            if event.empty or release.empty: return None
            start=(pd.Timestamp(event.iloc[0])-pd.to_datetime(g.time).iloc[0]).total_seconds()
            end=(pd.Timestamp(release.iloc[0])-pd.to_datetime(g.time).iloc[0]).total_seconds()
            if end-start<1.5: return None
        else:
            moving=np.flatnonzero(np.convolve((speed>=.75).astype(int),np.ones(3,dtype=int),mode="valid")==3)
            if not len(moving): return None
            start=t[moving[0]]
        t=t-start
        if t[0]>0 or t[-1]<1.39: return None
        speed[(speed<0)|(speed>13)]=np.nan
        return np.interp(grid,t,speed)

    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for ax,route in zip(axes.flat,["GO","HITCH","OUT","SLANT"]):
        drills=[]
        for (_,_,name),g in combine.groupby(["event_id","attempt","drill_name"]):
            if mapping[name]!=route: continue
            v=curve(g)
            if v is not None: drills.append(v)
        games=[]
        for _,g in game[game.route_ran==route].groupby(["game_id","play_id"]):
            v=curve(g,"snap")
            if v is not None: games.append(v)
        if games:
            a=np.asarray(games)
            ax.fill_between(grid,np.nanquantile(a,.25,axis=0),np.nanquantile(a,.75,axis=0),
                            color="#527997",alpha=.18,label="Game IQR")
            ax.plot(grid,np.nanmedian(a,axis=0),color="#527997",lw=2,label="Game median")
        if drills:
            ax.plot(grid,np.nanmedian(drills,axis=0),color="#168b79",lw=2,label="Combine median")
        ax.set_title(f"{route}  ·  {len(drills)} drills / {len(games)} plays",loc="left",weight="bold")
        ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.supxlabel("Seconds from drill movement onset or game snap",y=.075)
    fig.supylabel("Speed (yards per second)")
    fig.suptitle("One receiver’s early movement across routes",x=.08,ha="left",weight="bold")
    fig.text(.08,.018,"Illustrative high-volume receiver with four routes. Game band shows the middle 50% of plays.",
             fontsize=9,color="#46596a")
    fig.tight_layout(rect=[.02,.14,1,.92])
    (out_dir/"figures").mkdir(exist_ok=True)
    fig.savefig(out_dir/"figures"/"route_traces.png",dpi=160)
    plt.close(fig)
