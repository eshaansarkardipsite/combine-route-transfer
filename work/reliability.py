from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

D=Path("work/data/raw/nfl-big-data-bowl-2027")
O=Path("work/research")
cohort=pd.read_csv(O/"route_specific_cohort.csv")
keys=cohort[["nfl_id","route"]].rename(columns={"route":"route_ran"})
cols=["game_id","nfl_id","route_ran","separation_at_pass_forward","team_coverage_man_zone",
      "offense_formation","down","yards_to_go","play_nullified_by_penalty","pass_result"]
parts=[]
for ch in pd.read_csv(D/"player_play.csv",usecols=cols,chunksize=150000):
    parts.append(ch[ch.nfl_id.isin(keys.nfl_id)])
pp=pd.concat(parts).merge(keys,on=["nfl_id","route_ran"])
pp=pp.merge(pd.read_csv(D/"games.csv")[["game_id","season","season_type","week"]],on="game_id")
pp=pp.merge(cohort[["nfl_id","draft_year"]].drop_duplicates(),on="nfl_id")
pp=pp[(pp.season_type=="REG")&(pp.season==pp.draft_year)&pp.play_nullified_by_penalty.eq("N")
      &pp.pass_result.isin(["C","I","S","IN"])&pp.separation_at_pass_forward.notna()].copy()
pp["residual"]=np.nan
cats=["route_ran","team_coverage_man_zone","offense_formation"]
nums=["down","yards_to_go"]
for year in sorted(pp.draft_year.unique()):
    tr=pp.draft_year!=year
    prep=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cats),
                            ("num",make_pipeline(SimpleImputer(),StandardScaler()),nums)])
    model=make_pipeline(prep,Ridge(alpha=10))
    model.fit(pp.loc[tr,cats+nums],pp.loc[tr,"separation_at_pass_forward"])
    pp.loc[~tr,"residual"]=pp.loc[~tr,"separation_at_pass_forward"]-model.predict(pp.loc[~tr,cats+nums])
pp["half"]=pp.week%2
agg=pp.groupby(["nfl_id","route_ran","half"]).residual.agg(["mean","size"]).reset_index()
agg=agg[agg["size"]>=5]
wide=agg.pivot(index=["nfl_id","route_ran"],columns="half",values="mean").dropna().reset_index()
wide=wide[wide.groupby("nfl_id").route_ran.transform("size")>=2].copy()
for col in [0,1]:
    wide[col]=wide[col]-wide.groupby("nfl_id")[col].transform("mean")
print("Split-half players",wide.nfl_id.nunique(),"route rows",len(wide),
      "Spearman",spearmanr(wide[0],wide[1]))
wide.to_csv(O/"reliability_halves.csv",index=False)
