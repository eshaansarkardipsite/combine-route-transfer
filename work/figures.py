from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

O=Path("work/research")
F=O/"figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.facecolor":"#f7f9fb",
                     "figure.facecolor":"white","axes.grid":True,"grid.alpha":.18})
p=pd.read_csv(O/"relative_robust_predictions.csv")
score=p.groupby(["year","model","nfl_id"]).sqerr.mean().groupby(["year","model"]).mean().pow(.5).unstack()
fig,ax=plt.subplots(figsize=(9,5.5))
x=np.arange(len(score))
ax.bar(x-.18,score.base,.36,label="Conventional + context",color="#527997")
ax.bar(x+.18,score.matched,.36,label="+ matched drill speed",color="#168b79")
ax.set_xticks(x,[str(y) for y in score.index])
ax.set_ylim(0,max(score.max())*1.25)
ax.set_ylabel("Relative separation RMSE (yards)")
ax.set_title("Small gains vary by held-out class",loc="left",weight="bold",pad=16)
ax.legend(frameon=False,loc="upper left",ncol=2)
fig.text(.11,.025,"Player-weighted errors • 53 receivers with at least two routes • Lower is better",fontsize=10,color="#46596a")
fig.tight_layout(rect=[0,.06,1,1])
fig.savefig(F/"heldout.png",dpi=160);plt.close(fig)
h=pd.read_csv(O/"reliability_halves.csv")
fig,ax=plt.subplots(figsize=(8,5.5))
ax.scatter(h["0"],h["1"],alpha=.55,s=29,color="#168b79",edgecolor="white",linewidth=.4)
ax.axhline(0,color="#527997",lw=1);ax.axvline(0,color="#527997",lw=1)
ax.set(xlabel="Even-week relative separation (yd)",ylabel="Odd-week relative separation (yd)")
ax.set_title("Route separation is noisy across weeks",loc="left",weight="bold",pad=16)
fig.text(.12,.025,"48 receivers • 149 player-route pairs • Spearman ρ = 0.12",fontsize=10,color="#46596a")
fig.tight_layout(rect=[0,.06,1,1])
fig.savefig(F/"reliability.png",dpi=160);plt.close(fig)
e=p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
delta=(e.base-e.matched).to_numpy()
rng=np.random.default_rng(42)
boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
fig,ax=plt.subplots(figsize=(8,5.5))
ax.hist(boot,bins=45,color="#527997",alpha=.9)
ax.axvline(0,color="#b75a38",lw=2,label="No improvement")
ax.axvline(delta.mean(),color="#168b79",lw=2,label="Observed gain")
ax.set(title="Uncertainty includes no improvement",xlabel="MSE gain (yards²)",ylabel="Bootstrap resamples")
ax.title.set_weight("bold");ax.legend(frameon=False)
fig.text(.12,.025,"10,000 player resamples of fixed held-out predictions",fontsize=10,color="#46596a")
fig.tight_layout(rect=[0,.06,1,1])
fig.savefig(F/"uncertainty.png",dpi=160);plt.close(fig)
