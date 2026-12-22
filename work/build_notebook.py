from pathlib import Path
import json

root=Path("work/kaggle_notebook")
root.mkdir(exist_ok=True)
cells=[]
def md(s):
    cells.append({"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)})
def code(s):
    cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)})

md("""# Combine movement transfer: an exploratory audit

Does tracking add predictive value beyond conventional Combine measurements? This exploratory audit uses draft-class holdouts and reports negative results alongside their limitations. The small receiver-separation gain is sensitive to feature scaling and regularization. The study does not establish a scouting grade.

The analysis requires the official NFL Big Data Bowl 2027 competition data. All generated player-level intermediate files are kept in temporary storage. Only aggregate results are displayed.
""")
code("""from pathlib import Path
local = Path("work/data/raw/nfl-big-data-bowl-2027")
DATA = local if local.exists() else next(Path("/kaggle/input").rglob("combine_tracking.csv")).parent
OUT = Path("/tmp/nfl_combine_research")
OUT.mkdir(parents=True, exist_ok=True)
print("Competition files available:", all((DATA / f).exists() for f in ["players.csv", "combine_tracking.csv", "player_play.csv", "games.csv"]))
""")
def source(name):
    s=Path("work",name+".py").read_text(encoding="utf-8")
    s=s.replace('D=Path("work/data/raw/nfl-big-data-bowl-2027")',"D=DATA")
    s=s.replace('O=Path("work/research")',"O=OUT")
    s=s.replace("from recovery import transitions","")
    s=s.replace("from robust_relative import evaluate","")
    s=s.replace("from game_speed_validate import evaluate_game","")
    return s
md("""## Offensive line: mirror transitions and pressure attribution

The feature measures time between opposite velocity thresholds along a principal movement axis. This is a proxy for reversal timing. The outcome is the rate of attributed pressure allowed on selected rookie regular-season passing plays. Players require at least 50 eligible plays.
""")
code(source("recovery"))
code(source("transfer"))
code("""from IPython.display import display, Image
display(Image(filename=str(OUT / "heldout_comparison.png")))""")
md("""## Wide receivers: comeback drill and hitch separation

The same reversal proxy is compared with rookie hitch separation. The routes are related but differ, and the measure can depend on coverage and throw timing. At least 20 recorded hitch separations are required.
""")
code(source("receiver"))
md("""## Defensive linemen: first-yard movement and get-off

The drill feature measures elapsed time from detected movement onset to one yard of displacement. The provided get-off field is treated as a proxy pending verification of its exact definition. The analysis uses at least 50 eligible passing plays per player.
""")
code(source("defender"))
md("""## Limitations

Each fold holds out one draft class. Imputation and scaling are fitted on training players. Sample sizes are small, playing time is selective, and these models lack detailed scheme and opponent adjustment. The experiments are exploratory and should be independently validated before use in personnel decisions.
""")
md("""## Follow-up: route-specific receiver movement

This exploratory extension tests whether a receiver's relative speed across Combine route drills corresponds to relative separation across NFL routes. We map GO, CURL, SPEED OUT and SLANT drills to GO, HITCH, OUT and SLANT game labels. CURL and HITCH are approximate matches.

The feature is the 90th percentile of smoothed movement speed within a drill. Game labels are mean separation at pass forward on eligible rookie-season plays. The analysis uses at least ten recorded plays per route and at least two routes per player.

The following cells build the cohort and compare absolute and relative outcomes. Coverage, down and distance are retrospective context variables. These experiments are exploratory and reuse the same three draft classes.
""")
code(source("route_specific"))
code(source("validate_routes"))
md("""## Within-player comparison

Centering within each player removes stable differences in average separation. The target is relative performance across observed routes. It cannot be interpreted as a forecast of absolute separation. The next sensitivity analysis leaves route effects unpenalized and varies the regularization and minimum play count.
""")
code(source("robust_relative"))
code(source("relative_checks"))
code(source("within_player"))
code(source("reliability"))
code(source("figures"))
code("""from IPython.display import Image, display
for name in ["heldout.png", "uncertainty.png", "reliability.png"]:
    display(Image(filename=str(OUT / "figures" / name)))
""")
md("""## Direct transfer to game movement

As a secondary check, we estimated the 90th percentile of smoothed speed in the first 1.5 seconds after the snap on each eligible game route. Plays had to last at least 1.5 seconds before the pass. The same movement thresholds and smoothing were used for the Combine feature. This early window captures only part of a route.

We compared relative game speed across routes within each receiver. The baseline includes conventional measurements, route effects, observed context and generic drill speed by route. The matched model adds the route-specific drill deviation. The same draft-class holdouts and player weighting apply. The analysis is exploratory and the pass-duration filter can change the play mix.
""")
code(source("game_route_speed"))
code(source("trace_figure"))
code("""make_trace_figure(tracking, pp, d, DATA, OUT)
""")
code("""from IPython.display import Image, display
display(Image(filename=str(OUT / "figures" / "route_traces.png")))
""")
code(source("game_speed_validate"))
md("""## Stronger baseline on the full separation cohort

The initial comparison does not include generic drill speed by route. We repeat the separation comparison with generic speed interacted with route in both models. Route speeds are standardized using the training classes. The full separation cohort is restored for this comparison. The following figure uses standardized matched speed.
""")
code("""game_cohort = d.copy()
d = pd.read_csv(OUT / "route_specific_cohort.csv")
d = d[d.groupby("nfl_id").route.transform("size") >= 2].reset_index(drop=True)
strict = evaluate_game(10, target="separation", frame=d)
strict.to_csv(OUT / "strict_separation_predictions.csv", index=False)
err = strict.groupby(["nfl_id", "model"]).sqerr.mean().unstack()
diff = (err.base - err.matched).to_numpy()
rng = np.random.default_rng(42)
boot = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
print("Stronger baseline separation RMSE", np.sqrt(err.mean()).to_dict())
print("MSE gain and fixed-prediction 95% interval", diff.mean(), np.quantile(boot, [.025, .975]))
d = game_cohort
""")
code(source("strict_figure"))
code("""from IPython.display import Image, display
display(Image(filename=str(OUT / "figures" / "strict_comparison.png")))
""")
md("""## Separating feature scaling from the generic-speed baseline

Ridge penalties depend on feature scale. We cross the inclusion of generic speed by route with raw and standardized matched-speed features, keeping the penalty and cohort fixed. The small raw-feature gain persists with generic speed included. The standardized feature does not improve held-out error. Neither interval excludes zero.
""")
code(source("generic_ablation"))
md("""## Portable model export

The following code fits the raw-speed, generic-adjusted ridge model on the full exploratory cohort. The exported JSON contains coefficients and preprocessing statistics only. The cross-class results above are the evaluation estimates. The full-data fit is for reproducing the workflow and has not been independently validated.
""")
code(source("portable_model"))
code("""publish_frame = pd.read_csv(OUT / "route_specific_cohort.csv")
publish_state = save_model(publish_frame, OUT / "route_ridge.json")
print("Exported portable model with", len(publish_state["coefficients"]), "coefficients.")
""")
md("""## Sensitivity to the game window

We repeated the early game movement analysis over 1.0, 1.5 and 2.0 seconds after the snap. Each window requires a pass after the window and at least eight valid moving frames per play. These filters change the eligible cohort. We also tested absolute game speed across receivers as a separate outcome.
""")
code(source("game_window_checks"))
code(source("absolute_game_speed"))
code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

p = pd.read_csv(OUT / "relative_robust_predictions.csv")
e = p.groupby(["nfl_id","model"]).sqerr.mean().unstack()
delta = (e.base - e.matched).to_numpy()
rng = np.random.default_rng(42)
boot = delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
print("Player-weighted RMSE", np.sqrt(e.mean()).to_dict())
print("MSE improvement and 95% player bootstrap interval", delta.mean(), np.quantile(boot,[.025,.975]))
fig, ax = plt.subplots(figsize=(8,4))
scores = p.groupby(["year","model"]).sqerr.mean().pow(.5).unstack()
scores.plot.bar(ax=ax, color=["#527997","#20a88a"], rot=0)
ax.set(title="Relative separation error by held-out draft class", ylabel="RMSE (yards)", xlabel="Held-out class")
fig.tight_layout()
plt.show()
""")
md("""## Measurement checks and alternative hypotheses

These additional screens are included for transparency. Their results are exploratory and do not establish a scouting grade. The sharp-cut screen had too few eligible game turns for the proposed analysis.
""")
code(source("route_speed"))
code(source("matched_burst"))
code("try:\n    exec("+repr(source("cut_retention"))+")\n"+"""except ValueError as exc:
    if str(exc) != "Insufficient cut cohort":
        raise
    print("Sharp-cut screen stopped because the eligible cohort was too small.")
""")
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
(root/"combine-movement-transfer.ipynb").write_text(json.dumps(nb,indent=1),encoding="utf-8")
meta={"id":"eshaansarkar/combine-movement-transfer-exploratory-audit","title":"Combine movement transfer exploratory audit",
      "code_file":"combine-movement-transfer.ipynb","language":"python","kernel_type":"notebook",
      "is_private":"false","enable_gpu":"false","enable_internet":"false",
      "competition_sources":["nfl-big-data-bowl-2027"],"dataset_sources":[],"kernel_sources":[]}
(root/"kernel-metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
