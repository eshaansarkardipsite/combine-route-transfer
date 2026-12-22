import json
from pathlib import Path
n=json.loads(Path("work/kaggle_notebook/combine-movement-transfer.ipynb").read_text(encoding="utf-8"))
scope={"__name__":"__main__"}
for i,c in enumerate(n["cells"]):
    if c["cell_type"]=="code":
        print("RUN CELL",i,flush=True)
        src="".join(c["source"])
        src=src.replace('Path("/tmp/nfl_combine_research")','Path("work/research/notebook_test")')
        if "from IPython.display import display, Image" in src or "from IPython.display import Image, display" in src:
            continue
        src=src.replace("from IPython.display import display","")
        exec(compile(src,f"cell-{i}","exec"),scope)
print("ALL CELLS COMPLETE",flush=True)
