# Combine Route Transfer

An exploratory NFL Big Data Bowl 2027 study of route-specific Combine speed and rookie-season receiver separation.

## Start here

* [Competition write-up](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/testing-combine-movement-transfer)
* [Runnable Kaggle notebook](https://www.kaggle.com/code/eshaansarkar/combine-movement-transfer-exploratory-audit)
* [Aggregate evaluation dataset](https://www.kaggle.com/datasets/eshaansarkar/combine-route-transfer-evaluation)
* [Portable Kaggle model](https://www.kaggle.com/models/eshaansarkar/combine-route-transfer-ridge)

The analysis compares relative separation across routes within each receiver. The raw matched-speed feature produces a small held-out gain that changes with feature scaling. The evidence is insufficient for a draft grade. Game context is retrospective.

## Reproduce

1. Accept the [competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules) and attach the competition data to the Kaggle notebook. Run all cells.
2. For local reproduction, install `requirements.txt` and place the official competition CSVs in `work/data/raw/nfl-big-data-bowl-2027/`. Run `python work/build_notebook.py` followed by `python work/test_notebook.py` from the repository root. Intermediate results go to `work/research/notebook_test/`.
3. The notebook contains all feature extraction, holdout comparisons, sensitivity checks, figures and the full-data model export. Raw competition data is not included in this repository.

## Portable model

`artifacts/route_ridge.json` contains fitted coefficients and preprocessing statistics. `work/portable_model.py` supplies `predict_model(frame, state)`. Load the JSON with `json.load` and provide a pandas frame with `nfl_id`, `route`, `route_speed`, the columns listed under `base_columns`, and the columns under `context_columns` in the JSON. Each player group needs at least two routes. Routes are GO, HITCH, OUT and SLANT. Context columns are observed man and zone fractions, mean down and mean yards to go.

Outputs are relative separation in yards within each supplied player group. The model uses observed game context and route availability. It is an exploratory retrospective fit. Evaluation uses held-out draft classes, while the exported coefficients use the full cohort.

## Data and license

Competition data belongs to its respective rights holders and is subject to the competition rules. No source tracking frames or player-level records are distributed here. Code is provided under the MIT license. The model variation on Kaggle uses Apache 2.0 metadata. The aggregate dataset contains original evaluation summaries and carries its own dedication.
