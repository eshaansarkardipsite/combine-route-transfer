# Combine Route Transfer Evaluation — data card

## Purpose
Aggregate evaluation outputs for the exploratory NFL Big Data Bowl 2027 study of route-specific Combine movement and rookie-season receiver performance.

## Files
- `separation_evaluation.csv`: aggregate held-out evaluation of the baseline (`base`) and matched-speed (`matched`) models. Rows are reported by held-out draft class and pooled across players. `rmse_yards` is computed after averaging squared errors across each player's observed routes, then averaging across players. No player identifiers or player-level predictions are distributed.
- `game_window_sensitivity.csv`: aggregate sensitivity results for the early-game movement windows. `seconds` is the post-snap window; `base_rmse` and `matched_rmse` are relative game-speed RMSE; `mse_gain` is baseline minus matched mean squared error; `lower` and `upper` are the reported 95% player-bootstrap interval bounds.

## Generation
Run the analysis notebook to produce `strict_separation_predictions.csv` and `game_window_sensitivity.csv` in its output directory. Then run:

```bash
python work/export_public_results.py --input-dir /tmp/nfl_combine_research --output-dir data
```

The exporter validates the expected columns and model labels, aggregates the strict predictions without exporting player identifiers, and refuses to overwrite existing files unless `--overwrite` is supplied. The generated files should be reviewed against the notebook outputs before creating a Kaggle dataset version.

## Interpretation and limitations
This is retrospective exploratory evaluation, not a pre-draft prediction or scouting grade. The game-context variables are observed after the draft. Route mappings and eligible-play filters are approximate and affect the cohort. Draft-class holdouts reduce leakage but do not establish prospective validity. Small sample sizes and feature-scaling sensitivity limit conclusions.

## Data rights
The underlying NFL competition data is not included. Users must obtain it through the official competition and follow its terms. This card describes derived aggregate results only. Check the Kaggle dataset's license and competition terms before redistributing any updated files.
