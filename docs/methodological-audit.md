# Methodological audit: current evaluation

## Scope

This is a static review of the analysis scripts currently committed to `main`. It is not a rerun of the analysis: the raw competition tracking and play-by-play files are not stored in this repository, so numerical conclusions below remain unverified until the notebook is rerun against the official data.

## Findings requiring action

### 1. Clarify the estimand before calling this prediction

`work/within_player.py` constructs the target as each player's observed separation minus that player's mean separation across all included routes. The held-out draft class is excluded from model fitting, but its route outcomes are still used to calculate each held-out player's mean target.

That is valid only for a retrospective, within-player, relative-route comparison where all route outcomes are already observed. It is not a deployable prospective prediction for a new receiver or an unseen route: the centering baseline would not be known at prediction time. The project must not describe this evaluation as a pre-draft prediction or scouting grade.

**Action:** keep the retrospective estimand explicit in all titles, data cards, notebook text, and competition claims. A genuinely prospective task would need a baseline available without using the held-out player's outcome labels (for example, a training-cohort reference), and a separate evaluation design.

### 2. Audit the route taxonomy

`work/route_specific.py` maps `CURL_ROUTE_RIGHT` to `HITCH`. Curl and hitch patterns can differ materially. This approximation may change both cohort composition and model results.

**Action:** report route counts and rerun the full evaluation with the curl-mapped observations excluded. Do not silently treat curl and hitch as interchangeable. Keep the current mapping only as a clearly labeled sensitivity analysis unless the competition's route definitions justify it.

### 3. Make feature scaling and model comparison consistent

`work/within_player.py` standardizes Combine features but leaves coverage/game-context columns on their raw scales. `work/robust_relative.py` standardizes context using training-fold statistics. These are different model specifications, and Ridge regularization is scale-dependent.

**Action:** designate one primary pipeline. Fit imputers and scalers on each training fold only, apply those fitted transforms to its held-out fold, and use the same preprocessing for baseline and matched models. Record the regularization parameter and scaling choices as sensitivity analyses rather than switching between scripts.

### 4. Preserve player-level inference

The published aggregate results use player-weighted summaries and player bootstrap intervals. This is preferable to treating every player-route row as independent, but the bootstrap must resample players as clusters and preserve paired baseline/matched predictions.

**Action:** retain paired player-level bootstrap intervals and report the number of players and route rows in every fold and sensitivity run. Treat a confidence interval spanning zero as inconclusive evidence, not a win.

### 5. Keep permutation tests aligned with the hypothesis

The scripts use within-player shuffling of route-speed information. This tests whether the route assignment of speed information adds signal beyond the player's within-player speed profile, under the chosen model and cohort. It does not establish causality or prospective validity.

**Action:** describe the exact null hypothesis and permutation unit. Run enough permutations for a stable p-value and report the Monte Carlo resolution. Do not interpret the result as proof that Combine movement causes NFL separation.

## Required rerun checklist

1. Rebuild the route-specific cohort from the official competition data.
2. Publish route mapping counts, exclusions, and per-player route coverage.
3. Run a primary, fold-consistent preprocessing pipeline.
4. Compare baseline and matched models on identical held-out players and rows.
5. Repeat with curl-mapped rows excluded.
6. Report player-weighted RMSE, paired player-level MSE differences, bootstrap intervals, and permutation results.
7. Retain the 1.0, 1.5, and 2.0-second game-window analysis as a separate exploratory analysis.
8. Update the public aggregate CSVs and data card only after the rerun succeeds and the outputs are reviewed.

## Current conclusion

The current evidence is exploratory. The existing aggregate confidence intervals include zero, and the static code review identifies estimand and specification issues that should be resolved before making stronger performance claims. No claim of reliable improvement is supported by this audit alone.
