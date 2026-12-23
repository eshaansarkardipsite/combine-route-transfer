# Combine Route Transfer Evaluation — data card

## Purpose
Aggregate evaluation outputs for an exploratory study of route-specific Combine movement and rookie-season receiver performance.

## Files
- `separation_evaluation.csv`: aggregate held-out draft-class and pooled player-weighted evaluation for baseline (`base`) and matched-speed (`matched`) models. No player identifiers or row-level predictions are distributed.
- `game_window_sensitivity.csv`: aggregate sensitivity results for 1.0, 1.5 and 2.0-second post-snap windows, including player-bootstrap interval bounds.

## Interpretation and limitations
This is retrospective exploratory evaluation, not a pre-draft prediction or scouting grade. Game-context variables are observed after the draft. Route mappings and eligible-play filters are approximate. Draft-class holdouts reduce leakage but do not establish prospective validity. Small sample sizes and feature-scaling sensitivity limit conclusions.

## Data rights
Underlying NFL competition data is not included. Obtain it through the official competition and follow its terms. Check competition rules and dataset licensing before redistribution.
