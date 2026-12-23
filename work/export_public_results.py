"""Build public, aggregate-only dataset files from completed notebook outputs.

Run after the Kaggle/local analysis has generated:
  strict_separation_predictions.csv
  game_window_sensitivity.csv

No player-level rows or identifiers are exported. Existing output files are
never overwritten unless --overwrite is explicitly supplied.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import pandas as pd


def write_new(frame: pd.DataFrame, path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def build(input_dir: Path, output_dir: Path, overwrite: bool = False) -> list[Path]:
    predictions_path = input_dir / "strict_separation_predictions.csv"
    windows_path = input_dir / "game_window_sensitivity.csv"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Required notebook output not found: {predictions_path}")
    if not windows_path.is_file():
        raise FileNotFoundError(f"Required notebook output not found: {windows_path}")

    p = pd.read_csv(predictions_path)
    required = {"nfl_id", "route", "year", "model", "sqerr"}
    missing = required.difference(p.columns)
    if missing:
        raise ValueError(f"Strict predictions are missing columns: {sorted(missing)}")
    if p.empty or p[list(required)].isna().any().any():
        raise ValueError("Strict predictions are empty or contain missing required values.")
    if (p["sqerr"] < 0).any():
        raise ValueError("Squared errors must be non-negative.")
    if not set(p["model"].unique()).issubset({"base", "matched"}):
        raise ValueError("Unexpected model labels in strict predictions.")

    # First average route-level squared errors within each player, then aggregate
    # those player means. No player identifier is included in the exported table.
    per_player = p.groupby(["year", "model", "nfl_id"], as_index=False).agg(
        mean_squared_error=("sqerr", "mean"),
        routes_evaluated=("route", "nunique"),
    )
    yearly = per_player.groupby(["year", "model"], as_index=False).agg(
        players=("nfl_id", "nunique"),
        mean_squared_error=("mean_squared_error", "mean"),
        mean_routes_per_player=("routes_evaluated", "mean"),
    )
    yearly["rmse_yards"] = yearly["mean_squared_error"].pow(0.5)
    yearly.insert(0, "scope", "held_out_draft_class")
    yearly = yearly.drop(columns="mean_squared_error")

    overall = per_player.groupby("model", as_index=False).agg(
        players=("nfl_id", "nunique"),
        mean_squared_error=("mean_squared_error", "mean"),
        mean_routes_per_player=("routes_evaluated", "mean"),
    )
    overall["rmse_yards"] = overall["mean_squared_error"].pow(0.5)
    overall.insert(0, "scope", "pooled_player_weighted")
    overall.insert(1, "year", "all")
    overall = overall.drop(columns="mean_squared_error")
    evaluation = pd.concat([yearly, overall], ignore_index=True)
    evaluation = evaluation[[
        "scope", "year", "model", "players", "mean_routes_per_player", "rmse_yards"
    ]].sort_values(["scope", "year", "model"]).reset_index(drop=True)

    windows = pd.read_csv(windows_path)
    expected_window_cols = {
        "seconds", "players", "plays", "base_rmse", "matched_rmse",
        "mse_gain", "lower", "upper",
    }
    missing_windows = expected_window_cols.difference(windows.columns)
    if missing_windows:
        raise ValueError(
            f"Game-window sensitivity output is missing columns: {sorted(missing_windows)}"
        )
    if windows.empty or windows[list(expected_window_cols)].isna().any().any():
        raise ValueError("Game-window sensitivity output is empty or incomplete.")

    outputs = [
        (evaluation, output_dir / "separation_evaluation.csv"),
        (windows, output_dir / "game_window_sensitivity.csv"),
    ]
    written = []
    for frame, path in outputs:
        write_new(frame, path, overwrite)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/tmp/nfl_combine_research"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for path in build(args.input_dir, args.output_dir, args.overwrite):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
