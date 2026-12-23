import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

MODULE = Path(__file__).parents[1] / "work" / "route_taxonomy_sensitivity.py"
spec = importlib.util.spec_from_file_location("route_taxonomy_sensitivity", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def synthetic_frame():
    rows = []
    routes = ["GO", "OUT", "SLANT", "HITCH"]
    for player in range(18):
        year = [2023, 2024, 2025][player % 3]
        for route_i, route in enumerate(routes):
            row = {
                "nfl_id": player, "route": route, "draft_year": year,
                "route_speed": 17 + player * .03 + route_i * .6 + .05 * np.sin(player + route_i),
                "separation": 2 + player * .02 + route_i * .2 + .1 * np.cos(player + route_i),
                "man": float((player + route_i) % 2),
                "zone": float((player + route_i + 1) % 2),
                "down": float(1 + (player + route_i) % 3),
                "distance": float(4 + (player + route_i) % 8),
            }
            row.update({col: float(10 + player + route_i + j)
                        for j, col in enumerate(module.BASE)})
            rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_cohort_excludes_hitch_and_keeps_three_routes():
    frame = synthetic_frame()
    frame = frame[~((frame.nfl_id == 0) & (frame.route != "GO"))]
    cohort = module.prepare_cohort(frame)
    assert set(cohort.route.unique()) == {"GO", "OUT", "SLANT"}
    assert "HITCH" not in set(cohort.route)
    assert 0 not in set(cohort.nfl_id)
    assert cohort.groupby("nfl_id").route.nunique().min() >= 2


def test_three_route_evaluation_returns_finite_paired_predictions():
    predictions = module.evaluate(synthetic_frame())
    assert set(predictions.model.unique()) == {"base", "matched"}
    assert set(predictions.route.unique()) == {"GO", "OUT", "SLANT"}
    assert np.isfinite(predictions.sqerr).all()
    assert not predictions.empty


def test_prepare_cohort_rejects_missing_retained_route():
    frame = synthetic_frame().query("route != 'SLANT'")
    with pytest.raises(ValueError, match="missing retained routes"):
        module.prepare_cohort(frame)


def test_summary_reports_paired_player_bootstrap_interval():
    predictions = module.evaluate(synthetic_frame())
    summary = module.summarize(predictions, bootstrap_reps=200)
    row = summary[summary.scope == "paired_player_bootstrap"].iloc[0]
    assert row.players == 18
    assert np.isfinite(row.mse_gain)
    assert row.ci_lower <= row.ci_upper
