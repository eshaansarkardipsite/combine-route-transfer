"""Synthetic contract tests for the portable route-relative model."""
import numpy as np
import pandas as pd
import pytest

from work.portable_model import BASE, CONTEXT, ROUTES, fit_model, predict_model


def synthetic_frame(n_players=24):
    rows = []
    for player in range(n_players):
        for route_i, route in enumerate(ROUTES):
            row = {
                "nfl_id": player,
                "route": route,
                "route_speed": 17.0 + player * 0.03 + route_i * 0.7
                               + 0.08 * np.sin(player + route_i),
                "separation": 2.0 + player * 0.02 + route_i * 0.25
                              + 0.15 * np.cos(player * 0.3 + route_i),
                "man": float((player + route_i) % 2),
                "zone": float((player + route_i + 1) % 2),
                "down": float(1 + (player + route_i) % 3),
                "distance": float(4 + (player + route_i) % 8),
            }
            row.update({col: float(player + route_i + j + 1)
                        for j, col in enumerate(BASE)})
            rows.append(row)
    return pd.DataFrame(rows)


def test_model_predicts_without_target_column_and_is_finite():
    frame = synthetic_frame()
    state = fit_model(frame)
    predictions = predict_model(frame.drop(columns="separation"), state)
    assert len(predictions) == len(frame)
    assert np.isfinite(predictions).all()
    centered = pd.Series(predictions).groupby(frame.nfl_id).mean().to_numpy()
    assert np.allclose(centered, 0.0, atol=1e-8)


def test_prediction_does_not_depend_on_supplied_target_values():
    frame = synthetic_frame()
    state = fit_model(frame)
    x = frame.drop(columns="separation")
    first = predict_model(x, state)
    x["separation"] = np.linspace(-1000, 1000, len(x))
    second = predict_model(x, state)
    assert np.allclose(first, second)


def test_duplicate_player_route_rows_are_rejected():
    frame = synthetic_frame()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="one aggregated row"):
        fit_model(frame)


def test_training_requires_all_four_routes():
    frame = synthetic_frame()
    frame = frame[frame.route != "SLANT"]
    with pytest.raises(ValueError, match="missing route"):
        fit_model(frame)


def test_missing_context_values_are_imputed_from_training_data():
    frame = synthetic_frame()
    state = fit_model(frame)
    inference = frame.drop(columns="separation").copy()
    inference.loc[inference.index[0], "distance"] = np.nan
    predictions = predict_model(inference, state)
    assert np.isfinite(predictions).all()


def test_each_player_needs_two_distinct_routes():
    frame = synthetic_frame()
    frame = frame[~((frame.nfl_id == 0) & (frame.route != "GO"))]
    with pytest.raises(ValueError, match="at least two distinct routes"):
        predict_model(frame.drop(columns="separation"), fit_model(synthetic_frame()))


def test_published_format_one_model_remains_loadable():
    frame = synthetic_frame()
    state = fit_model(frame)
    legacy = dict(state)
    legacy["format_version"] = 1
    legacy.pop("context_median")
    inference = frame.drop(columns="separation")
    predictions = predict_model(inference, legacy)
    assert np.isfinite(predictions).all()


def test_legacy_model_rejects_missing_context_instead_of_returning_nan():
    frame = synthetic_frame()
    state = fit_model(frame)
    legacy = dict(state)
    legacy["format_version"] = 1
    legacy.pop("context_median")
    inference = frame.drop(columns="separation").copy()
    inference.loc[inference.index[0], "distance"] = np.nan
    with pytest.raises(ValueError, match="Legacy format-1"):
        predict_model(inference, legacy)
