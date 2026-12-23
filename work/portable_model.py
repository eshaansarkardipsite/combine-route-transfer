"""Portable ridge model for within-receiver, route-relative separation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROUTES = ["GO", "HITCH", "OUT", "SLANT"]
BASE = ["forty", "ten_yd_split", "combine_weight", "three_cone",
        "short_shuttle", "vertical", "broad_jump"]
CONTEXT = ["man", "zone", "down", "distance"]
REQUIRED = ["nfl_id", "route", "route_speed", *BASE, *CONTEXT]


def _validate_frame(frame, require_target=False):
    """Validate one row per player-route; allow missing Combine/context values."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Input must be a non-empty pandas DataFrame")
    missing = [c for c in REQUIRED if c not in frame.columns]
    if require_target and "separation" not in frame.columns:
        missing.append("separation")
    if missing:
        raise ValueError(f"Missing required columns: {sorted(set(missing))}")

    d = frame.copy().reset_index(drop=True)
    if d[["nfl_id", "route"]].isna().any().any():
        raise ValueError("nfl_id and route cannot be missing")
    unknown = set(d.route.dropna()) - set(ROUTES)
    if unknown:
        raise ValueError(f"Unknown route(s): {sorted(unknown)}")
    if d.duplicated(["nfl_id", "route"]).any():
        raise ValueError("Expected one aggregated row per nfl_id-route pair")

    route_counts = d.groupby("nfl_id").route.nunique()
    if route_counts.empty or (route_counts < 2).any():
        raise ValueError("Each player must have at least two distinct routes")

    speed = pd.to_numeric(d.route_speed, errors="coerce").to_numpy(float)
    if not np.isfinite(speed).all():
        raise ValueError("route_speed must be finite for every row")
    for col in CONTEXT:
        values = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
        if np.isinf(values).any():
            raise ValueError(f"{col} cannot contain infinite values")
        if np.isnan(values).all():
            raise ValueError(f"{col} cannot be entirely missing")
    for col in BASE:
        values = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
        if np.isinf(values).any():
            raise ValueError(f"{col} cannot contain infinite values")
        if np.isnan(values).all():
            raise ValueError(f"{col} cannot be entirely missing")

    if require_target:
        target = pd.to_numeric(d.separation, errors="coerce").to_numpy(float)
        if not np.isfinite(target).all():
            raise ValueError("separation must be finite for every training row")
    return d


def _center(a, groups):
    f = pd.DataFrame(a)
    return (f - f.groupby(np.asarray(groups)).transform("mean")).to_numpy()


def _design(frame, state):
    d = frame.reset_index(drop=True)
    b = d[BASE].to_numpy(float)
    b = np.where(np.isnan(b), np.array(state["median"]), b)
    b = (b - np.array(state["base_mean"])) / np.array(state["base_scale"])

    context = d[CONTEXT].to_numpy(float)
    if "context_median" in state:
        context = np.where(np.isnan(context), np.array(state["context_median"]), context)
    elif np.isnan(context).any():
        raise ValueError("Legacy format-1 models require complete context values")
    context = (context - np.array(state["context_mean"])) / np.array(state["context_scale"])

    r = np.column_stack([(d.route == v).astype(float) for v in ROUTES])
    z = ((d.route_speed - d.route.map(state["speed_mean"])) /
         d.route.map(state["speed_std"]))
    generic = z.groupby(d.nfl_id).transform("mean").to_numpy()
    raw = (d.route_speed - d.route.map(state["speed_mean"])).to_numpy()
    x = np.column_stack([
        context,
        (r[:, :, None] * b[:, None, :]).reshape(len(d), -1),
        r * generic[:, None],
        raw,
    ])
    return _center(x, d.nfl_id), _center(r, d.nfl_id)


def fit_model(frame, alpha=10):
    """Fit a route-relative model; training data must cover all four routes."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative number")
    d = _validate_frame(frame, require_target=True)
    missing_routes = sorted(set(ROUTES) - set(d.route))
    if missing_routes:
        raise ValueError(f"Training data is missing route(s): {missing_routes}")
    route_n = d.groupby("route").size()
    if (route_n < 2).any():
        raise ValueError("Each training route needs at least two player observations")

    im = SimpleImputer(strategy="median").fit(d[BASE])
    bscale = StandardScaler().fit(im.transform(d[BASE]))
    cim = SimpleImputer(strategy="median").fit(d[CONTEXT])
    cscale = StandardScaler().fit(cim.transform(d[CONTEXT]))
    stats = d.groupby("route").route_speed.agg(["mean", "std"])
    speed_std = stats["std"].replace(0, 1.0)
    if not np.isfinite(stats["mean"].to_numpy()).all() or not np.isfinite(speed_std.to_numpy()).all():
        raise ValueError("Could not estimate finite route-speed statistics")

    state = dict(
        format_version=2,
        routes=ROUTES,
        base_columns=BASE,
        context_columns=CONTEXT,
        alpha=float(alpha),
        median=im.statistics_.tolist(),
        base_mean=bscale.mean_.tolist(),
        base_scale=bscale.scale_.tolist(),
        context_median=cim.statistics_.tolist(),
        context_mean=cscale.mean_.tolist(),
        context_scale=cscale.scale_.tolist(),
        speed_mean=stats["mean"].to_dict(),
        speed_std=speed_std.to_dict(),
    )
    x, r = _design(d, state)
    y = (d.separation - d.groupby("nfl_id").separation.transform("mean")).to_numpy()
    w = (1 / d.groupby("nfl_id").route.transform("size")).to_numpy()
    sw = np.sqrt(w)[:, None]
    cx = np.linalg.lstsq(r * sw, x * sw, rcond=None)[0]
    cy = np.linalg.lstsq(r * sw, y * sw[:, 0], rcond=None)[0]
    fit = Ridge(alpha=alpha, fit_intercept=False).fit(
        x - r @ cx, y - r @ cy, sample_weight=w
    )
    state["coefficients"] = fit.coef_.tolist()
    state["route_coefficients"] = (cy - cx @ fit.coef_).tolist()
    return state


def predict_model(frame, state):
    """Predict relative separation in yards; no NFL separation labels are needed."""
    d = _validate_frame(frame, require_target=False)
    if state.get("format_version") not in (1, 2):
        raise ValueError("Unsupported model format; refit with the current model code")
    if set(state.get("routes", [])) != set(ROUTES):
        raise ValueError("Model route specification does not match this implementation")
    x, r = _design(d, state)
    prediction = x @ np.asarray(state["coefficients"]) + r @ np.asarray(state["route_coefficients"])
    if not np.isfinite(prediction).all():
        raise ValueError("Model produced non-finite predictions; check input coverage")
    return prediction


def save_model(frame, destination):
    state = fit_model(frame)
    Path(destination).write_text(
        json.dumps(state, indent=2, allow_nan=False), encoding="utf-8"
    )
    return state
