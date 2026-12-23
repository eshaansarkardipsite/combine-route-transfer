"""Sensitivity analysis excluding the approximate CURL-to-HITCH mapping.

Consumes the already-built route-specific cohort. HITCH rows are removed because
those rows are sourced from CURL_ROUTE_RIGHT Combine tracking. The three retained
routes are GO, OUT and SLANT. Outputs are aggregate only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

O = Path("work/research")
ROUTES = ["GO", "OUT", "SLANT"]
BASE = ["forty", "ten_yd_split", "combine_weight", "three_cone",
        "short_shuttle", "vertical", "broad_jump"]
CONTEXT = ["man", "zone", "down", "distance"]


def prepare_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"nfl_id", "route", "draft_year", "route_speed", "separation",
                *BASE, *CONTEXT}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Route cohort missing required columns: {sorted(missing)}")
    clean = frame.loc[frame.route.isin(ROUTES)].copy()
    clean = clean[clean.groupby("nfl_id").route.transform("nunique") >= 2]
    clean = clean.reset_index(drop=True)
    absent = sorted(set(ROUTES).difference(clean.route.unique()))
    if absent:
        raise ValueError(f"Three-route sensitivity is missing retained routes: {absent}")
    if clean.duplicated(["nfl_id", "route"]).any():
        raise ValueError("Expected one aggregated row per player and route")
    if clean.empty:
        raise ValueError("No eligible players remain after excluding CURL-derived HITCH rows")
    return clean


def evaluate(frame: pd.DataFrame, seed=None) -> pd.DataFrame:
    d = prepare_cohort(frame)
    rng = np.random.default_rng(seed)
    output = []
    years = sorted(d.draft_year.unique())
    if len(years) < 2:
        raise ValueError("At least two draft classes are required for held-out evaluation")

    for year in years:
        train = (d.draft_year != year).to_numpy()
        test = ~train
        if not train.any() or not test.any():
            continue

        imputer = SimpleImputer(strategy="median")
        base_train = imputer.fit_transform(d.loc[train, BASE])
        base_all = imputer.transform(d[BASE])
        scaler = StandardScaler().fit(base_train)
        base_all = scaler.transform(base_all)

        route_matrix = np.column_stack([(d.route == route).astype(float)
                                        for route in ROUTES])
        context_scaler = StandardScaler().fit(d.loc[train, CONTEXT])
        context = context_scaler.transform(d[CONTEXT])
        x = np.column_stack([
            context,
            (route_matrix[:, :, None] * base_all[:, None, :]).reshape(len(d), -1),
        ])

        route_means = d.loc[train].groupby("route").route_speed.mean()
        if set(ROUTES).difference(route_means.index):
            raise ValueError("A retained route is absent from a training fold")
        speed = (d.route_speed - d.route.map(route_means)).to_numpy(float)
        if seed is not None:
            shuffled = pd.DataFrame({"nfl_id": d.nfl_id, "speed": speed})
            speed = shuffled.groupby("nfl_id").speed.transform(
                lambda values: rng.permutation(values.to_numpy())
            ).to_numpy()

        def center(values):
            values = pd.DataFrame(values)
            return (values - values.groupby(d.nfl_id).transform("mean")).to_numpy()

        x = center(x)
        route_centered = center(route_matrix)
        y = (d.separation - d.groupby("nfl_id").separation.transform("mean")).to_numpy()
        weights = (1 / d.groupby("nfl_id").route.transform("size")).to_numpy()

        sw = np.sqrt(weights[train])[:, None]
        route_train = route_centered[train] * sw
        for model_name, features in [("base", x), ("matched", np.column_stack([x, speed]))]:
            coef_x = np.linalg.lstsq(route_train, features[train] * sw, rcond=None)[0]
            coef_y = np.linalg.lstsq(route_train, y[train] * sw[:, 0], rcond=None)[0]
            residual_x = features - route_centered @ coef_x
            residual_y = y - route_centered @ coef_y
            model = Ridge(alpha=10, fit_intercept=False)
            model.fit(residual_x[train], residual_y[train], sample_weight=weights[train])
            predicted = route_centered @ coef_y + model.predict(residual_x)
            for pid, route, truth, prediction in zip(
                d.loc[test, "nfl_id"], d.loc[test, "route"], y[test], predicted[test]
            ):
                output.append({
                    "nfl_id": pid, "route": route, "year": year,
                    "model": model_name, "sqerr": float((truth - prediction) ** 2),
                })
    result = pd.DataFrame(output)
    if result.empty or not np.isfinite(result.sqerr).all():
        raise ValueError("Three-route evaluation produced no finite held-out predictions")
    return result


def summarize(predictions: pd.DataFrame, bootstrap_reps=10000, seed=42) -> pd.DataFrame:
    player = predictions.groupby(["year", "nfl_id", "model"], as_index=False).sqerr.mean()
    paired = player.pivot(index=["year", "nfl_id"], columns="model", values="sqerr").dropna()
    if not {"base", "matched"}.issubset(paired.columns) or paired.empty:
        raise ValueError("No paired held-out player predictions for both models")

    pooled_delta = (paired.base - paired.matched).to_numpy()
    rng = np.random.default_rng(seed)
    sampled = pooled_delta[rng.integers(0, len(pooled_delta),
                                         size=(bootstrap_reps, len(pooled_delta)))].mean(axis=1)
    lower, upper = np.quantile(sampled, [0.025, 0.975])

    rows = []
    for year, subset in paired.groupby(level="year"):
        for model in ["base", "matched"]:
            values = subset[model].to_numpy()
            rows.append({"scope": "held_out_draft_class", "year": int(year),
                         "model": model, "players": len(values),
                         "rmse_yards": float(np.sqrt(values.mean()))})
    for model in ["base", "matched"]:
        rows.append({"scope": "pooled_player_weighted", "year": "all",
                     "model": model, "players": len(paired),
                     "rmse_yards": float(np.sqrt(paired[model].mean()))})
    rows.append({"scope": "paired_player_bootstrap", "year": "all",
                 "model": "matched_minus_base_mse_gain", "players": len(paired),
                 "mse_gain": float(pooled_delta.mean()),
                 "ci_lower": float(lower), "ci_upper": float(upper)})
    return pd.DataFrame(rows)


def run(permutations=199):
    source = pd.read_csv(O / "route_specific_cohort.csv")
    cohort = prepare_cohort(source)
    predictions = evaluate(cohort)
    summary = summarize(predictions)
    observed = summary.loc[
        summary.scope == "paired_player_bootstrap", "mse_gain"
    ].iloc[0]

    null = []
    for seed in range(permutations):
        shuffled = evaluate(cohort, seed=seed)
        paired = shuffled.groupby(["nfl_id", "model"]).sqerr.mean().unstack()
        null.append(float((paired.base - paired.matched).mean()))
    p_value = (1 + sum(value >= observed for value in null)) / (1 + len(null))
    summary["permutation_p_value"] = np.nan
    summary.loc[summary.scope == "paired_player_bootstrap", "permutation_p_value"] = p_value
    summary["retained_routes"] = ",".join(ROUTES)
    summary["excluded_mapping"] = "CURL_ROUTE_RIGHT to HITCH"
    summary["permutations"] = permutations
    summary.to_csv(O / "route_taxonomy_no_curl_sensitivity.csv", index=False)
    print("CURL-to-HITCH sensitivity (HITCH rows excluded)")
    print("Eligible receivers:", cohort.nfl_id.nunique())
    print("Eligible player-route rows:", len(cohort))
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    run()
