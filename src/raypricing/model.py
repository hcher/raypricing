"""Demand model: LightGBM forecasting rides per (zone, hour), tuned with Ray Tune.

Forecast setup: 1 hour ahead. At hour t we know everything up to t-1 (lags,
previous-hour dropoffs) plus the calendar for t, and predict rides at t.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from ray import tune

FEATURES = ["zone", "hour_of_day", "day_of_week", "is_weekend", "is_holiday",
            "rides_lag_1h", "rides_lag_2h", "rides_lag_24h", "rides_lag_168h",
            "rides_roll24_mean", "supply_prev_hour_dropoffs"]
TARGET = "rides"
TUNE_VALID_START = pd.Timestamp("2024-02-16")   # inner validation for tuning
REPORT_EVERY = 25                                # boosting rounds per Tune report
MAX_ROUNDS = 1000

SEARCH_SPACE = {
    "objective": tune.choice(["poisson", "regression"]),
    "learning_rate": tune.loguniform(0.02, 0.2),
    "num_leaves": tune.lograndint(15, 256),
    "min_data_in_leaf": tune.lograndint(10, 500),
    "feature_fraction": tune.uniform(0.6, 1.0),
    "bagging_fraction": tune.uniform(0.6, 1.0),
    "lambda_l2": tune.loguniform(1e-3, 10.0),
}


def load_features(path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["hour"] = pd.to_datetime(df["hour"])
    # Parquet -> pandas gives Arrow-backed ints (int64[pyarrow]); LightGBM needs
    # plain numpy dtypes. float64 also lets missing lags be NaN.
    num = [c for c in df.columns if c not in ("hour", "zone", "split")]
    df[num] = df[num].astype("float64")
    df["zone"] = pd.Categorical(df["zone"], categories=sorted(df["zone"].unique()))
    return df.sort_values(["zone", "hour"], ignore_index=True)


def lgb_params(config: dict, threads: int) -> dict:
    return {**config, "metric": "l1", "bagging_freq": 1, "num_threads": threads,
            "verbosity": -1, "seed": 42}


def train_trial(config: dict, train_df: pd.DataFrame, valid_df: pd.DataFrame) -> None:
    """One Ray Tune trial. Runs in its own Ray worker process.

    train_df / valid_df arrive via tune.with_parameters -> they were put in the
    Ray object store ONCE and every trial reads the same shared copy.
    """
    dtrain = lgb.Dataset(train_df[FEATURES], train_df[TARGET], free_raw_data=False)
    dvalid = lgb.Dataset(valid_df[FEATURES], valid_df[TARGET], reference=dtrain)
    best = {"mae": np.inf, "iter": 0}

    def report_to_tune(env: lgb.callback.CallbackEnv) -> None:
        mae = env.evaluation_result_list[0][2]
        if mae < best["mae"]:
            best.update(mae=mae, iter=env.iteration + 1)
        if (env.iteration + 1) % REPORT_EVERY == 0:
            # ASHA looks at these reports and may stop this trial here.
            tune.report({"val_mae": best["mae"], "best_iter": best["iter"],
                         "rounds": env.iteration + 1})

    lgb.train(lgb_params(config, threads=2), dtrain, num_boost_round=MAX_ROUNDS,
              valid_sets=[dvalid],
              callbacks=[report_to_tune, lgb.early_stopping(50, verbose=False)])


def fit_final(config: dict, rounds: int, train_df: pd.DataFrame, threads: int = 10) -> lgb.Booster:
    dtrain = lgb.Dataset(train_df[FEATURES], train_df[TARGET])
    return lgb.train(lgb_params(config, threads), dtrain, num_boost_round=rounds)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ok = ~np.isnan(pred)
    y, pred = y[ok], pred[ok]
    return {"MAE": np.mean(np.abs(y - pred)),
            "RMSE": np.sqrt(np.mean((y - pred) ** 2)),
            "WAPE": np.sum(np.abs(y - pred)) / np.sum(y)}   # % of total rides mis-predicted
