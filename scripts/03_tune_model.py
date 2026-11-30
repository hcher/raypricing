"""Step 3: tune a LightGBM demand model with Ray Tune, then test on March.

What to look for:
  * Tune's status table: ~5 trials RUNNING at once (2 CPUs each = 10 CPUs).
  * Many trials end with fewer rounds than others -> ASHA stopped them early.
  * Final March metrics vs. naive baselines (lag-1h / 24h / 168h). The model
    should clearly beat them; otherwise a model-driven surge policy is pointless.
"""
import json
import time

import pandas as pd
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler

from raypricing import FEATURES_DIR, RESULTS_DIR
from raypricing.model import (FEATURES, MAX_ROUNDS, REPORT_EVERY, SEARCH_SPACE,
                              TUNE_VALID_START, fit_final, load_features,
                              metrics, train_trial)

NUM_TRIALS = 40

if __name__ == "__main__":
    df = load_features(FEATURES_DIR / "zone_hour")
    train_all = df[df.split == "train"]
    test = df[df.split == "test"]
    tune_train = train_all[train_all.hour < TUNE_VALID_START]
    tune_valid = train_all[train_all.hour >= TUNE_VALID_START]
    print(f"Tune train {len(tune_train):,} rows (Jan 1-Feb 15) | tune valid {len(tune_valid):,} "
          f"(Feb 16-29) | final test {len(test):,} (March)")

    ray.init()
    scheduler = ASHAScheduler(time_attr="training_iteration",   # 1 unit = 1 report = 25 rounds
                              max_t=MAX_ROUNDS // REPORT_EVERY,
                              grace_period=4,                    # every trial gets >=100 rounds
                              reduction_factor=3)                # keep top ~1/3 at each rung
    trainable = tune.with_resources(
        tune.with_parameters(train_trial, train_df=tune_train, valid_df=tune_valid),
        {"cpu": 2})
    tuner = tune.Tuner(
        trainable,
        param_space=SEARCH_SPACE,
        tune_config=tune.TuneConfig(metric="val_mae", mode="min", num_samples=NUM_TRIALS,
                                    scheduler=scheduler, max_concurrent_trials=5),
        run_config=tune.RunConfig(name="demand_lgbm", storage_path=str(RESULTS_DIR / "tune"),
                                  verbose=1),
    )
    t0 = time.perf_counter()
    results = tuner.fit()
    tune_secs = time.perf_counter() - t0
    ray.shutdown()

    # ---- summarize trials ----
    tdf = results.get_dataframe(filter_metric="val_mae", filter_mode="min")
    tdf = tdf.rename(columns=lambda c: c.replace("config/", ""))
    cols = ["val_mae", "best_iter", "rounds", "objective", "learning_rate", "num_leaves",
            "min_data_in_leaf", "time_total_s"]
    tdf = tdf[cols].sort_values("val_mae")
    tdf.to_csv(RESULTS_DIR / "tune_trials.csv", index=False)
    print(f"\n=== Ray Tune: {NUM_TRIALS} trials in {tune_secs:.0f}s ===")
    print(f"Trials stopped early by ASHA (<{MAX_ROUNDS} rounds and not converged): "
          f"{(tdf.rounds < 200).sum()} ran <200 rounds")
    print(f"Sum of trial times: {tdf.time_total_s.sum():.0f}s -> {tdf.time_total_s.sum() / tune_secs:.1f}x parallel")
    print("\nTop 5 trials:")
    print(tdf.head(5).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nBest MAE by objective:", tdf.groupby("objective").val_mae.min().round(2).to_dict())

    best = results.get_best_result(metric="val_mae", mode="min", scope="all")
    best_cfg, best_iter = best.config, int(best.metrics["best_iter"])
    print(f"\nBest config: {best_cfg}\nBest iteration: {best_iter}")
    (RESULTS_DIR / "best_config.json").write_text(
        json.dumps({"config": best_cfg, "rounds": best_iter}, indent=2))

    # ---- final model: retrain on all of Jan-Feb, evaluate on untouched March ----
    model = fit_final(best_cfg, rounds=best_iter, train_df=train_all)
    model.save_model(str(RESULTS_DIR / "demand_model.txt"))
    test = test.assign(pred=model.predict(test[FEATURES]).clip(min=0))
    test[["zone", "hour", "rides", "pred"]].assign(zone=lambda d: d.zone.astype(int)) \
        .to_parquet(RESULTS_DIR / "march_predictions.parquet", index=False)

    print("\n=== March test set (never seen during tuning) ===")
    rows = {"LightGBM (tuned)": metrics(test.rides, test.pred),
            "Naive: same hour last week": metrics(test.rides, test.rides_lag_168h),
            "Naive: same hour yesterday": metrics(test.rides, test.rides_lag_24h),
            "Naive: previous hour": metrics(test.rides, test.rides_lag_1h)}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))

    imp = pd.Series(model.feature_importance("gain"), index=FEATURES)
    print("\nFeature importance (share of gain):")
    print((imp / imp.sum()).sort_values(ascending=False).round(3).to_string())
