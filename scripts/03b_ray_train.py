"""Step 3b: train ONE LightGBM model data-parallel across workers with Ray Train.

Ray Tune (Step 3) = many independent models, each on all data   -> find settings
Ray Train (here)  = one model, data split across N workers that  -> train faster /
                    exchange histograms every tree                  on more data

Every run trains the same model (best Tune config, same #trees, Jan-Feb data)
and is scored on March, so we compare time AND accuracy.

What to look for:
  * time vs. #workers (does splitting 380k rows actually help?)
  * worker-side breakdown: data loading vs. LightGBM training
  * March MAE: shuffled shards should match single-process; zone-sorted shards may not
"""
import json
import tempfile
import time

import lightgbm as lgb
import pandas as pd
import ray
import ray.train
from ray.train import Checkpoint, RunConfig, ScalingConfig
from ray.train.lightgbm import LightGBMTrainer, get_network_params

from raypricing import FEATURES_DIR, RESULTS_DIR
from raypricing.model import FEATURES, TARGET, lgb_params, load_features, metrics

CPUS_PER_WORKER = 2
BEST = json.loads((RESULTS_DIR / "best_config.json").read_text())


def to_lgb_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Zone as plain int + explicit categorical_feature: identical encoding on every
    worker (a pandas Categorical could get different codes per shard)."""
    return df[FEATURES + [TARGET]].assign(zone=lambda d: d["zone"].astype(int))


def train_fn_per_worker(config: dict) -> None:
    """Runs on EVERY worker at the same time, each on its own shard of rows."""
    ctx = ray.train.get_context()
    t0 = time.perf_counter()
    shard = ray.train.get_dataset_shard("train").materialize().to_pandas()
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    dtrain = lgb.Dataset(shard[FEATURES], shard[TARGET], categorical_feature=["zone"])
    params = {**lgb_params(config["lgb"], threads=CPUS_PER_WORKER),
              "tree_learner": "data_parallel",   # workers merge histograms each split
              "pre_partition": True,             # "my rows are my shard" (Ray split them)
              **get_network_params()}            # addresses/ports of the other workers
    booster = lgb.train(params, dtrain, num_boost_round=config["rounds"])
    t_train = time.perf_counter() - t0

    metrics_out = {"rows_on_worker": len(shard), "zones_on_worker": shard.zone.nunique(),
                   "load_s": t_load, "train_s": t_train}
    # ray.train.report is collective: every worker calls it; only rank 0 attaches the model.
    if ctx.get_world_rank() == 0:
        with tempfile.TemporaryDirectory() as d:
            booster.save_model(f"{d}/model.txt")
            ray.train.report(metrics_out, checkpoint=Checkpoint.from_directory(d))
    else:
        ray.train.report(metrics_out)


def run_ray_train(train_df: pd.DataFrame, n_workers: int, label: str):
    trainer = LightGBMTrainer(
        train_fn_per_worker,
        train_loop_config={"lgb": BEST["config"], "rounds": BEST["rounds"]},
        datasets={"train": ray.data.from_pandas(train_df)},
        scaling_config=ScalingConfig(num_workers=n_workers,
                                     resources_per_worker={"CPU": CPUS_PER_WORKER}),
        run_config=RunConfig(name=f"lgbm_{label}", storage_path=str(RESULTS_DIR / "train")),
    )
    t0 = time.perf_counter()
    result = trainer.fit()
    wall = time.perf_counter() - t0
    with result.checkpoint.as_directory() as d:
        booster = lgb.Booster(model_file=f"{d}/model.txt")
    return booster, wall, result.metrics


def run_plain(train_df: pd.DataFrame, threads: int):
    t0 = time.perf_counter()
    dtrain = lgb.Dataset(train_df[FEATURES], train_df[TARGET], categorical_feature=["zone"])
    booster = lgb.train(lgb_params(BEST["config"], threads), dtrain,
                        num_boost_round=BEST["rounds"])
    return booster, time.perf_counter() - t0


if __name__ == "__main__":
    df = load_features(FEATURES_DIR / "zone_hour")
    train_sorted = to_lgb_frame(df[df.split == "train"])                  # sorted by zone, hour
    train_shuffled = train_sorted.sample(frac=1.0, random_state=0).reset_index(drop=True)
    test = to_lgb_frame(df[df.split == "test"])
    print(f"Train rows {len(train_sorted):,} | test rows {len(test):,} | "
          f"{BEST['rounds']} trees, config from Tune")

    rows = []

    def score(label, booster, wall, extra=None):
        pred = booster.predict(test[FEATURES]).clip(min=0)
        m = metrics(test[TARGET], pred)
        rows.append({"run": label, "wall_s": wall, "March_MAE": m["MAE"],
                     "March_WAPE": m["WAPE"], **(extra or {})})
        print(f"  -> {label}: {wall:.1f}s, March MAE {m['MAE']:.3f}")

    print("\nPlain LightGBM (no Ray):")
    for threads in (CPUS_PER_WORKER, 8):
        b, w = run_plain(train_shuffled, threads)
        score(f"plain, 1 process, {threads} threads", b, w)

    ray.init()
    print("\nRay Train (data-parallel):")
    for n in (1, 2, 4):
        b, w, m = run_ray_train(train_shuffled, n, f"{n}w_shuffled")
        score(f"Ray Train, {n} worker(s), shuffled", b, w,
              {"rank0_rows": m["rows_on_worker"], "rank0_zones": m["zones_on_worker"],
               "rank0_load_s": m["load_s"], "rank0_train_s": m["train_s"]})
    # Deliberately bad: shards are contiguous zone ranges. Record a crash instead of dying.
    try:
        b, w, m = run_ray_train(train_sorted, 4, "4w_sorted")
        score("Ray Train, 4 workers, SORTED by zone", b, w,
              {"rank0_rows": m["rows_on_worker"], "rank0_zones": m["zones_on_worker"],
               "rank0_load_s": m["load_s"], "rank0_train_s": m["train_s"]})
    except Exception as e:  # noqa: BLE001
        print(f"  -> SORTED run FAILED: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
        rows.append({"run": "Ray Train, 4 workers, SORTED by zone", "wall_s": float("nan"),
                     "March_MAE": float("nan"), "March_WAPE": float("nan")})
    ray.shutdown()

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "ray_train_comparison.csv", index=False)
    print("\n=== Same model, different ways to train it ===")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
