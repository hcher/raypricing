"""Feature pipeline: raw HVFHV trips -> demand/supply features per (zone, hour).

Pipeline (each arrow is a Ray Data operator; blocks of data flow through it in
parallel across worker processes):

  read_parquet (6 of 24 columns)
    -> map_batches(partial_aggregate)   # each block: ~1M trips -> ~100k partial rows
    -> groupby(zone, hour).aggregate    # shuffle partials, sum them -> 1 row per zone-hour
    -> groupby(zone).map_groups(...)    # per zone: fill missing hours, add lags
    -> write_parquet
"""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import ray
from ray.data.aggregate import Sum

READ_COLS = ["hvfhs_license_num", "request_datetime", "on_scene_datetime",
             "pickup_datetime", "dropoff_datetime", "PULocationID",
             "DOLocationID", "base_passenger_fare"]

START = pd.Timestamp("2024-01-01 00:00")
END = pd.Timestamp("2024-03-31 23:00")          # last hour (inclusive)
TRAIN_END = pd.Timestamp("2024-02-29 23:00")     # Jan-Feb train, Mar test
HOLIDAYS = {pd.Timestamp(d).date() for d in
            ["2024-01-01", "2024-01-15", "2024-02-19"]}  # New Year, MLK, Presidents
LAGS = [1, 2, 24, 168]                            # hours


# ---------------------------------------------------------------- stage 1
def partial_aggregate(batch: pa.Table) -> pa.Table:
    """Runs inside a Ray worker on one block of raw trips.

    Collapses the block to one row per (zone, hour) with *sums and counts*
    (not means - means can't be combined across blocks, sums can).
    Pickups and dropoffs are aggregated separately and stacked.
    """
    pu_hour = pc.floor_temporal(batch["pickup_datetime"], unit="hour")
    do_hour = pc.floor_temporal(batch["dropoff_datetime"], unit="hour")

    # Rider wait (seconds) - only Uber reports on_scene_datetime (see Step 1).
    wait = pc.divide(pc.cast(pc.subtract(batch["on_scene_datetime"],
                                         batch["request_datetime"]), pa.int64()),
                     1_000_000.0)
    ok = pc.and_kleene(pc.greater_equal(wait, 0.0), pc.less(wait, 3600.0))
    wait = pc.if_else(ok, wait, None)

    pickups = pa.table({
        "zone": batch["PULocationID"].cast(pa.int32()),
        "hour": pu_hour.cast(pa.timestamp("us")),
        "rides": pa.array([1] * batch.num_rows, pa.int64()),
        "fare": batch["base_passenger_fare"].cast(pa.float64()),
        "wait": wait,
        "wait_n": pc.cast(pc.is_valid(wait), pa.int64()),
    }).group_by(["zone", "hour"]).aggregate(
        [("rides", "sum"), ("fare", "sum"), ("wait", "sum"), ("wait_n", "sum")])

    dropoffs = pa.table({
        "zone": batch["DOLocationID"].cast(pa.int32()),
        "hour": do_hour.cast(pa.timestamp("us")),
        "drop": pa.array([1] * batch.num_rows, pa.int64()),
    }).group_by(["zone", "hour"]).aggregate([("drop", "sum")])

    n_pu, n_do = pickups.num_rows, dropoffs.num_rows
    z = lambda n: pa.array([0] * n, pa.int64())
    zf = lambda n: pa.array([0.0] * n, pa.float64())
    out = pa.concat_tables([
        pa.table({"zone": pickups["zone"], "hour": pickups["hour"],
                  "rides": pickups["rides_sum"], "fare_sum": pickups["fare_sum"],
                  "wait_sum": pc.fill_null(pickups["wait_sum"], 0.0),
                  "wait_n": pickups["wait_n_sum"], "dropoffs": z(n_pu)}),
        pa.table({"zone": dropoffs["zone"], "hour": dropoffs["hour"],
                  "rides": z(n_do), "fare_sum": zf(n_do), "wait_sum": zf(n_do),
                  "wait_n": z(n_do), "dropoffs": dropoffs["drop_sum"]}),
    ])
    # Keep only our 3-month window (some dropoffs land on 2024-04-01 00:xx).
    in_range = pc.and_(pc.greater_equal(out["hour"], pa.scalar(START, pa.timestamp("us"))),
                       pc.less_equal(out["hour"], pa.scalar(END, pa.timestamp("us"))))
    return out.filter(in_range)


# ---------------------------------------------------------------- stage 3
def add_zone_features(df: pd.DataFrame) -> pd.DataFrame:
    """Runs inside a Ray worker on ALL hours of ONE zone.

    1. Reindex to the full hourly grid (hours with no rides -> 0).
    2. Add calendar features and lags. Lags only look backwards, so the
       model never sees the hour it is predicting (no leakage).
    """
    zone = int(df["zone"].iloc[0])
    grid = pd.date_range(START, END, freq="h")
    df = (df.assign(hour=pd.to_datetime(df["hour"]))
            .set_index("hour").reindex(grid).rename_axis("hour").reset_index())
    df["zone"] = zone
    for c in ["rides", "fare_sum", "wait_sum", "wait_n", "dropoffs"]:
        df[c] = df[c].fillna(0)

    df["avg_fare"] = (df["fare_sum"] / df["rides"]).where(df["rides"] > 0)
    df["avg_wait_s"] = (df["wait_sum"] / df["wait_n"]).where(df["wait_n"] > 0)

    h = df["hour"]
    df["hour_of_day"] = h.dt.hour
    df["day_of_week"] = h.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = h.dt.date.isin(HOLIDAYS).astype(int)

    for k in LAGS:
        df[f"rides_lag_{k}h"] = df["rides"].shift(k)
    df["rides_roll24_mean"] = df["rides"].shift(1).rolling(24).mean()
    # Supply proxy: drivers freed up in this zone during the previous hour.
    df["supply_prev_hour_dropoffs"] = df["dropoffs"].shift(1)

    df["split"] = (h <= TRAIN_END).map({True: "train", False: "test"})
    return df.drop(columns=["fare_sum", "wait_sum"])


# ---------------------------------------------------------------- driver
def build_features(raw_paths: list[str], out_dir: str) -> ray.data.Dataset:
    ds = ray.data.read_parquet(raw_paths, columns=READ_COLS)
    partials = ds.map_batches(partial_aggregate, batch_format="pyarrow",
                              batch_size=None)   # None = whole block per call
    zone_hour = partials.groupby(["zone", "hour"]).aggregate(
        Sum("rides", alias_name="rides"),
        Sum("fare_sum", alias_name="fare_sum"),
        Sum("wait_sum", alias_name="wait_sum"),
        Sum("wait_n", alias_name="wait_n"),
        Sum("dropoffs", alias_name="dropoffs"),
    )
    features = zone_hour.groupby("zone").map_groups(add_zone_features,
                                                    batch_format="pandas")
    features.write_parquet(out_dir)
    return features
