"""Step 2: build zone x hour demand features with Ray Data.

What to look for:
  * Ray Data's progress bars: one per operator (ReadParquet->MapBatches, Aggregate, MapGroups, Write).
  * The "stats" block at the end: wall time per operator and how many tasks/blocks each used.
  * Validation: total rides in the feature table must equal the raw trip count from Step 1 (60,303,866).
"""
import glob
import shutil
import time

import pandas as pd
import ray

from raypricing import FEATURES_DIR, RAW_DIR
from raypricing.features import build_features

OUT = FEATURES_DIR / "zone_hour"

if __name__ == "__main__":
    ray.init()
    shutil.rmtree(OUT, ignore_errors=True)
    raw = sorted(glob.glob(str(RAW_DIR / "fhvhv_tripdata_2024-0*.parquet")))

    t0 = time.perf_counter()
    feats = build_features(raw, str(OUT))
    elapsed = time.perf_counter() - t0
    print("\n=== Ray Data execution stats ===")
    print(feats.stats())
    ray.shutdown()

    # ---- validate with plain pandas (independent of Ray) ----
    df = pd.read_parquet(OUT).sort_values(["zone", "hour"])
    print("\n=== Validation ===")
    print(f"Pipeline wall time      : {elapsed:.1f}s")
    print(f"Rows                    : {len(df):,}  (zones {df.zone.nunique()} x hours {df.hour.nunique()})")
    print(f"Total rides             : {int(df.rides.sum()):,}  (raw trips: 60,303,866)")
    print(f"Total dropoffs in window: {int(df.dropoffs.sum()):,}")
    print(f"Zone-hours with 0 rides : {(df.rides == 0).mean():.1%}")
    print(f"Split rows              : {df.split.value_counts().to_dict()}")
    print(f"Columns                 : {list(df.columns)}")

    per_zone = df.groupby("zone").rides.sum().sort_values(ascending=False)
    lookup = pd.read_csv(RAW_DIR / "taxi_zone_lookup.csv").set_index("LocationID")
    print("\nBusiest 5 zones (3 months):")
    for z, n in per_zone.head(5).items():
        print(f"  {z:>3} {lookup.loc[z, 'Zone']:<32} {int(n):>9,}")
    print(f"Quietest zone: {per_zone.index[-1]} {lookup.loc[per_zone.index[-1], 'Zone']} -> {int(per_zone.iloc[-1]):,} rides")
    print(f"Skew: busiest zone has {per_zone.iloc[0] / per_zone.median():.0f}x the rides of the median zone")

    ex = df[(df.zone == 132) & (df.hour == "2024-03-15 18:00")]
    print("\nSample row - JFK Airport (zone 132), Fri 2024-03-15 18:00:")
    print(ex.T.to_string(header=False))
