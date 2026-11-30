"""Step 1: sanity-check the downloaded HVFHV files (no Ray yet - plain pyarrow).

Checks:
  * row count + schema per file (read from Parquet footer, no full load)
  * which ride-hail company each trip belongs to (hvfhs_license_num)
  * timestamps fall inside the expected month
  * how often request_datetime / on_scene_datetime are present -> can we
    measure real rider wait time = on_scene - request?
"""
import glob

import pyarrow.compute as pc
import pyarrow.parquet as pq

COMPANIES = {"HV0002": "Juno", "HV0003": "Uber", "HV0004": "Via", "HV0005": "Lyft"}
COLS = ["hvfhs_license_num", "request_datetime", "on_scene_datetime",
        "pickup_datetime", "PULocationID", "base_passenger_fare", "trip_miles"]

files = sorted(glob.glob("data/raw/fhvhv_tripdata_*.parquet"))
first = pq.ParquetFile(files[0])
print("Columns:", ", ".join(first.schema_arrow.names), "\n")

total = 0
for f in files:
    meta = pq.ParquetFile(f).metadata
    t = pq.read_table(f, columns=COLS)          # only the columns we need
    n = t.num_rows
    total += n
    wait_min = pc.divide(pc.cast(pc.subtract(t["on_scene_datetime"], t["request_datetime"]),
                                 "int64"), 60_000_000)  # us -> minutes
    valid = pc.and_(pc.is_valid(wait_min), pc.and_(pc.greater_equal(wait_min, 0),
                                                   pc.less(wait_min, 60)))
    w = pc.filter(wait_min, valid)
    comp = {COMPANIES.get(r["values"], r["values"]): r["counts"]
            for r in pc.value_counts(t["hvfhs_license_num"]).to_pylist()}
    print(f"{f.split('/')[-1]}")
    print(f"  rows             : {n:,}   (row groups: {meta.num_row_groups})")
    print(f"  pickup range     : {pc.min(t['pickup_datetime'])} .. {pc.max(t['pickup_datetime'])}")
    print(f"  companies        : {comp}")
    print(f"  zones (PU)       : {len(pc.unique(t['PULocationID']))} distinct")
    print(f"  on_scene present : {pc.sum(pc.is_valid(t['on_scene_datetime'])).as_py() / n:.1%}")
    print(f"  valid wait 0-60m : {len(w) / n:.1%}  | median {pc.approximate_median(w).as_py():.1f} min,"
          f" p90 {pc.quantile(w, 0.9)[0].as_py():.1f} min")
    print(f"  median fare      : ${pc.approximate_median(t['base_passenger_fare']).as_py():.2f},"
          f" median miles {pc.approximate_median(t['trip_miles']).as_py():.2f}\n")

print(f"TOTAL rows: {total:,}")
