# raypricing — step log

Each step lists what was run, what Ray concept it shows, and how to verify it yourself.

Run everything with the project env:

```bash
conda activate raypricing        # or use ~/miniconda3/envs/raypricing/bin/python
cd ~/Documents/raypricing
```

## Decisions

| Choice | Value |
|---|---|
| Dataset | NYC TLC HVFHV (Uber/Lyft), Jan–Mar 2024 |
| Weather | not used |
| Python | conda env `raypricing`, Python 3.11 |
| Machine | Apple M5, 10 cores (4 performance + 6 efficiency), 16 GB RAM |

---

## Step 0 — Environment + Ray smoke test ✅

**Installed:** ray 2.60.1 (`data`, `tune`, `default` extras; `default` provides the dashboard), lightgbm 4.7.0, pyarrow 26.0.1, pandas 3.1.1, numpy, matplotlib.
**Gotcha:** on macOS, LightGBM needs `libomp`. It was installed into the env with `conda install -n raypricing -c conda-forge llvm-openmp`.

**Ray concepts**
- `ray.init()` starts a local cluster: a head process, a dashboard on http://127.0.0.1:8265, and worker processes.
- `@ray.remote` makes a function a *task*. `f.remote(x)` returns at once with an `ObjectRef` (a reference to the future result). `ray.get(refs)` waits for the results.

**Run:** `python scripts/00_smoke_test.py`

**Observed**
- Ray sees `CPU: 10`, `object_store_memory: 2 GiB` (Ray caps the object store at 2 GiB on macOS, which matters in Step 5).
- 8 tasks ran in 8 different PIDs; 8 × 1 s of sleep finished in 1.55 s of wall time.

**Verify yourself:** the PIDs differ, and the wall time is far below 8 s.

---

## Step 1 — Download + inspect raw data ✅

**Downloaded** from `https://d37ci6vzurychx.cloudfront.net/trip-data/` into `data/raw/`:

| File | Size | Rows |
|---|---|---|
| fhvhv_tripdata_2024-01.parquet | 451 MB | 19,663,930 |
| fhvhv_tripdata_2024-02.parquet | 441 MB | 19,359,148 |
| fhvhv_tripdata_2024-03.parquet | 484 MB | 21,280,788 |
| **Total** | 1.38 GB | **60,303,866** |

Also downloaded `taxi_zone_lookup.csv`, which maps 265 zone IDs to names and boroughs.

**Run:** `python scripts/01_inspect_data.py` (plain pyarrow, about 16 s)

**Findings**
- Pickup timestamps fall inside each file's month, so the dates are clean. There are about 262 pickup zones.
- Only Uber (~73%) and Lyft (~27%) appear. Juno and Via have shut down.
- **Wait time** (`on_scene - request`) is available only for Uber trips (Uber 100%, Lyft 0.2%). Median 2 min, p90 6 min. These are whole minutes because the script rounds down.
  → We calibrate the simulator's wait-time model on Uber trips only.
- Median fare is about $18–19 and median distance about 2.9 miles. These will be the base price in the simulator.
- Each file has about 19–21 Parquet row groups (blocks of ~1M rows). Ray Data will use these as units of parallel work in Step 2.

**Verify yourself:** run the script and compare the row counts to the table above.

---

## Step 2 — Feature pipeline with Ray Data ✅

**Code:** `src/raypricing/features.py`, run with `python scripts/02_build_features.py`.
**Output:** `data/features/zone_hour/` (Parquet directory)

**Pipeline (each line is a Ray Data operator)**
1. `read_parquet` reads 8 of the 24 columns.
2. `map_batches(partial_aggregate)` runs inside each worker and reduces about 6M trips per block to per-(zone, hour) **sums and counts**, giving 1.12M partial rows in total. Only these partials are shuffled between workers, not 60M trips.
3. `groupby(zone, hour).aggregate(Sum…)` combines the partials into 558,620 zone-hour rows.
4. `groupby(zone).map_groups(add_zone_features)` handles one zone per call: it fills hours with no rides with 0 and adds calendar features and lags.
5. `write_parquet` saves the result.

**Decisions:** supply = dropoffs in the zone during the previous hour; split = train Jan–Feb (378,720 rows), test March (195,672 rows).

**Features:** `hour_of_day, day_of_week, is_weekend, is_holiday, rides_lag_{1,2,24,168}h, rides_roll24_mean, supply_prev_hour_dropoffs`. Target = `rides`. Also kept: `avg_fare`, `avg_wait_s` (Uber only), and `dropoffs`. All lags look only backward, so no information from the hour being predicted leaks into its features.

**Validation (checked with plain pandas, separately from Ray)**
- 574,392 rows = 263 zones × 2,184 hours
- Total rides = **60,303,866**, exactly equal to the raw trip count from Step 1 ✔
- Dropoffs = 60,297,661. The 6,205 dropoffs that fall after Mar 31 23:59 are excluded.
- 4.4% of zone-hours have 0 rides. Zone 104 (Governor's Island) has only dropoffs.
- Busiest zones: LaGuardia 1.07M, JFK 1.06M, East Village 0.84M. The busiest zone has 6× the median zone's rides, which is **data skew** for Step 5.
- Example: JFK, Fri 15 Mar 18:00 → 652 rides, avg fare $81.82, avg wait 3.9 min.

**Ray observations (from `ds.stats()`)**
- Wall time 16–19 s in total, including roughly 5 s of Ray startup.
- Read + partial aggregation: **10 tasks, 16.7 s of compute in 5.0 s of wall time → ~3.3× parallel**. Task times ranged from 0.75 to 2.86 s, so the blocks were uneven.
- The shuffle and per-zone steps take about 1 s each, because the partials are small.

---

## Step 3 — Demand model + Ray Tune ✅

**Code:** `src/raypricing/model.py`, run with `python scripts/03_tune_model.py`. The full log is in `results/03_tune_log.txt`.
**Outputs:** `results/demand_model.txt` (LightGBM model), `results/march_predictions.parquet`, `results/tune_trials.csv`

**Ray concepts**
- **Ray Tune** runs many training *trials* with different hyperparameters in parallel: 5 at a time × 2 CPUs.
- `tune.with_parameters` puts the training data in the **object store once**; every trial reads that shared copy.
- **ASHA** scheduler: each trial reports its validation MAE every 25 rounds. At 100, 300 and 900 rounds, only trials in the top ~1/3 among those reaching that point continue.

**Setup:** forecast 1 hour ahead. Tune trains on Jan 1–Feb 15 and validates on Feb 16–29. The best settings are retrained on all of Jan–Feb and tested on **March, which was never seen during tuning**.

**Bug hit and fixed:** every trial first failed with `pandas dtypes must be int, float or bool`. pandas loads Parquet ints as `int64[pyarrow]`, which LightGBM rejects; `load_features` now casts them to `float64`.

**Results**
- 40 trials in 75 s. The trials' run times add up to 250 s, so **3.3× parallel**. It's below 5× because of trial startup overhead and the efficiency cores.
- **27 of 40 trials were stopped by ASHA before 200 rounds.**
- Squared-error regression (val MAE 10.99) beat Poisson (11.35).
- Best: lr 0.125, 74 leaves, min_data_in_leaf 62. Best iteration 999, which is the 1000-round cap, so more rounds might help a little.

| March test | MAE | RMSE | WAPE |
|---|---|---|---|
| **LightGBM (tuned)** | **11.69** | **23.23** | **10.8%** |
| Naive: same hour last week | 17.48 | 35.78 | 16.1% |
| Naive: previous hour | 21.72 | 39.20 | 20.0% |
| Naive: same hour yesterday | 28.46 | 60.55 | 26.2% |

The model has about 33% less error than the best naive rule. Most of its signal comes from the previous hour's demand (86% of gain), then the same hour last week (8%).

---

## Step 3b — Same model, data-parallel with Ray Train ✅

**Code:** `scripts/03b_ray_train.py`. Log in `results/03b_ray_train_log.txt`; table in `results/ray_train_comparison.csv`.
**Setup:** Tune's best settings (`results/best_config.json`), 999 trees, all of Jan–Feb (378,720 rows), scored on March. Each Ray Train worker uses 2 CPUs.

**Ray concepts**
- **Ray Train** trains *one* model on *N* workers. Ray Data splits the rows into one shard per worker.
- LightGBM `tree_learner="data_parallel"`: each worker builds feature histograms from its own rows. The workers merge the histograms over local sockets for every split, so they all grow the same tree. `get_network_params()` gives each worker the other workers' addresses.
- `ray.train.report` is *collective*: every worker must call it, and only rank 0 attaches the model checkpoint.

| Run | Wall s | Rank-0 train s | March MAE |
|---|---|---|---|
| Plain LightGBM, 2 threads | **12.4** | – | 11.708 |
| Plain LightGBM, 8 threads | 16.0 | – | 11.708 |
| Ray Train, 1 worker, shuffled | 24.9 | 12.3 | 11.708 |
| Ray Train, 2 workers, shuffled | 27.9 | 13.4 | 11.674 |
| Ray Train, 4 workers, shuffled | 31.5 | 19.2 | 11.701 |
| Ray Train, 4 workers, **sorted by zone** | **crashed** (2 of 2 runs) | – | – |

**Findings**
- **1 worker = plain LightGBM plus ~12.5 s of overhead.** Training time (12.3 s) and MAE (11.708) are identical; the overhead is starting the worker group, ~3.6 s of data loading, and checkpointing.
- **More workers made training slower** (12.3 → 13.4 → 19.2 s), even though each worker had fewer rows. At 380k rows, computing histograms is cheap, so merging them over the network for every split costs more than it saves.
- Plain LightGBM is also slower on 8 threads than on 2: the work per tree is too small to share well, and the extra threads land on efficiency cores.
- The MAE changes slightly with the number of workers (11.674–11.708). Value buckets are computed from samples of the shards, so the model differs a little but isn't worse.
- **Shards sorted by zone crash LightGBM with a native Bus error** in `DataParallelTreeLearner::BeforeTrain`, reproducibly. I had predicted lower accuracy rather than a crash. Likely cause, **not verified**: each worker sees a disjoint set of zone categories, so the workers' categorical value buckets disagree, while data-parallel mode assumes they match. Lesson: **shuffle before sharding.**
- **Conclusion:** at this data size Ray Train doesn't pay off. The Step 3 setup (Tune running many single-process trials) is the right tool here.

---

## Step 4 — Surge policies + marketplace simulator, 24k Ray tasks ✅

**Code:** `src/raypricing/simulator.py` (pure numpy policies and simulator), run with `scripts/04_backtest.py`.
**Outputs:** `results/backtest_summary.csv`, `backtest_sensitivity.csv`, `sim_calibration.json`, `backtest_runs.parquet` (one row per task). Log in `results/04_backtest_log.txt`.

**Simulator (per policy × day × zone, stepping hour by hour)**

| Quantity | Formula | Source |
|---|---|---|
| Drivers before surge | S₀ = k × previous-hour dropoffs | k = **1.756**, set so that with no surge 95% of riders get a ride in **February** |
| Riders at price m | D = real rides × m^−0.5 | demand elasticity 0.5 (assumption) |
| Drivers at price m | S = S₀ × m^0.3 | supply elasticity 0.3 (assumption) |
| Completed trips | T = min(D, S) | D − T riders are *unserved* |
| Revenue | T × base fare × m | base fare = Feb median per (zone, hour of day); median $20.84 |
| Wait | zone base wait × (D/S)^0.114 | fitted on Feb Uber waits with a separate baseline per zone; median base 204 s |

Data check behind this: across the city, Feb rides ÷ previous-hour dropoffs = 1.00. Real median Uber wait rises only from 177 s to 220 s as riders per driver goes from below 0.5 to above 4, so the fitted wait curve is shallow.

**Policies.** Each uses only information available before the hour starts.
- `fixed`: always 1.0×.
- `ratio_rule` (reactive): m = (last hour's rides ÷ S₀)^(1/(0.5+0.3)), limited to 1.0–2.5× in steps of 0.1.
- `model_driven` (predictive): the same formula with the **LightGBM forecast** in place of last hour's rides. Because the formula is shared, the gap between these two policies isolates the value of forecasting.

**Ray fan-out:** 3 policies × 31 days × 261 zones = **24,273 tasks**, one `simulate_task.remote(...)` each.

| | Wall time | Per simulation |
|---|---|---|
| Serial Python loop | **0.47 s** | 19 µs |
| Ray, 24,273 tasks on 10 CPUs | 4.58 s | 188 µs |

`serial == Ray: True`, so the results are identical. **Ray is about 10× slower here**: each task does ~20 µs of work but costs ~190 µs to schedule, send and collect. This is the bottleneck addressed in Step 5.

**Results: March 2024 (k calibrated for 95% completion)**

| | fixed 1.0× | ratio rule | model-driven |
|---|---|---|---|
| Completed trips | 20.21M | 20.25M (+0.18%) | **20.37M (+0.80%)** |
| Revenue | $480.1M | $502.1M (+4.6%) | **$518.2M (+7.9%)** |
| Unserved riders | 1.07M | 0.63M | **0.29M (−73%)** |
| Priced out (riders lost because of the higher price) | 0 | 0.40M | 0.62M |
| Avg wait (completed trips) | 185.8 s | 185.5 s | 185.3 s |
| Avg multiplier / zone-hours surging | 1.00 / 0% | 1.03 / 10.5% | 1.06 / 14.2% |

- The fixed policy serves 94.97% of riders in March, against the 95% target set in Feb, so the calibration carries over from Feb to March ✔.
- Most of the gain is on weekdays (+146k trips for model vs fixed); weekends gain +16k.
- **Sensitivity check:** k calibrated for 90%, 95% and 98% no-surge completion. The ranking **model > ratio > fixed holds in every case**; the model's revenue gain over fixed shrinks from +15.2% to +7.9% to +3.3% as drivers become more plentiful.
- **Example trace** (the script picks it automatically): JFK, Sun 17 Mar, 2 am. Demand is falling after midnight. The ratio rule reacts to last hour's 203 riders and surges to 2.5×, serving 40 trips. The forecast (75) predicts the drop, so the model charges 1.0× and serves all 64. At 1 am both policies overestimated demand and surged when drivers were sufficient, so surge pricing can also lose trips.

**Caveats**
- The elasticities are assumptions.
- Supply is an estimate based on dropoffs, and drivers don't move between zones in the simulator.
- Historical rides already reflect Uber's and Lyft's real surge pricing.
- Revenue is gross bookings, before the drivers' share.
- The wait curve is shallow, so wait differences are small.
