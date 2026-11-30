# raypricing

A parallel **surge-pricing backtest platform for ride-hailing**, built on [Ray](https://docs.ray.io) and run on **60 million real Uber/Lyft trips** from New York City.

The goal is to answer two questions:

1. *Which surge-pricing policy works best?* Replay real historical days through a marketplace simulator, then compare completed trips, revenue and rider wait times.
2. *How do you make that kind of analysis fast?* Spread every stage across CPU cores with Ray, then measure and profile the speedup.

The project is also written as a **hands-on introduction to Ray**. Each step uses a different part of Ray, explains why, and records what was measured.

> **Status:** Steps 0–4 are done. Step 5 (benchmarking and profiling) is next. A detailed, verifiable log of each step is in [docs/STEPS.md](docs/STEPS.md).

---

## Contents

- [The pipeline at a glance](#the-pipeline-at-a-glance)
- [The data](#the-data)
- [Ray in five ideas](#ray-in-five-ideas)
- [Setup](#setup)
- [Running each step](#running-each-step)
- [Results so far](#results-so-far)
- [Project layout](#project-layout)
- [Known gotchas](#known-gotchas)
- [Roadmap](#roadmap)

---

## The pipeline at a glance

```
 NYC TLC Parquet           Ray Data                Ray Tune / Ray Train        Ray Core tasks            Ray dashboard
 60.3M trips  ──────►  zone × hour features  ──►  LightGBM demand model  ──►  policy × day × zone  ──►  benchmark +
 (Jan–Mar 2024)        lags, calendar, supply     forecasts rides/zone/hour   marketplace replays       fix a bottleneck
     Step 1                  Step 2                    Step 3 / 3b                  Step 4                   Step 5
```

| Step | What it does | Ray component | Status |
|---|---|---|---|
| 0 | Environment setup and a first parallel test | Ray Core (`@ray.remote`, `ray.get`) | ✅ |
| 1 | Download and check 3 months of trip data | – (plain pyarrow) | ✅ |
| 2 | Turn 60M trips into a demand-feature table by zone and hour | **Ray Data** | ✅ |
| 3 | Tune a LightGBM demand forecaster | **Ray Tune** + ASHA scheduler | ✅ |
| 3b | Train the same model data-parallel across several workers | **Ray Train** | ✅ |
| 4 | Replay March days under three pricing policies | **Ray Core tasks** (24,273) | ✅ |
| 5 | Serial vs 1/2/4/8 workers; find and fix a bottleneck | Ray dashboard, `ds.stats()` | ⏳ next |

---

## The data

**Source:** [NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), using the **High Volume For-Hire Vehicle (HVFHV)** files. Every Uber and Lyft trip in NYC is reported to the city, which publishes the records free of charge.

| | |
|---|---|
| Period | January – March 2024 |
| Trips | **60,303,866** (Uber ≈ 73%, Lyft ≈ 27%) |
| Raw size | 1.38 GB in 3 Parquet files, 24 columns each |
| Zones | 265 NYC taxi zones (262 with pickups) |
| Columns used | company, request / on-scene / pickup / dropoff times, pickup and dropoff zone, base fare |

**What we derive from it (Step 2):** a table of **263 zones × 2,184 hours = 574,392 rows**. Each row contains:

- `rides`: pickups in that zone-hour. This is what the model predicts.
- `rides_lag_{1,2,24,168}h` and `rides_roll24_mean`: demand 1 h, 2 h, 1 day and 1 week earlier, plus the 24-hour average
- `hour_of_day`, `day_of_week`, `is_weekend`, `is_holiday`
- `supply_prev_hour_dropoffs`: **the supply estimate**. Drivers who dropped someone off in the zone during the previous hour are free to pick up there.
- `avg_fare`, `avg_wait_s`: used to calibrate the simulator
- `split`: `train` = Jan–Feb, `test` = March

**Limitations**

- **Wait times come from Uber only.** Only Uber reports when the driver arrived (`on_scene_datetime`). Lyft reports it for 0.2% of trips.
- **Supply is an estimate.** The data has no record of idle drivers, so supply is approximated from dropoffs.

---

## Ray in five ideas

If you're new to Ray, these are the only concepts you need to follow the code:

| Idea | In one sentence | Where it's used here |
|---|---|---|
| **Task** | `@ray.remote` turns a function into something Ray can run in another process; `f.remote(x)` returns a placeholder for the result right away, and `ray.get(...)` collects it. | Step 0 smoke test; Step 4 simulator fan-out |
| **Object store** | Shared memory that every worker on a machine can read, so large data is stored once instead of copied to each worker. It's capped at **2 GiB on macOS**. | Tune trials share the training data |
| **Ray Data** | Streams a dataset through parallel steps (`read_parquet → map_batches → groupby → write`), processing blocks of rows on all cores. | Step 2 feature pipeline |
| **Ray Tune** | Runs many training trials with different hyperparameters in parallel. **ASHA** stops weak trials early so the compute goes to promising ones. | Step 3 |
| **Ray Train** | Trains *one* model across N workers, each holding a slice of the data. For LightGBM, the workers merge histograms over the network for every tree split. | Step 3b |

**Tune vs Train:** Tune runs *many models, each on all of the data*, to find good settings. Train runs *one model, with the data split across workers*, to handle big data or long training jobs. They combine: each Tune trial can itself be a Ray Train job.

---

## Setup

Tested on an Apple M5 Mac (10 cores: 4 performance + 6 efficiency, 16 GB RAM) with Python 3.11 and Ray 2.60.

```bash
# 1. Environment
conda create -n raypricing python=3.11 -y
conda activate raypricing
conda install -c conda-forge llvm-openmp -y   # macOS only: LightGBM needs libomp
pip install -e .                               # installs pinned deps (pyproject.toml) and makes
                                               # `import raypricing` work in Ray workers

# 2. Data (~1.4 GB)
mkdir -p data/raw && cd data/raw
for m in 01 02 03; do
  curl -fO https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-$m.parquet
done
curl -fO https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
cd ../..
```

Disk usage is about 1.4 GB of raw data, about 60 MB of features and results, and a few GB of temporary Ray files under `/tmp/ray`.

**Ray dashboard:** while any script is running, open **http://127.0.0.1:8265** to see tasks, workers, memory and timelines. It shuts down when the script finishes.

---

## Running each step

Run all commands from the project root with the `raypricing` env active.

| Command | Time* | Produces | How to check it |
|---|---|---|---|
| `python scripts/00_smoke_test.py` | ~5 s | – | 8 different worker PIDs; 8 × 1 s tasks finish in under 2 s |
| `python scripts/01_inspect_data.py` | ~16 s | – | Row counts per month add up to 60,303,866 |
| `python scripts/02_build_features.py` | ~17 s | `data/features/zone_hour/` | "Total rides" equals 60,303,866 (checked with pandas, separately from Ray) |
| `python scripts/03_tune_model.py` | ~90 s | `results/demand_model.txt`, `best_config.json`, `tune_trials.csv`, `march_predictions.parquet` | LightGBM beats all naive baselines on March |
| `python scripts/03b_ray_train.py` | ~2.5 min | `results/ray_train_comparison.csv` | 1-worker Ray Train MAE equals plain LightGBM MAE (11.708) |
| `python scripts/04_backtest.py` | ~40 s | `results/backtest_summary.csv`, `backtest_sensitivity.csv`, `sim_calibration.json`, `backtest_runs.parquet` | Prints `serial == Ray: True`; no-surge completion in March ≈ 95% (the Feb calibration target) |

\* On the M5 Mac described above, including about 5 s of Ray startup per script.

> Re-running Step 3 overwrites `results/best_config.json`, which Step 3b reads.
>
> **What's in git:** code, docs, and the small result tables (`best_config.json`, `tune_trials.csv`, `ray_train_comparison.csv`). The data, the trained model, predictions, run logs and Ray's checkpoint folders are generated locally and excluded by `.gitignore`. Run the steps in order to recreate them.

---

## Results so far

### Step 2: feature pipeline (Ray Data)
- **About 17 s** to turn 60.3M trips into 574k zone-hour rows. The ride total matches the raw trip count exactly.
- The heavy stage (reading plus per-block pre-aggregation) ran as **10 parallel tasks: 16.7 s of compute in 5.0 s of wall time, about 3.3× parallel**.
- **Key design choice:** each worker collapses its own block of trips into per-(zone, hour) *sums and counts* before the shuffle, so only about 1.1M partial rows move between processes instead of 60M trips.

### Step 3: demand model (Ray Tune + ASHA)
- 40 trials in 75 s (about 3.3× parallel). **ASHA stopped 27 of the 40 trials at 100 rounds.**
- Best settings: squared-error loss, learning rate 0.125, 74 leaves, 999 trees.

| March (held out, never seen during tuning) | MAE (rides per zone-hour) | WAPE |
|---|---|---|
| **LightGBM (tuned)** | **11.69** | **10.8%** |
| Same hour last week | 17.48 | 16.1% |
| Previous hour | 21.72 | 20.0% |
| Same hour yesterday | 28.46 | 26.2% |

The model's biggest signal is the previous hour's rides (86% of gain), then the same hour last week (8%).

### Step 3b: the same model on Ray Train

| Run | Wall time | March MAE |
|---|---|---|
| Plain LightGBM, 2 threads | **12.4 s** | 11.708 |
| Ray Train, 1 / 2 / 4 workers (shuffled data) | 24.9 / 27.9 / 31.5 s | 11.708 / 11.674 / 11.701 |
| Ray Train, 4 workers, data **sorted by zone** | **crashed** in LightGBM native code, 2 of 2 runs | – |

**Takeaways**
- **Distributed training doesn't pay off at 380k rows.** Ray Train adds about 12.5 s of fixed setup, and merging histograms for every split costs more than splitting the data saves.
- **Shuffle before sharding.** When the data was left sorted by zone, each worker saw only some zones, and the run crashed every time. The exact cause isn't verified; see [docs/STEPS.md](docs/STEPS.md).

### Step 4: surge-pricing backtest (24,273 Ray tasks)
The simulator replays each zone's March days hour by hour. Riders arrive at the real counts and some balk at higher prices (elasticity 0.5). Drivers available = 1.756 × previous-hour dropoffs, and surge draws in more (elasticity 0.3). Completed trips = min(riders, drivers). Every parameter is calibrated on **February** only.

| March 2024 | Fixed 1.0× | Ratio rule (reacts to last hour) | Model-driven (LightGBM forecast) |
|---|---|---|---|
| Completed trips | 20.21M | 20.25M (+0.2%) | **20.37M (+0.8%)** |
| Revenue | $480.1M | $502.1M (+4.6%) | **$518.2M (+7.9%)** |
| Unserved riders | 1.07M | 0.63M | **0.29M (−73%)** |
| Riders priced out | 0 | 0.40M | 0.62M |
| Avg wait | 185.8 s | 185.5 s | 185.3 s |

- **Forecasting beats reacting.** Both surge policies use the same pricing formula, so the gap between them is the value of the forecast. The reactive rule surges *after* a rush has passed, while the forecast anticipates it.
- **The ranking holds under other assumptions.** Calibrating supply for 90%, 95% or 98% no-surge completion gives the same order. Only the size of the gain changes: +15%, +8%, +3% revenue for the model vs fixed.
- **There's a trade-off.** Surging prices out 0.6M riders, and waits barely change because the real wait curve is shallow.
- **Ray performance:** the serial loop takes **0.47 s**, and Ray with 24k tasks takes **4.6 s, about 10× slower**. Each task does about 20 µs of work but costs about 190 µs of Ray overhead. Results are identical (`serial == Ray: True`). Fixing this is Step 5.
- **Caveats:** the elasticities are assumptions, drivers don't move between zones, and revenue is gross bookings.

---

## Project layout

```
raypricing/
├── README.md
├── pyproject.toml              # makes src/raypricing importable (pip install -e .)
├── docs/
│   └── STEPS.md                # step-by-step log: what ran, what was measured, how to verify
├── scripts/                    # one entry point per step, run in order
│   ├── 00_smoke_test.py
│   ├── 01_inspect_data.py
│   ├── 02_build_features.py
│   ├── 03_tune_model.py
│   ├── 03b_ray_train.py
│   └── 04_backtest.py
├── src/raypricing/             # reusable code (imported by scripts and Ray workers)
│   ├── __init__.py             # project paths
│   ├── features.py             # Ray Data feature pipeline
│   ├── model.py                # features list, Tune search space, trial function, metrics
│   └── simulator.py            # surge policies, marketplace simulator, Feb calibration
├── data/
│   ├── raw/                    # downloaded TLC Parquet + zone lookup (not generated)
│   └── features/zone_hour/     # Step 2 output (Parquet directory)
└── results/                    # models, Tune/Train outputs, logs, comparison tables
```

---

## Known gotchas

| Symptom | Cause | Fix |
|---|---|---|
| `Library not loaded: @rpath/libomp.dylib` when importing LightGBM | macOS has no OpenMP runtime by default | `conda install -c conda-forge llvm-openmp` into the env |
| `pandas dtypes must be int, float or bool` in every Tune trial | pandas 3 reads Parquet integers as `int64[pyarrow]`, which LightGBM rejects | `load_features()` in `model.py` casts numeric columns to `float64` |
| Odd import errors such as `circular import ... lightgbm` | Running Python from a folder that contains a directory with a library's name (e.g. inside Ray's own `train/` folder) | Always run from the project root |
| LightGBM `Bus error` / `Connection reset by peer` in Ray Train | Shards were contiguous zone ranges because the data wasn't shuffled | Shuffle rows before creating the Ray Dataset |
| Speedups level off past about 4 workers | The M5 has 4 performance and 6 efficiency cores | Expected; keep it in mind when reading Step 5 benchmarks |

---

## Roadmap

**Step 5: benchmark and profile**
- Serial vs Ray with 1, 2, 4 and 8 workers, for the feature pipeline and the simulator
- Use the Ray dashboard to look for bottlenecks. Candidates found so far:
  - **Per-task overhead (confirmed in Step 4):** 24k tiny simulator tasks make Ray about 10× *slower* than a plain loop. Fix: batch all zones of a (policy, day) into one task.
  - **Data skew**: the busiest zone has 6× the median zone's rides, and read tasks took 0.75–2.86 s.
  - **Many small output files**: Step 2 writes about 140 tiny Parquet files from 200 shuffle partitions.
  - **Object store spills** under the 2 GiB macOS cap
- Fix one, measure before and after, and write up the result.
