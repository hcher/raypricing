"""Step 4: replay March through the marketplace simulator under 3 surge policies.

Fan-out: one Ray task per (policy x day x zone), ~24k tasks.

What to look for:
  * "serial == Ray: True"  -> Ray computed exactly what a plain loop computes.
  * serial vs Ray wall time -> a preview of the per-task overhead problem (Step 5).
  * the policy table: trips, revenue, unserved riders, wait - and fixed vs reactive
    vs predictive surge.
  * sensitivity: do the conclusions survive a different supply assumption?
"""
import json
import time

import numpy as np
import pandas as pd
import ray

from raypricing import FEATURES_DIR, RAW_DIR, RESULTS_DIR
from raypricing.model import load_features
from raypricing.simulator import (INPUT_COLS, POLICIES, SimParams, calibrate,
                                  simulate_zone_day)

simulate_task = ray.remote(simulate_zone_day)   # same function, now runnable as a Ray task


def build_inputs(march: pd.DataFrame, base_fare: pd.Series, base_wait: pd.Series):
    """-> list of (day, zone, x[24,5], base_wait) for every zone with March rides."""
    fare = base_fare.rename("base_fare").reset_index()
    m = march.merge(fare, on=["zone", "hour_of_day"], how="left")
    zone_med = m.groupby("zone").base_fare.transform("median")
    m["base_fare"] = m.base_fare.fillna(zone_med).fillna(base_fare.median())
    active = m.groupby("zone").rides.sum()
    m = m[m.zone.isin(active[active > 0].index)].sort_values(["zone", "hour"])
    city_wait = float(base_wait.median())
    days = sorted(m.hour.dt.date.unique())
    inputs = []
    for zone, g in m.groupby("zone", sort=True):
        arr = g[list(INPUT_COLS)].to_numpy(dtype=float).reshape(len(days), 24, len(INPUT_COLS))
        arr = np.nan_to_num(arr)
        bw = float(base_wait.get(zone, city_wait))
        inputs += [(d, int(zone), arr[i], bw) for i, d in enumerate(days)]
    return inputs


def run_serial(inputs, p):
    return [simulate_zone_day(pol, x, bw, p) for pol in POLICIES for (_, _, x, bw) in inputs]


def run_ray(inputs, p):
    refs = [simulate_task.remote(pol, x, bw, p) for pol in POLICIES for (_, _, x, bw) in inputs]
    return ray.get(refs)


def to_frame(inputs, results) -> pd.DataFrame:
    keys = [(pol, d, z) for pol in POLICIES for (d, z, _, _) in inputs]
    return pd.DataFrame(results).assign(policy=[k[0] for k in keys], day=[k[1] for k in keys],
                                        zone=[k[2] for k in keys])


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby("policy", sort=False).sum(numeric_only=True)
    s = pd.DataFrame({
        "trips_M": g.trips / 1e6,
        "revenue_$M": g.revenue / 1e6,
        "served_%_of_base_demand": 100 * g.trips / g.base_riders,
        "priced_out_M": (g.base_riders - g.riders) / 1e6,
        "unserved_M": g.unserved / 1e6,
        "avg_wait_s": g.wait_x_trips / g.trips,
        "avg_multiplier": g.mult_x_trips / g.trips,
        "surge_%_of_zone_hours": 100 * g.surge_hours / (runs.groupby("policy").size() * 24),
    })
    s["trips_vs_fixed_%"] = 100 * (s.trips_M / s.loc["fixed", "trips_M"] - 1)
    s["revenue_vs_fixed_%"] = 100 * (s["revenue_$M"] / s.loc["fixed", "revenue_$M"] - 1)
    return s


if __name__ == "__main__":
    df = load_features(FEATURES_DIR / "zone_hour")
    df["zone"] = df.zone.astype(int)
    feb = df[(df.hour >= "2024-02-01") & (df.hour < "2024-03-01")]
    march = df[df.split == "test"].merge(
        pd.read_parquet(RESULTS_DIR / "march_predictions.parquet")[["zone", "hour", "pred"]],
        on=["zone", "hour"], how="left")

    # ---- calibrate on February -------------------------------------------------
    k, b, base_wait, base_fare = calibrate(feb, completion_target=0.95)
    p = SimParams(k_supply=k, wait_exp=b)
    print(f"Calibration (Feb): k_supply={k:.3f}, wait_exp={b:.3f}, "
          f"median zone base wait={base_wait.median():.0f}s, median base fare=${base_fare.median():.2f}")
    (RESULTS_DIR / "sim_calibration.json").write_text(json.dumps(
        {**p.to_dict(), "completion_target_feb": 0.95}, indent=2))

    inputs = build_inputs(march, base_fare, base_wait)
    n_days, n_zones = len({i[0] for i in inputs}), len({i[1] for i in inputs})
    n_tasks = len(POLICIES) * len(inputs)
    print(f"Fan-out: {len(POLICIES)} policies x {n_days} days x {n_zones} zones = {n_tasks:,} tasks")

    # ---- serial baseline --------------------------------------------------------
    t0 = time.perf_counter()
    serial = run_serial(inputs, p)
    t_serial = time.perf_counter() - t0

    # ---- Ray: one task per (policy, day, zone) ----------------------------------
    ray.init()
    t0 = time.perf_counter()
    parallel = run_ray(inputs, p)
    t_ray = time.perf_counter() - t0

    same = all(np.isclose(a[k_], b_[k_]) for a, b_ in zip(serial, parallel) for k_ in a)
    print(f"\nSerial loop        : {t_serial:6.2f}s  ({1e6 * t_serial / n_tasks:.0f} us per simulation)")
    print(f"Ray, {n_tasks:,} tasks: {t_ray:6.2f}s  ({1e6 * t_ray / n_tasks:.0f} us per task, 10 CPUs)")
    print(f"serial == Ray      : {same}")

    runs = to_frame(inputs, parallel)
    runs.to_parquet(RESULTS_DIR / "backtest_runs.parquet", index=False)
    summary = summarize(runs)
    summary.to_csv(RESULTS_DIR / "backtest_summary.csv")
    pd.set_option("display.width", 200)
    print("\n=== March 2024 backtest (31 days, all zones) ===")
    print(summary.T.to_string(float_format=lambda v: f"{v:,.2f}"))

    # ---- where do the policies differ? weekday vs weekend, airports ----------------
    runs["day_type"] = np.where(pd.to_datetime(runs.day).dt.day_of_week >= 5, "weekend", "weekday")
    by = runs.groupby(["day_type", "policy"], sort=False).trips.sum().unstack("policy")
    print("\nTrips by day type (M):")
    print((by / 1e6).round(3).to_string())

    zones = pd.read_csv(RAW_DIR / "taxi_zone_lookup.csv").set_index("LocationID").Zone
    zg = runs.groupby(["zone", "policy"]).revenue.sum().unstack()
    gain = (zg.model_driven - zg.ratio_rule).sort_values(ascending=False)
    print("\nZones where forecasting beats reacting the most (March revenue, model - ratio):")
    for z, v in gain.head(5).items():
        print(f"  {z:>3} {zones[z]:<32} +${v:,.0f}")

    # ---- an hourly trace you can sanity-check by eye ----------------------------
    # Pick the zone-day where forecasting (model) beat reacting (ratio rule) the most.
    zd = runs.pivot_table(index=["day", "zone"], columns="policy", values="revenue")
    d_ex, z_ex = (zd.model_driven - zd.ratio_rule).idxmax()
    x, bw = next((x, bw) for d, z, x, bw in inputs if d == d_ex and z == z_ex)
    tr = {pol: simulate_zone_day(pol, x, bw, p, hourly=True) for pol in POLICIES}
    diff = np.abs(tr["model_driven"]["multiplier"] - tr["ratio_rule"]["multiplier"])
    lo = int(np.clip(diff.argmax() - 3, 0, 16))
    hrs = range(lo, lo + 8)
    print(f"\nHourly trace: zone {z_ex} {zones[z_ex]}, {pd.Timestamp(d_ex):%a %Y-%m-%d}, "
          f"hours {lo}-{lo + 7}")
    print(f"  {'hour':<22}" + "".join(f"{h:>6}" for h in hrs))
    print(f"  {'real riders (1.0x)':<22}" + "".join(f"{x[h, 0]:6.0f}" for h in hrs))
    print(f"  {'drivers before surge':<22}" + "".join(f"{p.k_supply * x[h, 1]:6.0f}" for h in hrs))
    print(f"  {'last hour riders':<22}" + "".join(f"{x[h, 2]:6.0f}" for h in hrs))
    print(f"  {'LightGBM forecast':<22}" + "".join(f"{x[h, 3]:6.0f}" for h in hrs))
    for pol in POLICIES:
        print(f"  {pol + ' multiplier':<22}" + "".join(f"{tr[pol]['multiplier'][h]:6.1f}" for h in hrs))
    for pol in POLICIES:
        print(f"  {pol + ' trips':<22}" + "".join(f"{tr[pol]['trips'][h]:6.0f}" for h in hrs))

    # ---- sensitivity: does the ranking survive other supply assumptions? ----------
    print("\n=== Sensitivity to the supply assumption (no-surge completion in Feb) ===")
    rows = []
    for target in (0.90, 0.95, 0.98):
        k_t, b_t, bw_t, bf_t = calibrate(feb, completion_target=target)
        p_t = SimParams(k_supply=k_t, wait_exp=b_t)
        inp_t = build_inputs(march, bf_t, bw_t)
        s = summarize(to_frame(inp_t, run_ray(inp_t, p_t)))
        for pol in POLICIES:
            rows.append({"feb_completion_target": target, "policy": pol,
                         "trips_vs_fixed_%": s.loc[pol, "trips_vs_fixed_%"],
                         "revenue_vs_fixed_%": s.loc[pol, "revenue_vs_fixed_%"],
                         "unserved_M": s.loc[pol, "unserved_M"],
                         "avg_wait_s": s.loc[pol, "avg_wait_s"]})
    ray.shutdown()
    sens = pd.DataFrame(rows)
    sens.to_csv(RESULTS_DIR / "backtest_sensitivity.csv", index=False)
    print(sens.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
