"""Marketplace simulator + surge policies for one (policy, day, zone).

Pure numpy, no Ray here: the same function runs in a plain Python loop (serial
baseline) or as a Ray task. Deterministic, so serial and Ray results must match
exactly.

Per hour h of the day:
  S0  = k * dropoffs in this zone during h-1          drivers available before surge
  m   = policy(...)                                   price multiplier, 1.0-2.5x, 0.1 steps
  D   = D0 * m^-eps                                   riders still willing to pay (D0 = real rides)
  S   = S0 * m^eta                                    surge attracts extra drivers
  T   = min(D, S)                                     completed trips; D - T riders unserved
  rev = T * base_fare * m
  wait= zone_base_wait * (D / S)^b                    fitted on February Uber waits
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

POLICIES = ("fixed", "ratio_rule", "model_driven")
# Columns of the per-(day, zone) input array, shape (24, 5)
INPUT_COLS = ("rides", "supply_prev_hour_dropoffs", "rides_lag_1h", "pred", "base_fare")


@dataclass(frozen=True)
class SimParams:
    k_supply: float                  # calibrated: no-surge completion = target on Feb
    wait_exp: float                  # b in wait = base * ratio^b (fitted on Feb)
    demand_elasticity: float = 0.5   # eps (assumption)
    supply_elasticity: float = 0.3   # eta (assumption)
    fixed_multiplier: float = 1.0
    m_min: float = 1.0
    m_max: float = 2.5

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ policies
def surge_multiplier(policy: str, x: np.ndarray, p: SimParams) -> np.ndarray:
    """Multiplier per hour. Uses only information available BEFORE the hour starts."""
    supply0 = p.k_supply * x[:, 1]
    if policy == "fixed":
        return np.full(len(x), p.fixed_multiplier)
    if policy == "ratio_rule":       # reactive: last hour's demand vs drivers now
        expected_demand = x[:, 2]
    elif policy == "model_driven":   # predictive: LightGBM forecast for this hour
        expected_demand = x[:, 3]
    else:
        raise ValueError(policy)
    ratio = expected_demand / np.maximum(supply0, 1.0)
    # Market-clearing price: D*m^-eps == S0*m^eta  =>  m = ratio^(1/(eps+eta))
    m = ratio ** (1.0 / (p.demand_elasticity + p.supply_elasticity))
    return np.round(np.clip(m, p.m_min, p.m_max), 1)


# ----------------------------------------------------------------- simulator
def simulate_zone_day(policy: str, x: np.ndarray, base_wait: float, p: SimParams,
                      hourly: bool = False) -> dict:
    """Replay 24 hours of one zone under one policy. x: (24, 5) array of INPUT_COLS."""
    d0, fare = x[:, 0], x[:, 4]
    m = surge_multiplier(policy, x, p)
    demand = d0 * m ** (-p.demand_elasticity)
    supply = p.k_supply * x[:, 1] * m ** p.supply_elasticity
    trips = np.minimum(demand, supply)
    ratio = np.clip(demand / np.maximum(supply, 1e-9), 0.1, 10.0)
    wait = base_wait * ratio ** p.wait_exp
    if hourly:
        return {"multiplier": m, "base_riders": d0, "riders": demand, "drivers": supply,
                "trips": trips, "wait_s": wait}
    return {
        "base_riders": d0.sum(),             # demand at 1.0x (historical rides)
        "riders": demand.sum(),              # demand at the offered price
        "trips": trips.sum(),
        "unserved": (demand - trips).sum(),  # wanted a ride at that price, no driver
        "revenue": (trips * fare * m).sum(),
        "wait_x_trips": (wait * trips).sum(),
        "mult_x_trips": (m * trips).sum(),
        "surge_hours": int((m > 1.0).sum()),
    }


# ---------------------------------------------------------------- calibration
def calibrate(feb: pd.DataFrame, completion_target: float = 0.95) -> tuple[float, float, pd.Series, pd.Series]:
    """Fit simulator parameters on February only (March stays untouched).

    Returns k_supply, wait_exp, per-zone base wait (s), per-(zone, hour_of_day) base fare.
    """
    d0, drops = feb["rides"].to_numpy(), feb["supply_prev_hour_dropoffs"].to_numpy()

    # 1. k: bisection so that sum(min(D0, k*drops)) / sum(D0) == target at 1.0x.
    lo, hi = 0.1, 50.0
    for _ in range(60):
        k = (lo + hi) / 2
        if np.minimum(d0, k * drops).sum() / d0.sum() < completion_target:
            lo = k
        else:
            hi = k
    k = (lo + hi) / 2

    # 2. wait model with zone fixed effects: log(wait) = a_zone + b*log(D0/(k*S))
    ok = (feb.rides >= 10) & (feb.wait_n >= 10) & (feb.supply_prev_hour_dropoffs >= 10)
    w = feb.loc[ok, ["zone"]].assign(
        x=np.log(feb.rides[ok] / (k * feb.supply_prev_hour_dropoffs[ok])),
        y=np.log(feb.avg_wait_s[ok]))
    xd = w.x - w.groupby("zone").x.transform("mean")          # within-zone variation only
    yd = w.y - w.groupby("zone").y.transform("mean")
    b = float((xd * yd).sum() / (xd ** 2).sum())
    a_zone = w.groupby("zone").y.mean() - b * w.groupby("zone").x.mean()
    base_wait = np.exp(a_zone)

    # 3. base fare: Feb median avg fare per (zone, hour_of_day)
    base_fare = feb.dropna(subset=["avg_fare"]).groupby(["zone", "hour_of_day"]).avg_fare.median()
    return k, b, base_wait, base_fare
