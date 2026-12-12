"""Markout-based replay of quoting strategies on historical taker trades.

Each historical taker trade is treated as a liquidity demand: the taker was
willing to trade up to ``paid_volpts`` away from the mark. Our market maker
fills it if its quote on that side was at least as good (delta <= paid), and
trades at its own quote (conservative: it does not collect the extra the taker
was willing to pay).

P&L accounting, in USD:
* each fill is marked to the horizon h with the delta-hedged markout
      size * vega_pt * (delta - hedged_impact_h)   minus the hedge's fees;
* after h, the fill joins the aggregate vega inventory, which is marked to the
  near-the-money implied-volatility level minute by minute.

Simplifications (stated in the README): no queue position or competition
modelling, no theta/gamma carry beyond the horizon, inventory marked with a
single volatility level (the same vega approximation the quoting model uses).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .quoting import GLFTQuoter, adverse_selection_shift


@dataclass
class BacktestConfig:
    horizon: int = 60
    clip_contracts: float = 5.0      # maximum size we fill per trade
    hedge_cost_bps: float = 1.0      # cost of the delta hedge, basis points of notional
    min_delta_volpts: float = 0.02   # tightest quote allowed
    max_fill_lots: float = 2.0       # max vega per fill, in lots (long-dated options carry a lot of vega)


@dataclass
class Result:
    name: str
    metrics: dict
    fills: pd.DataFrame = field(repr=False)
    hourly_pnl: pd.Series = field(repr=False)


def run(df: pd.DataFrame, quoter: GLFTQuoter, level: pd.Series, cfg: BacktestConfig,
        name: str, shift=None, inventory_aware: bool = True) -> Result:
    """Replay ``df`` (sorted by time) with one strategy.

    shift: optional array (len(df)) of expected adverse moves in vol points for
           the side that actually arrives; added to the quote on that side.
    """
    h = cfg.horizon
    d = df.dropna(subset=[f"hedged_impact_{h}"]).reset_index(drop=True)
    shift = np.zeros(len(d)) if shift is None else np.asarray(shift)[: len(d)]
    base, omega = quoter.half_spread_and_skew()

    s = d["s"].to_numpy()
    paid = d["paid_volpts"].to_numpy()
    vega = d["vega_pt"].to_numpy()
    amt = d["amount"].to_numpy()
    hedged = d[f"hedged_impact_{h}"].to_numpy()
    hedge_fee = np.abs(d["delta"].to_numpy()) * d["S"].to_numpy() * cfg.hedge_cost_bps / 1e4

    inv = 0.0  # market maker's vega inventory, USD per vol point
    rows = []
    for i in range(len(d)):
        q = inv / quoter.lot_vega
        if inventory_aware:
            bid, ask = quoter.quotes(q)
        else:
            bid = np.inf if q >= quoter.q_max else base + 0.5 * omega
            ask = np.inf if q <= -quoter.q_max else base + 0.5 * omega
        delta = float(ask if s[i] > 0 else bid)
        delta = float(adverse_selection_shift(delta, shift[i], floor=cfg.min_delta_volpts))
        if delta > paid[i]:
            continue
        size = min(amt[i], cfg.clip_contracts, cfg.max_fill_lots * quoter.lot_vega / vega[i])
        pnl = size * (vega[i] * (delta - hedged[i]) - hedge_fee[i])
        dv = -s[i] * size * vega[i]
        inv += dv
        rows.append((i, d["t"].iat[i], s[i], size, delta, pnl, dv))

    fills = pd.DataFrame(rows, columns=["i", "t", "s", "size", "delta", "pnl_fill", "dvega"])

    # Inventory marked to the vol level from t + h onwards, minute by minute.
    lv = level.to_numpy()
    n_min = len(lv)
    exposure = np.zeros(n_min)
    if len(fills):
        start_min = np.clip(((fills["t"] + h) // 60).astype(int).to_numpy() + 1, 0, n_min)
        np.add.at(exposure, start_min[start_min < n_min], fills["dvega"].to_numpy()[start_min < n_min])
    exposure = np.cumsum(exposure)
    dlevel = np.diff(lv, append=lv[-1])
    inv_pnl_min = exposure * dlevel
    t0, t1 = d["t"].iat[0], d["t"].iat[-1]
    m0, m1 = int(t0 // 60), int(t1 // 60)
    inv_pnl_min[:m0] = 0
    inv_pnl_min[m1:] = 0

    hours = np.arange(int(t0 // 3600), int(t1 // 3600) + 1)
    fill_h = fills.groupby((fills["t"] // 3600).astype(int))["pnl_fill"].sum() if len(fills) else pd.Series(dtype=float)
    inv_h = pd.Series(inv_pnl_min).groupby(np.arange(n_min) // 60).sum()
    hourly = fill_h.reindex(hours, fill_value=0.0) + inv_h.reindex(hours, fill_value=0.0)

    n = len(d)
    m = {
        "trades_seen": n,
        "fills": int(len(fills)),
        "fill_rate": len(fills) / n,
        "adverse_fill_rate": float((fills["pnl_fill"] < 0).mean()) if len(fills) else np.nan,
        "pnl_fills_usd": float(fills["pnl_fill"].sum()) if len(fills) else 0.0,
        "pnl_inventory_usd": float(inv_pnl_min.sum()),
        "pnl_total_usd": float(hourly.sum()),
        "pnl_per_fill_usd": float(hourly.sum() / max(len(fills), 1)),
        "hourly_sharpe": float(hourly.mean() / hourly.std()) if hourly.std() > 0 else np.nan,
        "max_abs_inventory_lots": float(np.abs(np.cumsum(fills["dvega"])).max() / quoter.lot_vega) if len(fills) else 0.0,
    }
    if "is_informed" in d:
        filled = np.zeros(n, bool)
        filled[fills["i"].to_numpy()] = True
        inf = d["is_informed"].to_numpy()
        m["fill_rate_informed"] = float(filled[inf].mean()) if inf.any() else np.nan
        m["fill_rate_uninformed"] = float(filled[~inf].mean())
    return Result(name, m, fills, hourly)
