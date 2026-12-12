"""Markouts: did the market maker win or lose on each trade?

For a taker trade with sign s (+1 taker buys, -1 taker sells) at price P when
the exchange mark (fair value) is M, decompose the market maker's result
``h`` seconds later into two parts (all in USD per contract):

    paid      = s * (P - M)                spread the taker paid over fair value
    impact_h  = s * (V_{t+h} - M)          how far fair value moved the taker's way
    mm_pnl_h  = paid - impact_h            what the market maker kept

This is the classic realised-spread / price-impact decomposition of the
effective spread. A trade is labelled **toxic** when its (hedged) impact
exceeds the typical (median) spread paid: it carries more information than
the market maker is normally compensated for.

Options add one twist: a market maker delta-hedges, so the move in the
underlying only hurts until the hedge is on. With hedge latency L:

    hedged_impact_h = impact_h - s * delta * (S_{t+h} - S_{t+L})

leaving the delta risk over [t, t+L] plus all volatility and gamma risk.
Everything is also expressed in volatility points (divide by vega per point),
which makes trades in different options comparable.

V_{t+h} is a full Black-Scholes repricing at the index level S_{t+h}, the time
to expiry T - h, and the instrument's latest observed mark implied volatility
at or before t + h (so it uses only information available at t + h).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bs
from .data_deribit import parse_instruments

SECONDS_PER_YEAR = 365.0 * 24 * 3600


def prepare(trades: pd.DataFrame) -> pd.DataFrame:
    """Add parsed instrument data, USD prices, mark IV and Greeks."""
    df = trades.copy()
    df = df.sort_values(["timestamp", "trade_seq"], kind="stable").reset_index(drop=True)
    df = df.join(parse_instruments(df["instrument_name"]))
    ts = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["t"] = (df["timestamp"] - df["timestamp"].iloc[0]) / 1000.0
    df["T"] = (df["expiry"] - ts).dt.total_seconds() / SECONDS_PER_YEAR
    df["s"] = np.where(df["direction"].eq("buy"), 1.0, -1.0)
    df["S"] = df["index_price"].astype(float)
    df["mark_usd"] = df["mark_price"].astype(float) * df["S"]
    df["trade_usd"] = df["price"].astype(float) * df["S"]

    df = df[(df["T"] > 1.0 / 365 / 24) & (df["mark_usd"] > 0)].copy()  # > 1 hour to expiry
    df["mark_iv"] = bs.implied_vol(df["mark_usd"].to_numpy(), df["S"].to_numpy(),
                                   df["strike"].to_numpy(), df["T"].to_numpy(),
                                   df["is_call"].to_numpy())
    # Discard marks below intrinsic or otherwise unpriceable.
    model = bs.price(df["S"], df["strike"], df["T"], df["mark_iv"], df["is_call"])
    df = df[np.isclose(model, df["mark_usd"], rtol=1e-4, atol=1e-6)
            & (df["mark_iv"] > 0.02) & (df["mark_iv"] < 4.9)].copy()

    df["delta"] = bs.delta(df["S"], df["strike"], df["T"], df["mark_iv"], df["is_call"])
    df["vega_pt"] = bs.vega(df["S"], df["strike"], df["T"], df["mark_iv"]) / 100.0
    df = df[df["vega_pt"] > 1.0].copy()  # drop options worth < $1 per vol point (deep OTM / ITM noise)
    df["paid_usd"] = df["s"] * (df["trade_usd"] - df["mark_usd"])
    df["paid_volpts"] = df["paid_usd"] / df["vega_pt"]
    df["moneyness"] = np.log(df["strike"] / df["S"])

    # Trades that never hit a screen quote: negotiated blocks, and legs of
    # multi-leg packages (several instruments filled in the same millisecond).
    df["is_block"] = df["block_trade_id"].notna()
    n_inst = df.groupby("timestamp")["instrument_name"].transform("nunique")
    df["multi_leg"] = n_inst > 1
    df["screen"] = ~(df["is_block"] | df["multi_leg"])
    return df.reset_index(drop=True)


def _last_value_at(times_sorted, values_sorted, query):
    """Value of the last observation at or before each query time (NaN before the first)."""
    idx = np.searchsorted(times_sorted, query, side="right") - 1
    out = np.full(len(query), np.nan)
    ok = idx >= 0
    out[ok] = values_sorted[idx[ok]]
    return out


def add_markouts(df: pd.DataFrame, horizons=(5, 60, 300), hedge_latency: float = 2.0) -> pd.DataFrame:
    """Add impact / hedged impact / market-maker P&L / toxic flag for each horizon."""
    df = df.copy()
    t = df["t"].to_numpy()
    t_end = t.max()
    idx_order = np.argsort(t, kind="stable")
    t_sorted, S_sorted = t[idx_order], df["S"].to_numpy()[idx_order]

    # Volatility level, used to carry an instrument's IV forward when it has
    # not traded since: sigma(t+h) = own last mark IV + change in the level.
    lvl = vol_level(df) / 100.0
    bucket = 60

    def level_at(x):
        i = np.clip((np.asarray(x) // bucket).astype(int), 0, len(lvl) - 1)
        return lvl.to_numpy()[i]

    for h in horizons:
        S_h = _last_value_at(t_sorted, S_sorted, t + h)
        S_L = _last_value_at(t_sorted, S_sorted, t + min(hedge_latency, h))
        sig_h = np.full(len(df), np.nan)
        for _, g in df.groupby("instrument_name", sort=False):
            gi = g.index.to_numpy()
            gt = g["t"].to_numpy()
            o = np.argsort(gt, kind="stable")
            own_iv = _last_value_at(gt[o], g["mark_iv"].to_numpy()[o], gt + h)
            own_t = _last_value_at(gt[o], gt[o], gt + h)
            sig_h[gi] = own_iv + level_at(gt + h) - level_at(own_t)
        T_h = np.maximum(df["T"].to_numpy() - h / SECONDS_PER_YEAR, 1e-8)
        sig_h = np.maximum(sig_h, 0.02)
        V_h = bs.price(S_h, df["strike"].to_numpy(), T_h, sig_h, df["is_call"].to_numpy())
        s, vega_pt = df["s"].to_numpy(), df["vega_pt"].to_numpy()
        impact = s * (V_h - df["mark_usd"].to_numpy())
        hedged = impact - s * df["delta"].to_numpy() * (S_h - S_L)
        valid = (t + h) <= t_end
        df[f"impact_{h}"] = np.where(valid, impact / vega_pt, np.nan)          # vol points
        df[f"hedged_impact_{h}"] = np.where(valid, hedged / vega_pt, np.nan)   # vol points
        df[f"mm_pnl_{h}"] = df["paid_volpts"] - df[f"hedged_impact_{h}"]
        # Toxic: the trade's information (hedged impact) exceeds a typical spread.
        # Comparing with the *typical* rather than this trade's own spread keeps
        # the label about information, not about how much this taker paid.
        typical_spread = float(df["paid_volpts"].median())
        df[f"toxic_{h}"] = (df[f"hedged_impact_{h}"] > typical_spread).where(valid)
    return df


def vol_level(df: pd.DataFrame, bucket_seconds: int = 60, max_gap: float = 120.0) -> pd.Series:
    """A chain-linked implied-volatility level, in vol points.

    A naive level (the median IV of whatever traded in each minute) is dominated
    by *composition* noise: different strikes and expiries trade each minute and
    sit at different points of the smile and term structure. Instead we link
    like with like: for every instrument, the change in its mark IV since its own
    previous trade (if that was at most ``max_gap`` seconds earlier). The level's
    change in a minute is the median of those same-instrument changes, and the
    level is their cumulative sum, anchored at the median near-the-money IV.

    Used to carry an instrument's IV forward between its trades and to mark the
    market maker's aggregate vega inventory.
    """
    d = df.sort_values(["instrument_name", "t"], kind="stable")
    g = d.groupby("instrument_name", sort=False)
    div = 100 * (d["mark_iv"] - g["mark_iv"].shift(1))
    dt = d["t"] - g["t"].shift(1)
    ok = div.notna() & (dt <= max_gap)
    b = (d.loc[ok, "t"] // bucket_seconds).astype(int)
    step = div[ok].groupby(b).median()
    full = pd.RangeIndex(0, int(df["t"].max() // bucket_seconds) + 1)
    near = df[(df["moneyness"].abs() < 0.05)]
    anchor = float(100 * (near if len(near) else df)["mark_iv"].median())
    return anchor + step.reindex(full, fill_value=0.0).cumsum()
