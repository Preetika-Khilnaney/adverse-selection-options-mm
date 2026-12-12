"""A simulated option market with planted informed traders.

Purpose: validate the whole pipeline against a known ground truth. If the
toxicity model cannot find informed traders here, where we know exactly who
they are, it should not be trusted on real data.

The output has the same columns as the Deribit downloader (prices in the
base coin, ``iv`` in percent), plus ``is_informed`` as ground truth.

Market:
* Index: geometric Brownian motion with rare jumps, one-second grid.
* ATM implied vol: Ornstein-Uhlenbeck around a long-run level; a fixed smile
  sigma(K) = atm + skew * m + curv * m^2 with m = ln(K / S).
* Uninformed takers: a bivariate Hawkes process (buys, sells), small sizes,
  instruments drawn with a preference for near-the-money, short-dated options.
* Implied vol also jumps occasionally (news, liquidations).
* Informed takers arrive in short bursts and come in two kinds:
  - directional: know the index 3, 10 or 60 seconds ahead and buy the
    high-delta, short-dated options that gain most;
  - volatility-informed: know the vol level three minutes ahead and trade
    high-vega options (delta-hedged, so only the vol move matters).
  Both trade only when the option is about to move in their favour by more
  than the spread they pay, and both trade larger than uninformed takers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import bs
from .hawkes import HawkesParams, simulate

SECONDS_PER_YEAR = 365.0 * 24 * 3600


@dataclass
class MarketConfig:
    days: float = 4.0
    s0: float = 95_000.0
    sigma_index: float = 0.55          # annualised
    jump_rate_per_day: float = 3.0
    jump_std: float = 0.006
    atm0: float = 0.55
    vol_mean_rev_per_day: float = 2.0
    vol_of_vol: float = 2.5            # annualised, of the ATM vol level
    vol_jump_rate_per_day: float = 8.0
    vol_jump_std: float = 0.012        # 1.2 vol points
    skew: float = -0.12
    curv: float = 0.35
    expiries_days: tuple = (2.0, 9.0, 30.0)
    strike_moneyness: tuple = (-0.15, -0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10, 0.15)
    noise_mu: float = 0.035            # per second, each side
    noise_alpha: tuple = ((0.30, 0.08), (0.08, 0.30))
    noise_beta: float = 0.15
    noise_paid_mean_volpts: float = 0.55
    informed_rate: float = 0.006       # burst starts per second
    informed_burst_mean: float = 2.5   # trades per burst
    informed_horizons_s: tuple = (3, 10, 60)   # directional traders
    vol_informed_share: float = 0.4
    vol_informed_horizon_s: int = 180
    informed_paid_mean_volpts: float = 0.8
    block_prob_noise: float = 0.01
    block_prob_informed: float = 0.06
    seed: int = 7


def _paths(cfg: MarketConfig, rng):
    n = int(cfg.days * 86400) + 1200
    dt = 1.0 / SECONDS_PER_YEAR
    z = rng.standard_normal(n)
    jumps = rng.poisson(cfg.jump_rate_per_day / 86400, n) * rng.normal(0, cfg.jump_std, n)
    log_ret = -0.5 * cfg.sigma_index**2 * dt + cfg.sigma_index * np.sqrt(dt) * z + jumps
    S = cfg.s0 * np.exp(np.concatenate([[0.0], np.cumsum(log_ret[:-1])]))
    kappa = cfg.vol_mean_rev_per_day / 86400  # per second
    vz = rng.standard_normal(n)
    atm = np.empty(n)
    atm[0] = cfg.atm0
    sd = cfg.vol_of_vol * np.sqrt(dt)
    vj = rng.poisson(cfg.vol_jump_rate_per_day / 86400, n) * rng.normal(0, cfg.vol_jump_std, n)
    for i in range(1, n):
        atm[i] = atm[i - 1] + kappa * (cfg.atm0 - atm[i - 1]) + sd * vz[i] + vj[i]
    return S, np.clip(atm, 0.15, 2.0)


def _instruments(cfg: MarketConfig):
    rows = []
    for d in cfg.expiries_days:
        for m in cfg.strike_moneyness:
            K = round(cfg.s0 * np.exp(m) / 500) * 500
            for is_call in (True, False):
                rows.append((d, K, is_call))
    inst = pd.DataFrame(rows, columns=["exp_days", "strike", "is_call"])
    start = pd.Timestamp("2026-11-02 08:00", tz="UTC")
    inst["expiry"] = start + pd.to_timedelta(inst["exp_days"] + cfg.days, unit="D")
    inst["instrument_name"] = [
        f"BTC-{e.day}{e.strftime('%b').upper()}{e.strftime('%y')}-{int(k)}-{'C' if c else 'P'}"
        for e, k, c in zip(inst["expiry"], inst["strike"], inst["is_call"])]
    return inst, start


def _smile(atm, S, K, cfg):
    m = np.log(K / S)
    return np.maximum(atm + cfg.skew * m + cfg.curv * m**2, 0.05)


def _value_usd(S, K, T, atm, is_call, cfg):
    return bs.price(S, K, T, _smile(atm, S, K, cfg), is_call)


def generate(cfg: MarketConfig | None = None) -> pd.DataFrame:
    cfg = cfg or MarketConfig()
    rng = np.random.default_rng(cfg.seed)
    S_path, atm_path = _paths(cfg, rng)
    inst, start = _instruments(cfg)
    horizon_T = cfg.days * 86400

    # ---------------- uninformed flow: bivariate Hawkes ----------------------
    hp = HawkesParams(mu=np.array([cfg.noise_mu, cfg.noise_mu]),
                      alpha=np.array(cfg.noise_alpha), beta=cfg.noise_beta)
    t_noise, side_noise = simulate(hp, horizon_T, rng)
    n_noise = len(t_noise)

    # Instrument preference: near the money and short-dated.
    m_abs = np.abs(np.log(inst["strike"] / cfg.s0)).to_numpy()
    w_noise = np.exp(-m_abs / 0.06) / np.sqrt(inst["exp_days"].to_numpy())
    w_noise /= w_noise.sum()
    j_noise = rng.choice(len(inst), size=n_noise, p=w_noise)
    size_noise = np.round(np.exp(rng.normal(np.log(0.6), 0.9, n_noise)), 1).clip(0.1, 25)
    paid_noise = rng.exponential(cfg.noise_paid_mean_volpts, n_noise)

    # ---------------- informed flow: bursts with foresight ---------------------
    n_bursts = rng.poisson(cfg.informed_rate * horizon_T)
    burst_t = np.sort(rng.uniform(0, horizon_T - 1, n_bursts))
    t_inf = []
    for t in burst_t:
        k = 1 + rng.poisson(cfg.informed_burst_mean - 1)
        t_inf.extend(t + np.cumsum(np.r_[0, rng.exponential(4.0, k - 1)]))
    t_inf = np.asarray([t for t in t_inf if t < horizon_T])
    w_dir = np.exp(-m_abs / 0.04) / inst["exp_days"].to_numpy()        # high delta/gamma
    w_dir /= w_dir.sum()
    w_vol = np.exp(-m_abs / 0.05) * np.sqrt(inst["exp_days"].to_numpy())  # high vega
    w_vol /= w_vol.sum()

    # Each burst is either directional (knows the index a few seconds ahead)
    # or volatility-informed (knows the vol level a few minutes ahead).
    burst_id = np.searchsorted(burst_t, t_inf, side="right") - 1
    burst_is_vol = rng.uniform(size=n_bursts) < cfg.vol_informed_share
    burst_h = rng.choice(cfg.informed_horizons_s, size=n_bursts)

    inf_rows = []
    for t, b in zip(t_inf, burst_id):
        is_vol = bool(burst_is_vol[b])
        H = cfg.vol_informed_horizon_s if is_vol else int(burst_h[b])
        i0, i1 = int(t), int(t) + H
        S0, v0, v1 = S_path[i0], atm_path[i0], atm_path[i1]
        S1 = S0 if is_vol else S_path[i1]  # vol traders hedge delta, so only vol matters
        # Look at a few candidate instruments and trade the most profitable.
        cands = rng.choice(len(inst), size=6, replace=False, p=w_vol if is_vol else w_dir)
        best = None
        for j in cands:
            K, isc = inst.at[j, "strike"], bool(inst.at[j, "is_call"])
            T0 = (inst.at[j, "exp_days"] + cfg.days) * 86400 - t
            T0y, T1y = T0 / SECONDS_PER_YEAR, (T0 - H) / SECONDS_PER_YEAR
            V0 = _value_usd(S0, K, T0y, v0, isc, cfg)
            V1 = _value_usd(S1, K, T1y, v1, isc, cfg)
            vega_pt = bs.vega(S0, K, T0y, _smile(v0, S0, K, cfg)) / 100
            paid = rng.exponential(cfg.informed_paid_mean_volpts)
            side = 1 if V1 > V0 else -1
            edge = side * (V1 - V0) - paid * vega_pt
            if best is None or edge > best[0]:
                best = (edge, j, side, paid)
        if best[0] > 0:
            inf_rows.append((t, best[1], best[2], best[3], is_vol))
        # (the burst member is simply skipped when no candidate is profitable)

    t_i = np.array([r[0] for r in inf_rows])
    j_i = np.array([r[1] for r in inf_rows], dtype=int)
    side_i = np.array([r[2] for r in inf_rows])
    paid_i = np.array([r[3] for r in inf_rows])
    vol_i = np.array([r[4] for r in inf_rows], dtype=bool)
    size_i = np.round(np.exp(rng.normal(np.log(2.0), 0.8, len(t_i))), 1).clip(0.1, 60)

    # ---------------- assemble ----------------------------------------------
    t_all = np.concatenate([t_noise, t_i])
    j_all = np.concatenate([j_noise, j_i])
    s_all = np.concatenate([np.where(side_noise == 0, 1, -1), side_i])
    paid_all = np.concatenate([paid_noise, paid_i])
    size_all = np.concatenate([size_noise, size_i])
    informed = np.concatenate([np.zeros(n_noise, bool), np.ones(len(t_i), bool)])
    itype = np.concatenate([np.full(n_noise, "none", dtype=object),
                            np.where(vol_i, "vol", "directional").astype(object)])
    order = np.argsort(t_all, kind="stable")
    t_all, j_all, s_all, paid_all, size_all, informed, itype = (
        a[order] for a in (t_all, j_all, s_all, paid_all, size_all, informed, itype))

    sec = t_all.astype(int)
    S = S_path[sec]
    atm = atm_path[sec]
    K = inst["strike"].to_numpy()[j_all]
    isc = inst["is_call"].to_numpy()[j_all]
    T_y = ((inst["exp_days"].to_numpy()[j_all] + cfg.days) * 86400 - t_all) / SECONDS_PER_YEAR
    sig = _smile(atm, S, K, cfg)
    mark_usd = bs.price(S, K, T_y, sig, isc)
    vega_pt = bs.vega(S, K, T_y, sig) / 100
    trade_usd = np.maximum(mark_usd + s_all * paid_all * vega_pt, 0.5 * mark_usd)

    block_p = np.where(informed, cfg.block_prob_informed, cfg.block_prob_noise) * (size_all > 1)
    is_block = rng.uniform(size=len(t_all)) < block_p * 4

    ts_ms = (start.timestamp() + t_all) * 1000
    df = pd.DataFrame({
        "timestamp": ts_ms.astype(np.int64),
        "trade_id": np.arange(len(t_all)).astype(str),
        "instrument_name": inst["instrument_name"].to_numpy()[j_all],
        "price": trade_usd / S,
        "amount": size_all,
        "direction": np.where(s_all > 0, "buy", "sell"),
        "index_price": S,
        "mark_price": mark_usd / S,
        "iv": 100 * (sig + s_all * paid_all / 100),
        "block_trade_id": np.where(is_block, "B" + pd.Series(np.arange(len(t_all))).astype(str), None),
        "liquidation": None,
        "trade_seq": np.arange(len(t_all)),
        "is_informed": informed,
        "informed_type": itype,
    })
    return df
