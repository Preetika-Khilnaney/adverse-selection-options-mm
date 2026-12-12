"""Ex-ante toxicity features and models.

Every feature for trade n uses only information available *before* trade n
arrives (strictly earlier trades), except the two "RFQ" attributes (size and
block flag), which a market maker sees only when a request for quote arrives.
They are kept in a separate feature set so the two settings are never mixed.

Features are *side-conditional*: a market maker posts a bid and an ask, and
the toxicity of a fill on the ask (a taker buy) can differ from one on the
bid. So "same-side" quantities are measured relative to the trade's sign s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from . import hawkes

PRE_TRADE = [
    "lam_same", "lam_opp", "lam_ratio",
    "ofi_same_30", "ofi_same_300", "dflow_aligned_30", "dflow_aligned_300",
    "ret_aligned_30", "ret_aligned_300",
    "moneyness", "abs_delta", "log_T_days", "is_call",
    "log_dt_inst", "log_dt_any",
]
RFQ = PRE_TRADE + ["log_size", "is_block"]


def _window_sum(t, x, window):
    """sum of x_k over t - window <= t_k < t (strictly earlier trades)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.searchsorted(t, t - window, side="left")
    hi = np.searchsorted(t, t, side="left")  # excludes simultaneous and current trades
    return c[hi] - c[lo]


def parent_events(df: pd.DataFrame):
    """Collapse trades into parent orders for the Hawkes process.

    Trades with the same timestamp and the same taker direction are one order
    (a sweep through several price levels, or the legs of a package), so they
    count as a single event. Returns (times, marks, parent_index_of_each_trade).
    Opposite-direction parents that share a millisecond are ordered by 1 ms.
    """
    t = df["t"].to_numpy()
    mark = np.where(df["s"].to_numpy() > 0, 0, 1)
    key = pd.DataFrame({"t": t, "m": mark})
    pid = key.groupby(["t", "m"], sort=True).ngroup().to_numpy()
    parents = key.groupby(pid).first()
    pt = parents["t"].to_numpy()
    pt = pt + 1e-3 * pd.Series(pt).groupby(pt).cumcount().to_numpy()
    return pt, parents["m"].to_numpy(), pid


def fit_hawkes(df: pd.DataFrame) -> hawkes.HawkesParams:
    """Bivariate Hawkes on parent taker buys (0) and sells (1) for the whole underlying."""
    pt, pm, _ = parent_events(df)
    return hawkes.fit(pt, pm, d=2, beta_bounds=(1e-4, 50.0))


def build_features(df: pd.DataFrame, hp: hawkes.HawkesParams) -> pd.DataFrame:
    df = df.sort_values("t", kind="stable").reset_index(drop=True).copy()
    t = df["t"].to_numpy()
    s = df["s"].to_numpy()
    marks = np.where(s > 0, 0, 1)
    pt, pm, pid = parent_events(df)
    lam = hawkes.intensity_before_events(pt - pt[0], pm, hp)[pid]  # before each trade's parent order
    df["lam_same"] = lam[np.arange(len(df)), marks]
    df["lam_opp"] = lam[np.arange(len(df)), 1 - marks]
    df["lam_ratio"] = np.log(df["lam_same"] / df["lam_opp"])

    amt = df["amount"].to_numpy()
    dlt = df["delta"].to_numpy()
    d_sign = np.sign(s * dlt)  # +1 if this trade adds long delta for the taker
    for w in (30, 300):
        df[f"ofi_same_{w}"] = s * _window_sum(t, s * amt, w)
        df[f"dflow_aligned_{w}"] = d_sign * _window_sum(t, s * amt * dlt, w)
        S = df["S"].to_numpy()
        S_past = np.interp(t - w, t, S, left=S[0])
        df[f"ret_aligned_{w}"] = d_sign * np.log(S / S_past) * 1e4  # basis points

    df["abs_delta"] = np.abs(dlt)
    df["log_T_days"] = np.log(df["T"] * 365)
    df["is_call"] = df["is_call"].astype(float)
    prev_inst = df.groupby("instrument_name")["t"].shift(1)
    df["log_dt_inst"] = np.log1p((df["t"] - prev_inst).fillna(3600).clip(upper=3600))
    df["log_dt_any"] = np.log1p(df["t"].diff().fillna(60).clip(upper=600))
    df["log_size"] = np.log(df["amount"])
    df["is_block"] = df["block_trade_id"].notna().astype(float)  # RFQ attribute only
    return df


@dataclass
class ToxicityModel:
    features: list
    regressor: HistGradientBoostingRegressor   # E[hedged impact | x], vol points
    classifier: HistGradientBoostingClassifier  # P(toxic | x)

    def expected_impact(self, X: pd.DataFrame) -> np.ndarray:
        return self.regressor.predict(X[self.features])

    def p_toxic(self, X: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(X[self.features])[:, 1]


def train(train_df: pd.DataFrame, features: list, horizon: int, seed: int = 0) -> ToxicityModel:
    d = train_df.dropna(subset=[f"hedged_impact_{horizon}"])
    y = d[f"hedged_impact_{horizon}"].clip(*d[f"hedged_impact_{horizon}"].quantile([0.01, 0.99]))
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                        min_samples_leaf=100, l2_regularization=1.0,
                                        early_stopping=True, random_state=seed)
    reg.fit(d[features], y)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=100, l2_regularization=1.0,
                                         early_stopping=True, random_state=seed)
    clf.fit(d[features], d[f"toxic_{horizon}"].astype(int))
    return ToxicityModel(features, reg, clf)


def evaluate(model: ToxicityModel, test_df: pd.DataFrame, horizon: int) -> dict:
    d = test_df.dropna(subset=[f"hedged_impact_{horizon}"])
    p = model.p_toxic(d)
    out = {"n_test": int(len(d)),
           "base_rate_toxic": float(d[f"toxic_{horizon}"].mean()),
           "auc_toxic": float(roc_auc_score(d[f"toxic_{horizon}"].astype(int), p))}
    pred = model.expected_impact(d)
    out["corr_pred_vs_realised_impact"] = float(np.corrcoef(pred, d[f"hedged_impact_{horizon}"])[0, 1])
    if "is_informed" in d and d["is_informed"].nunique() == 2:
        out["auc_informed_ground_truth"] = float(roc_auc_score(d["is_informed"], p))
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    out["mm_pnl_by_decile"] = d.groupby(dec)[f"mm_pnl_{horizon}"].mean().round(3).tolist()
    return out
