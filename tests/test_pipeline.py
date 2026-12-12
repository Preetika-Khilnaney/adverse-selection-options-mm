"""End-to-end checks on a short simulated market."""
import numpy as np

from omm import markouts, synthetic, toxicity


def _small_market():
    raw = synthetic.generate(synthetic.MarketConfig(days=1.0, seed=11))
    return markouts.add_markouts(markouts.prepare(raw), horizons=(5, 60), hedge_latency=5.0)


def test_informed_traders_are_worse_for_the_market_maker():
    df = _small_market()
    pnl = df.groupby("is_informed")["mm_pnl_60"].mean()
    assert pnl[True] < pnl[False]


def test_features_use_no_future_information():
    df = _small_market()
    hp = toxicity.fit_hawkes(df)
    full = toxicity.build_features(df, hp)
    cut = df["t"].quantile(0.5)
    part = toxicity.build_features(df[df["t"] <= cut], hp)
    cols = toxicity.PRE_TRADE
    a = full[full["t"] <= cut][cols].to_numpy()
    b = part[cols].to_numpy()
    assert np.allclose(a, b, equal_nan=True)  # truncating the future changes nothing
