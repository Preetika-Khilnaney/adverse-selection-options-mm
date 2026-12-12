import numpy as np
from scipy.optimize import minimize_scalar

from omm import quoting

KW = dict(sigma_iv=0.05, lot_vega=30.0, A=0.1, k=2.0, q_max=20)


def test_skew_direction():
    q = quoting.GLFTQuoter(gamma=5e-3, **KW)
    bid_long, ask_long = q.quotes(5)
    bid_flat, ask_flat = q.quotes(0)
    assert bid_long > bid_flat and ask_long < ask_flat  # long inventory: sell more eagerly


def test_symmetric_at_zero_inventory_up_to_half_lot():
    q = quoting.GLFTQuoter(gamma=5e-3, **KW)
    base, omega = q.half_spread_and_skew()
    bid, ask = q.quotes(0)
    assert np.isclose(bid, base + omega / 2) and np.isclose(ask, base + omega / 2)


def test_risk_neutral_limit_is_one_over_k():
    q = quoting.GLFTQuoter(gamma=1e-9, **KW)
    base, _ = q.half_spread_and_skew()
    assert np.isclose(base, 1 / KW["k"], rtol=1e-3)


def test_adverse_selection_shift_is_exact_for_exponential_intensity():
    """argmax_d A e^{-k d} (1 - e^{-g (d - a)}) / g equals d*(a=0) + a."""
    A, k, g = 1.0, 2.0, 0.7

    def best(a):
        f = lambda d: -A * np.exp(-k * d) * (1 - np.exp(-g * (d - a))) / g
        return minimize_scalar(f, bounds=(a - 5, a + 10), method="bounded", options={"xatol": 1e-10}).x

    d0 = best(0.0)
    assert np.isclose(d0, np.log1p(g / k) / g, atol=1e-6)
    for a in (-0.3, 0.2, 1.1):
        assert np.isclose(best(a), d0 + a, atol=1e-6)


def test_gamma_for_skew_hits_target():
    g = quoting.gamma_for_skew(KW, target_omega=0.04)
    _, omega = quoting.GLFTQuoter(gamma=g, **KW).half_spread_and_skew()
    assert np.isclose(omega, 0.04, rtol=1e-4)
