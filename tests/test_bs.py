import numpy as np

from omm import bs

S, K, T, SIG = 95_000.0, np.array([80_000.0, 95_000.0, 110_000.0]), 30 / 365, 0.55


def test_put_call_parity():
    c = bs.price(S, K, T, SIG, True)
    p = bs.price(S, K, T, SIG, False)
    assert np.allclose(c - p, S - K)


def test_greeks_match_finite_differences():
    h = 1e-3 * S
    for is_call in (True, False):
        fd_delta = (bs.price(S + h, K, T, SIG, is_call) - bs.price(S - h, K, T, SIG, is_call)) / (2 * h)
        assert np.allclose(bs.delta(S, K, T, SIG, is_call), fd_delta, rtol=1e-4, atol=1e-6)
    fd_gamma = (bs.price(S + h, K, T, SIG, True) - 2 * bs.price(S, K, T, SIG, True)
                + bs.price(S - h, K, T, SIG, True)) / h**2
    assert np.allclose(bs.gamma(S, K, T, SIG), fd_gamma, rtol=1e-3)
    e = 1e-5
    fd_vega = (bs.price(S, K, T, SIG + e, True) - bs.price(S, K, T, SIG - e, True)) / (2 * e)
    assert np.allclose(bs.vega(S, K, T, SIG), fd_vega, rtol=1e-5)


def test_implied_vol_round_trip():
    vols = np.array([0.2, 0.55, 1.4])
    for is_call in (True, False):
        prices = bs.price(S, K, T, vols, is_call)
        assert np.allclose(bs.implied_vol(prices, S, K, T, is_call), vols, atol=1e-7)
