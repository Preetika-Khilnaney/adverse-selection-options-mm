"""Black-Scholes in forward form (r = 0), vectorised with NumPy.

Deribit options are European and quoted against an index; with zero rates
the forward equals the index, so the Black (1976) formula applies with F = S.

All functions accept scalars or arrays. Time is in years, volatility is a decimal.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _d1_d2(S, K, T, sigma):
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    T = np.maximum(T, 1e-10)
    sigma = np.maximum(sigma, 1e-8)
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * vol_sqrt_t**2) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x) ** 2) / SQRT_2PI


def price(S, K, T, sigma, is_call):
    """Option value in the same currency as S and K."""
    d1, d2 = _d1_d2(S, K, T, sigma)
    call = S * ndtr(d1) - K * ndtr(d2)
    put = call - S + K  # put-call parity with r = 0
    return np.where(is_call, call, put)


def delta(S, K, T, sigma, is_call):
    d1, _ = _d1_d2(S, K, T, sigma)
    return np.where(is_call, ndtr(d1), ndtr(d1) - 1.0)


def gamma(S, K, T, sigma):
    d1, _ = _d1_d2(S, K, T, sigma)
    T = np.maximum(np.asarray(T), 1e-10)
    return norm_pdf(d1) / (np.asarray(S) * np.asarray(sigma) * np.sqrt(T))


def vega(S, K, T, sigma):
    """dV/dsigma per 1.00 of volatility (divide by 100 for 'per vol point')."""
    d1, _ = _d1_d2(S, K, T, sigma)
    T = np.maximum(np.asarray(T), 1e-10)
    return np.asarray(S) * norm_pdf(d1) * np.sqrt(T)


def implied_vol(target, S, K, T, is_call, lo=1e-3, hi=5.0, tol=1e-8, max_iter=100):
    """Implied volatility by safeguarded Newton iteration with bisection fallback."""
    target, S, K, T = map(np.asarray, (target, S, K, T))
    is_call = np.asarray(is_call)
    a = np.full(np.broadcast(target, S, K, T).shape, lo, dtype=float)
    b = np.full_like(a, hi)
    x = np.full_like(a, 0.6)
    for _ in range(max_iter):
        f = price(S, K, T, x, is_call) - target
        a = np.where(f < 0, x, a)
        b = np.where(f > 0, x, b)
        v = vega(S, K, T, x)
        newton = x - f / np.maximum(v, 1e-12)
        inside = (newton > a) & (newton < b)
        x_new = np.where(inside, newton, 0.5 * (a + b))
        if np.all(np.abs(x_new - x) < tol):
            x = x_new
            break
        x = x_new
    return x
