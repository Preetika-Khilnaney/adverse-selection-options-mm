"""Multivariate Hawkes processes with an exponential kernel and a shared decay.

Model (d event types, e.g. d = 2 for taker buys / taker sells):

    lambda_i(t) = mu_i + sum_j alpha_ij * beta * sum_{t_k^j < t} exp(-beta (t - t_k^j))

* ``mu``    (d,)   baseline intensities (events per second)
* ``alpha`` (d, d) branching ratios: alpha_ij is the expected number of type-i
                   events directly triggered by one type-j event
* ``beta``  scalar decay rate (1/seconds); 1/beta is the memory length

The process is stationary iff the spectral radius of ``alpha`` is below 1.

Estimation is by maximum likelihood. For a fixed beta the log-likelihood is
concave in (mu, alpha), so we profile: an outer one-dimensional search over
log(beta) and an inner concave maximisation with an analytic gradient.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

try:  # numba makes the O(n) recursions ~100x faster; pure Python still works.
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap if not (args and callable(args[0])) else args[0]


@dataclass
class HawkesParams:
    mu: np.ndarray
    alpha: np.ndarray
    beta: float

    @property
    def branching_spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.alpha))))

    def stationary_rates(self) -> np.ndarray:
        """E[lambda] = (I - alpha)^{-1} mu for a stationary process."""
        d = len(self.mu)
        return np.linalg.solve(np.eye(d) - self.alpha, self.mu)


# --------------------------------------------------------------------------- #
# Recursions
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _decayed_counts(times, marks, d, beta):
    """R[n, j] = sum_{k < n, mark_k = j} exp(-beta (t_n - t_k)), i.e. the
    kernel memory of each type just *before* event n."""
    n = times.shape[0]
    R = np.zeros((n, d))
    state = np.zeros(d)
    for i in range(n):
        if i > 0:
            decay = np.exp(-beta * (times[i] - times[i - 1]))
            for j in range(d):
                state[j] *= decay
        for j in range(d):
            R[i, j] = state[j]
        state[marks[i]] += 1.0
    return R


def intensity_before_events(times, marks, params: HawkesParams) -> np.ndarray:
    """lambda_i(t_n-) for every event n and every type i. Shape (n, d).

    Only uses events strictly before t_n, so it is a valid ex-ante feature.
    """
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=np.int64)
    d = len(params.mu)
    R = _decayed_counts(times, marks, d, params.beta)
    return params.mu[None, :] + params.beta * R @ params.alpha.T


# --------------------------------------------------------------------------- #
# Likelihood
# --------------------------------------------------------------------------- #
def _sufficient_stats(times, marks, d, beta, T):
    R = _decayed_counts(times, marks, d, beta)
    # Integrated kernel mass of each event up to T: 1 - exp(-beta (T - t_k))
    G = np.zeros(d)
    tail = 1.0 - np.exp(-beta * (T - times))
    for j in range(d):
        G[j] = tail[marks == j].sum()
    return R, G


def log_likelihood(times, marks, params: HawkesParams, T: float | None = None) -> float:
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=np.int64)
    d = len(params.mu)
    T = float(times[-1]) if T is None else float(T)
    R, G = _sufficient_stats(times, marks, d, params.beta, T)
    lam = params.mu[marks] + params.beta * np.einsum("nj,nj->n", R, params.alpha[marks])
    compensator = params.mu.sum() * T + (params.alpha * G[None, :]).sum()
    return float(np.log(lam).sum() - compensator)


def _fit_given_beta(times, marks, d, beta, T, x0=None):
    """Maximise the concave log-likelihood over (mu, alpha) for fixed beta.

    Parametrised in logs to keep everything positive.
    """
    R, G = _sufficient_stats(times, marks, d, beta, T)
    n = len(times)
    onehot = np.zeros((n, d))
    onehot[np.arange(n), marks] = 1.0
    BR = beta * R  # (n, d)

    def unpack(x):
        return np.exp(x[:d]), np.exp(x[d:]).reshape(d, d)

    def nll(x):
        mu, alpha = unpack(x)
        lam = mu[marks] + np.einsum("nj,nj->n", BR, alpha[marks])
        lam = np.maximum(lam, 1e-300)
        val = -(np.log(lam).sum() - mu.sum() * T - (alpha * G[None, :]).sum())
        w = 1.0 / lam  # d log(lam_n) / d lam_n
        g_mu = -(onehot.T @ w - T)                       # (d,)
        g_alpha = -((onehot * w[:, None]).T @ BR - G[None, :])  # (d, d)
        grad = np.concatenate([g_mu * mu, (g_alpha * alpha).ravel()])
        return val, grad

    if x0 is None:
        rate = np.bincount(marks, minlength=d) / T
        x0 = np.concatenate([np.log(0.5 * rate + 1e-9), np.log(np.full(d * d, 0.1))])
    res = minimize(nll, x0, jac=True, method="L-BFGS-B")
    mu, alpha = unpack(res.x)
    return -res.fun, HawkesParams(mu=mu, alpha=alpha, beta=beta), res.x


def fit(times, marks, d: int | None = None, T: float | None = None,
        beta_bounds=(1e-3, 50.0)) -> HawkesParams:
    """Maximum-likelihood fit. ``times`` in seconds (sorted), ``marks`` in 0..d-1."""
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=np.int64)
    order = np.argsort(times, kind="stable")
    times, marks = times[order] - times[order][0], marks[order]
    d = int(marks.max()) + 1 if d is None else d
    T = float(times[-1]) if T is None else float(T)

    cache = {}

    def neg_profile(log_beta):
        ll, params, _ = _fit_given_beta(times, marks, d, float(np.exp(log_beta)), T)
        cache[log_beta] = params
        return -ll

    res = minimize_scalar(neg_profile, bounds=tuple(np.log(beta_bounds)), method="bounded",
                          options={"xatol": 1e-3})
    best = cache.get(res.x)
    if best is None:
        _, best, _ = _fit_given_beta(times, marks, d, float(np.exp(res.x)), T)
    return best


def time_rescaling_residuals(times, marks, params: HawkesParams):
    """Goodness of fit by the time-rescaling theorem.

    If the model is right, the compensator increments between consecutive
    type-i events, Lambda_i(t_{k+1}^i) - Lambda_i(t_k^i), are i.i.d. Exp(1).
    Lambda_i(t_n) = mu_i t_n + sum_j alpha_ij (N_j(t_n-) - R_nj).
    Returns a list (one array per type) of increments.
    """
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=np.int64)
    d = len(params.mu)
    R = _decayed_counts(times, marks, d, params.beta)
    onehot = np.zeros((len(times), d))
    onehot[np.arange(len(times)), marks] = 1.0
    N_before = np.cumsum(onehot, axis=0) - onehot
    comp = params.mu[None, :] * times[:, None] + (N_before - R) @ params.alpha.T
    return [np.diff(comp[marks == i, i]) for i in range(d)]


# --------------------------------------------------------------------------- #
# Simulation (Ogata thinning) -- used for tests and the synthetic market
# --------------------------------------------------------------------------- #
def simulate(params: HawkesParams, T: float, rng: np.random.Generator | None = None):
    """Simulate on [0, T]. Returns (times, marks)."""
    rng = np.random.default_rng() if rng is None else rng
    d = len(params.mu)
    beta = params.beta
    t = 0.0
    state = np.zeros(d)  # decayed counts per type
    times, marks = [], []
    while True:
        lam_bar = params.mu.sum() + beta * (params.alpha @ state).sum()
        w = rng.exponential(1.0 / lam_bar)
        t_new = t + w
        if t_new > T:
            break
        state *= np.exp(-beta * w)
        t = t_new
        lam = params.mu + beta * params.alpha @ state
        u = rng.uniform(0, lam_bar)
        if u <= lam.sum():
            m = int(np.searchsorted(np.cumsum(lam), u))
            m = min(m, d - 1)
            times.append(t)
            marks.append(m)
            state[m] += 1.0
    return np.asarray(times), np.asarray(marks, dtype=np.int64)
