"""Optimal quoting for an options market maker.

Three layers, each derived in docs/derivations.pdf:

1. **GLFT quotes.** Closed-form approximation (Gueant, Lehalle & Fernandez-Tapia,
   2013) of the HJB solution for a market maker with CARA utility, exponential
   fill intensity Lambda(delta) = A exp(-k delta) and inventory q (in lots):

       delta_bid(q) ~ (1/gamma) ln(1 + gamma/k) + (2q + 1)/2 * omega
       delta_ask(q) ~ (1/gamma) ln(1 + gamma/k) - (2q - 1)/2 * omega
       omega = sqrt( sigma^2 gamma / (2 k A) * (1 + gamma/k)^(1 + k/gamma) )

2. **Vega reduction.** Following Baldacci, Bergault & Gueant (2021), a book of
   options on one underlying is approximated by its aggregate vega, so the
   high-dimensional inventory collapses to a scalar. We quote in *volatility
   points*: the "asset" is one lot of vega exposure whose price moves with the
   implied-volatility level (volatility of volatility sigma_iv).

3. **Adverse-selection shift.** If a fill on one side is followed by an expected
   adverse move ``a`` (same units as delta), the Hamiltonian is maximised at
   delta* + a: the optimal quote shifts out by exactly the expected adverse move
   (and *in* for flow predicted to be benign, a < 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class IntensityFit:
    A: float  # fills per second at zero distance from the reference price
    k: float  # decay of fill probability per unit of distance (1 / vol point)


def calibrate_intensity(paid_over_mark: np.ndarray, horizon_seconds: float) -> IntensityFit:
    """Fit Lambda(delta) = A exp(-k delta) from what takers paid over the mark.

    ``paid_over_mark`` is, for every taker trade, s * (P - M) expressed in the
    quoting unit (vol points): how far from the mark the taker was willing to
    trade. A quote at distance delta would have been hit by every taker with
    paid >= delta, so the survival function of ``paid`` *is* the fill-intensity
    curve. For an exponential tail the MLE of k is 1 / mean(paid | paid > 0).
    """
    paid = np.asarray(paid_over_mark, dtype=float)
    paid = paid[np.isfinite(paid)]
    pos = paid[paid > 0]
    if len(pos) < 10:
        raise ValueError("Not enough trades above the mark to calibrate the intensity.")
    k = 1.0 / pos.mean()
    A = len(pos) / horizon_seconds
    return IntensityFit(A=float(A), k=float(k))


@dataclass
class GLFTQuoter:
    """GLFT quotes in vol points for an inventory measured in vega lots.

    gamma     risk aversion (1 / USD)
    sigma_iv  volatility of implied volatility (vol points / sqrt(second))
    lot_vega  USD per vol point of one lot (the inventory unit)
    A, k      fill intensity parameters (per second, per vol point)
    q_max     inventory limit in lots: beyond it the side that adds risk is pulled
    """

    gamma: float
    sigma_iv: float
    lot_vega: float
    A: float
    k: float
    q_max: float = 20.0

    def _lot_params(self):
        # Express everything per lot, in USD, so that the original GLFT
        # formula (inventory = integer number of units) applies verbatim.
        sigma_lot = self.lot_vega * self.sigma_iv      # USD / sqrt(s)
        k_lot = self.k / self.lot_vega                 # 1 / USD
        return sigma_lot, k_lot

    def half_spread_and_skew(self):
        sigma_lot, k_lot = self._lot_params()
        g = self.gamma
        base = (1.0 / g) * np.log1p(g / k_lot)                       # USD per lot
        omega = np.sqrt(sigma_lot**2 * g / (2 * k_lot * self.A)
                        * (1 + g / k_lot) ** (1 + k_lot / g))       # USD per lot
        return base / self.lot_vega, omega / self.lot_vega          # vol points

    def quotes(self, q_lots):
        """Distances (bid, ask) from the reference price, in vol points.

        Positive inventory (long vega) -> bid moves away, ask moves in.
        """
        base, omega = self.half_spread_and_skew()
        q = np.asarray(q_lots, dtype=float)
        bid = base + (2 * q + 1) / 2 * omega
        ask = base - (2 * q - 1) / 2 * omega
        bid = np.where(q >= self.q_max, np.inf, bid)
        ask = np.where(q <= -self.q_max, np.inf, ask)
        return bid, ask


def gamma_for_skew(quoter_kwargs: dict, target_omega: float, lo=1e-8, hi=10.0) -> float:
    """Risk aversion at which the per-lot skew omega equals ``target_omega``.

    omega increases monotonically with gamma, so bisection in log space works.
    A practical rule: pick the target so that at the inventory limit the skew
    equals the half-spread, i.e. target_omega = 2 * base / q_max.
    """
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        _, omega = GLFTQuoter(gamma=mid, **quoter_kwargs).half_spread_and_skew()
        if omega < target_omega:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def adverse_selection_shift(delta, expected_adverse_move, floor=0.0):
    """Shift a quote by the expected adverse move of a fill on that side.

    Exact result for exponential intensities (see derivations, Prop. 3):
    argmax_d Lambda(d) * (1 - exp(-gamma (d - a - p))) = d*(p) + a.
    """
    return np.maximum(np.asarray(delta) + np.asarray(expected_adverse_move), floor)
