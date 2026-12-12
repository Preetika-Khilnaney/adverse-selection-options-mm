"""Toxicity-aware options market making.

Modules
-------
bs            Black-Scholes prices and Greeks (forward/futures form, r = 0).
hawkes        Multivariate exponential Hawkes processes: simulation and MLE.
quoting       Optimal quotes: GLFT approximation, vega reduction, adverse-selection shift.
data_deribit  Downloader for public Deribit option trades.
synthetic     Simulated option market with planted informed traders (ground truth).
markouts      Markout computation and spread / price-impact decomposition.
toxicity      Ex-ante features and the toxicity classifier.
backtest      Markout-based replay of quoting strategies on historical trades.
"""

__version__ = "0.1.0"
