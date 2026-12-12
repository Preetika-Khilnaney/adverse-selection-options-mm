# Toxicity-Aware Options Market Making

**Can an options market maker detect informed ("toxic") order flow from information available at quoting time, and does pricing that prediction into its quotes reduce adverse fills without giving up most of its profitable uninformed flow?**

A market maker earns the spread on uninformed flow and loses on informed flow. This project builds the pieces of a quoting system that tries to tell the two apart:

1. **Markouts.** Split every trade's outcome into *spread earned* and *information revealed*, using delta-hedged markouts that account for hedge latency.
2. **Order-flow dynamics.** Model the clustering of taker buys and sells with a bivariate **Hawkes process**, fitted by maximum likelihood (profiled, with an analytic gradient) and checked with the time-rescaling theorem.
3. **Toxicity prediction.** Predict each trade's expected adverse move from ex-ante features only, in two settings: *pre-trade* (continuous quoting) and *RFQ* (size and block flag visible).
4. **Optimal quoting.** Derive quotes from the **HJB equation** (Avellaneda-Stoikov / Guéant-Lehalle-Fernandez-Tapia), reduce an option book to a single **vega inventory** (Baldacci-Bergault-Guéant), and prove that for exponential fill intensities the optimal response to a predicted adverse move is an **exact additive shift** of the quote.
5. **Backtest.** Replay strategies on held-out trades: fixed spread, inventory-aware GLFT, GLFT + toxicity shift, and an unattainable oracle.

All derivations are in [`docs/derivations.pdf`](docs/derivations.pdf).

## Data

Real data: every Deribit crypto-options trade is public and free through Deribit's history API (no account needed). `scripts/download.py` pulls a date range. Crypto options are used as an open, high-quality testbed; the method is asset-class generic.

Validation data: before trusting any result on real data, the pipeline is run on a **simulated option market with planted informed traders**, so we can check whether the method actually finds them (`src/omm/synthetic.py`). Two kinds are planted: directional traders who see the index a few seconds ahead, and volatility-informed traders who see the implied-vol level a few minutes ahead.

## Results

### 1. Real Deribit data: BTC options, 2–8 November 2026

53,355 trades across 858 instruments. 48,760 are screen trades; 1,574 negotiated block trades and 4,458 multi-leg package legs are excluded from fills because they never hit a market maker's screen quotes. Trained on the first 60% of the week, tested on the last 40%. Full output: [`results/deribit/results.md`](results/deribit/results.md).

| Strategy | Fill rate | Adverse fills | P&L total (USD) | P&L per fill (USD) | Hourly Sharpe |
|---|---|---|---|---|---|
| Fixed spread | 18.4% | 15.1% | 3,105 | 0.86 | 0.10 |
| GLFT (inventory-aware) | 24.2% | 23.7% | 5,947 | 1.26 | 0.16 |
| GLFT + toxicity (pre-trade) | 22.7% | 20.5% | 7,914 | 1.78 | 0.26 |
| GLFT + toxicity (pre-trade, shift ×4) | 19.8% | 16.6% | — | 2.86 | 0.45 |
| Oracle (unattainable) | 22.1% | 12.7% | 16,693 | 3.87 | 0.53 |

Findings:
- **Toxic flow is predictable before the trade.** From pre-trade information alone, the model ranks toxic trades with AUC 0.79 (correlation 0.33 between predicted and realised impact). A model on order-flow features only (Hawkes intensities, flow imbalance, index momentum, timing), with no option attributes at all, still reaches AUC 0.75.
- **Pricing it in pays.** Adding the predicted adverse move to the quote cuts adverse fills from 23.7% to 20.5% and raises P&L per fill by 41% and hourly Sharpe from 0.16 to 0.26, while the fill rate falls only from 24.2% to 22.7%. Scaling the shift up moves further along the trade-off: at ×4, adverse fills fall to 16.6% and Sharpe reaches 0.45, close to the oracle's 0.53.
- **Toxicity is concentrated and fast.** Almost all of it sits in the top fifth of predicted trades, and it arrives within the first 5 seconds, before the delta hedge is on (`fig1_markouts_by_toxicity.png`). The informed flow is mainly directional, so faster hedging is worth about as much as wider quotes.
- **Index momentum in the option's delta direction is the strongest dynamic signal**, followed by delta-weighted order flow and the Hawkes intensity of same-side flow.
- **RFQ information adds little here** (AUC 0.797 vs 0.794), because negotiated blocks are excluded from the fills; only trade size remains.
- **Order flow is self-exciting but short-lived:** a fitted branching ratio of about 0.37 and a memory under a second, once same-millisecond sweeps are merged into single parent orders.

One week of one underlying is a small sample: treat these as first evidence, not a trading result.

### 2. Validation on a simulated market (ground truth known)

Before trusting real-data results, the pipeline is run on a simulated market with planted informed traders. Full output: [`results/synthetic/results.md`](results/synthetic/results.md).

| Strategy | Hourly Sharpe | Max inventory (lots) | Informed fill rate | Uninformed fill rate |
|---|---|---|---|---|
| Fixed spread | 1.71 | 22.0 | 9.4% | 38.5% |
| GLFT (inventory-aware) | 4.30 | 11.2 | 11.6% | 41.4% |
| GLFT + toxicity (pre-trade) | 4.22 | 10.4 | 9.6% | 39.5% |
| GLFT + toxicity (RFQ) | 4.43 | 11.2 | 9.6% | 39.6% |

The toxicity shift cuts fills against informed traders by 17% while losing only about 5% of uninformed fills, and the method identifies informed traders better than chance (AUC 0.61 pre-trade, 0.64 with trade size). The size of these effects depends on how informed traders were planted; the simulation checks the method, the real data measures the effect.

### What the real data taught the method

The first run on real data exposed three measurement problems that the simulation did not, and fixing them changed the conclusions:
1. A volatility level built as the median IV of whatever traded each minute was dominated by *composition* noise (3.7 vol points a minute). It is now chain-linked from same-instrument IV changes (0.07 vol points a minute).
2. 32% of trades share a millisecond with another trade (sweeps and packages). They are merged into parent orders for the Hawkes process.
3. Block trades and package legs are excluded from fills.

## How to run

```bash
pip install -r requirements.txt

# 1. Validate on the simulated market (no internet needed, ~15 s)
python scripts/run_study.py --synthetic --out results/synthetic

# 2. Download one week of real BTC option trades (~100-300k trades)
python scripts/download.py --currency BTC --start 2026-11-02 --end 2026-11-09 --out data/btc_week.csv.gz

# 3. Run the study on real data
python scripts/run_study.py --data data/btc_week.csv.gz --out results/deribit

# Tests (Greeks vs finite differences, Hawkes MLE recovery, exact quote shift, no look-ahead)
python -m pytest -q
```

Useful options: `--horizon` (markout horizon, default 60 s), `--hedge-latency` (default 5 s), `--q-max` (inventory limit in vega lots), `--clip` (max contracts per fill).

## Project structure

```
src/omm/
  bs.py            Black-Scholes prices, Greeks, implied volatility
  hawkes.py        multivariate Hawkes: simulation, profiled MLE, time-rescaling residuals
  markouts.py      hedged markouts and spread / impact decomposition
  toxicity.py      ex-ante features, toxicity models, evaluation
  quoting.py       GLFT quotes, vega lots, intensity calibration, adverse-selection shift
  backtest.py      markout-based replay of quoting strategies
  synthetic.py     simulated market with planted informed traders
  data_deribit.py  Deribit history API downloader
scripts/           download.py, run_study.py
tests/             unit and end-to-end tests
docs/              derivations.tex / derivations.pdf
results/           outputs (tables, figures, JSON)
```

## Limitations

- The exchange mark price is used as fair value. On Deribit, 38% of screen trades print on the other side of the mark, so the mark is a noisy reference; order-book mid prices would be better.
- One week of BTC options; the test period is under three days.
- No queue position or competition: a filled trade might in reality have gone to a faster market maker.
- The vega approximation assumes parallel implied-volatility moves; skew and term-structure risk are not hedged.
- Inventory is not carried for theta and gamma beyond the markout horizon.
- Crypto options are a testbed; parameters, and possibly conclusions, differ for rates or commodities.

## References

- Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*, Quantitative Finance.
- Guéant, Lehalle & Fernandez-Tapia (2013), *Dealing with the inventory risk*, Mathematics and Financial Economics.
- Baldacci, Bergault & Guéant (2021), *Algorithmic market making for options*, Quantitative Finance.
- Barzykin, Bergault, Guéant & Lemmel (2025), *Optimal quoting under adverse selection and price reading*, arXiv:2508.20225.
- Glosten & Milgrom (1985), *Bid, ask and transaction prices…*, Journal of Financial Economics.
- Hawkes (1971), *Spectra of some self-exciting and mutually exciting point processes*, Biometrika.
