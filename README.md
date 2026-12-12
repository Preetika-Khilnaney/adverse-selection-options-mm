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

### 1. Validation on the simulated market (ground truth known)

4 days, 42,059 trades, 54 instruments; trained on the first 60%, tested on the last 40%. Full output: [`results/synthetic/results.md`](results/synthetic/results.md).

| Strategy | Fill rate | Adverse fills | P&L per fill (USD) | Hourly Sharpe | Max inventory (lots) | Informed fill rate | Uninformed fill rate |
|---|---|---|---|---|---|---|---|
| Fixed spread | 33.2% | 21.3% | 14.25 | 1.62 | 35.1 | 8.4% | 35.9% |
| GLFT (inventory-aware) | 38.5% | 28.6% | 11.97 | 2.71 | 26.3 | 13.7% | 41.2% |
| GLFT + toxicity (pre-trade) | 37.2% | 27.6% | 12.56 | 2.71 | 27.9 | 11.6% | 40.0% |
| GLFT + toxicity (RFQ) | 37.3% | 27.8% | 12.93 | 2.78 | 27.8 | 11.6% | 40.1% |
| Oracle (unattainable) | 42.6% | 14.2% | 15.86 | 3.25 | 31.4 | 16.8% | 45.4% |

What this shows:
- **Inventory control works:** GLFT skewing raises the hourly Sharpe from 1.62 to 2.71 and cuts peak inventory by a quarter, at a small cost in total P&L.
- **The toxicity shift filters informed flow selectively:** with RFQ features it cuts the informed fill rate from 13.7% to 11.6% (−15%) while the uninformed fill rate falls only from 41.2% to 40.1% (−3%); P&L per fill rises 8%. Scaling the shift up (see the frontier table in the full results) trades more fill rate for more edge.
- **Detection is hard before the trade:** ranking trades by predicted toxicity, the model separates informed from uninformed takers with AUC 0.70 using RFQ information, but only 0.62 from pre-trade information alone. Seeing the request (size, block) matters.
- **The gap to the oracle is large:** most adverse selection here is not predictable from these features, which bounds what any quoting rule can achieve.

These numbers validate the *method*. The *size* of the effect depends on how informed traders were planted, so it says nothing yet about real markets.

### 2. Real Deribit data

_To be filled in after running the study on downloaded trades (see below)._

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
