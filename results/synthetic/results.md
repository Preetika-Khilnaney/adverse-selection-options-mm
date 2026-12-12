# Results (2026-11-02 08:00:05.397000+00:00 to 2026-11-06 07:59:58.427000+00:00)

- Trades analysed: 42,059 across 54 instruments
- Median spread paid by takers: 0.346 vol points
- Share of toxic trades (hedged impact > median spread): 5s: 5.1%, 60s: 21.1%, 300s: 35.5%

## Hawkes process (taker buys, taker sells)

- Baseline rates: 0.0380 / 0.0388 per second
- Branching matrix: [[0.303, 0.084], [0.078, 0.297]] (spectral radius 0.381)
- Memory: 6.0 s
- Time-rescaling residual means (should be 1): [1.0, 1.0]

## Toxicity models (test period)

| Feature set | AUC (toxic) | corr(pred, realised impact) | AUC vs ground truth |
|---|---|---|---|
| pre_trade | 0.558 | 0.027 | 0.618 |
| rfq | 0.556 | 0.047 | 0.703 |

## Backtest (test period)

| Strategy | Fill rate | Adverse fills | P&L total (USD) | P&L per fill | Hourly Sharpe | Max inventory (lots) |
|---|---|---|---|---|---|---|
| fixed spread | 33.2% | 21.3% | 79,545 | 14.25 | 1.62 | 35.1 |
| GLFT (inventory-aware) | 38.5% | 28.6% | 77,528 | 11.97 | 2.71 | 26.3 |
| GLFT + toxicity (pre-trade) | 37.2% | 27.6% | 78,608 | 12.56 | 2.71 | 27.9 |
| GLFT + toxicity (RFQ) | 37.3% | 27.8% | 81,164 | 12.93 | 2.78 | 27.8 |
| oracle (unattainable) | 42.6% | 14.2% | 113,455 | 15.86 | 3.25 | 31.4 |

### Who gets filled (simulated data only: ground truth known)

| Strategy | Fill rate, informed takers | Fill rate, uninformed takers |
|---|---|---|
| fixed spread | 8.4% | 35.9% |
| GLFT (inventory-aware) | 13.7% | 41.2% |
| GLFT + toxicity (pre-trade) | 11.6% | 40.0% |
| GLFT + toxicity (RFQ) | 11.6% | 40.1% |
| oracle (unattainable) | 16.8% | 45.4% |

### Scaling the toxicity shift

| Model | Scale | Fill rate | Adverse fills | P&L per fill | Hourly Sharpe |
|---|---|---|---|---|---|
| pre_trade | 0.0 | 38.5% | 28.6% | 11.97 | 2.71 |
| pre_trade | 0.5 | 38.0% | 28.1% | 12.29 | 2.72 |
| pre_trade | 1.0 | 37.2% | 27.6% | 12.56 | 2.71 |
| pre_trade | 1.5 | 36.8% | 27.5% | 12.76 | 2.65 |
| pre_trade | 2.0 | 36.6% | 27.6% | 12.58 | 2.71 |
| pre_trade | 3.0 | 36.0% | 27.7% | 13.13 | 2.81 |
| pre_trade | 4.0 | 35.9% | 28.3% | 12.93 | 2.59 |
| rfq | 0.0 | 38.5% | 28.6% | 11.97 | 2.71 |
| rfq | 0.5 | 38.0% | 28.1% | 12.40 | 2.83 |
| rfq | 1.0 | 37.3% | 27.8% | 12.93 | 2.78 |
| rfq | 1.5 | 36.8% | 27.5% | 13.21 | 2.87 |
| rfq | 2.0 | 36.5% | 27.5% | 13.21 | 3.11 |
| rfq | 3.0 | 35.9% | 27.0% | 13.62 | 2.99 |
| rfq | 4.0 | 35.2% | 27.2% | 13.98 | 2.81 |

Figures: fig1_markouts_by_toxicity.png, fig2_cumulative_pnl.png, fig3_frontier.png, fig4_hawkes_qq.png
