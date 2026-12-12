# Results (2026-11-02 08:00:05.397000+00:00 to 2026-11-06 07:59:58.427000+00:00)

- Trades analysed: 42,059 across 54 instruments (40,825 screen trades; 1,226 block and 8 multi-leg trades excluded from fills)
- Median spread paid by takers: 0.346 vol points
- Share of toxic trades (hedged impact > median spread): 5s: 4.3%, 60s: 13.4%, 300s: 33.5%

## Hawkes process (taker buys, taker sells)

- Baseline rates: 0.0380 / 0.0388 per second
- Branching matrix: [[0.303, 0.084], [0.078, 0.297]] (spectral radius 0.381)
- Memory: 6.0 s
- Time-rescaling residual means (should be 1): [1.0, 1.0]

## Toxicity models (test period)

| Feature set | AUC (toxic) | corr(pred, realised impact) | AUC vs ground truth |
|---|---|---|---|
| pre_trade | 0.614 | 0.023 | 0.610 |
| rfq | 0.617 | 0.028 | 0.639 |

## Backtest (test period)

| Strategy | Fill rate | Adverse fills | P&L total (USD) | P&L per fill | Hourly Sharpe | Max inventory (lots) |
|---|---|---|---|---|---|---|
| fixed spread | 36.1% | 16.4% | 57,902 | 9.82 | 1.71 | 22.0 |
| GLFT (inventory-aware) | 39.0% | 19.8% | 57,451 | 9.02 | 4.30 | 11.2 |
| GLFT + toxicity (pre-trade) | 37.1% | 18.3% | 59,014 | 9.74 | 4.22 | 10.4 |
| GLFT + toxicity (RFQ) | 37.1% | 18.2% | 59,060 | 9.74 | 4.43 | 11.2 |
| oracle (unattainable) | 42.1% | 9.3% | 71,853 | 10.45 | 4.53 | 15.3 |

### Who gets filled (simulated data only: ground truth known)

| Strategy | Fill rate, informed takers | Fill rate, uninformed takers |
|---|---|---|
| fixed spread | 9.4% | 38.5% |
| GLFT (inventory-aware) | 11.6% | 41.4% |
| GLFT + toxicity (pre-trade) | 9.6% | 39.5% |
| GLFT + toxicity (RFQ) | 9.6% | 39.6% |
| oracle (unattainable) | 14.8% | 44.5% |

### Scaling the toxicity shift

| Model | Scale | Fill rate | Adverse fills | P&L per fill | Hourly Sharpe |
|---|---|---|---|---|---|
| pre_trade | 0.0 | 39.0% | 19.8% | 9.02 | 4.30 |
| pre_trade | 0.5 | 38.0% | 19.0% | 9.36 | 4.45 |
| pre_trade | 1.0 | 37.1% | 18.3% | 9.74 | 4.22 |
| pre_trade | 1.5 | 36.5% | 17.6% | 9.94 | 4.40 |
| pre_trade | 2.0 | 36.0% | 17.4% | 10.11 | 4.34 |
| pre_trade | 3.0 | 35.0% | 17.7% | 10.34 | 4.15 |
| pre_trade | 4.0 | 34.5% | 19.1% | 10.33 | 3.98 |
| rfq | 0.0 | 39.0% | 19.8% | 9.02 | 4.30 |
| rfq | 0.5 | 38.0% | 19.1% | 9.44 | 4.46 |
| rfq | 1.0 | 37.1% | 18.2% | 9.74 | 4.43 |
| rfq | 1.5 | 36.5% | 17.8% | 9.95 | 4.65 |
| rfq | 2.0 | 35.9% | 17.7% | 10.23 | 4.67 |
| rfq | 3.0 | 35.2% | 18.1% | 10.34 | 4.40 |
| rfq | 4.0 | 34.7% | 20.0% | 10.27 | 4.07 |

Figures: fig1_markouts_by_toxicity.png, fig2_cumulative_pnl.png, fig3_frontier.png, fig4_hawkes_qq.png
