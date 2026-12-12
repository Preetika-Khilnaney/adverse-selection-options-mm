# Results (2026-11-02 00:00:00.389000+00:00 to 2026-11-08 23:59:33.517000+00:00)

- Trades analysed: 53,355 across 858 instruments (48,760 screen trades; 1,574 block and 4,458 multi-leg trades excluded from fills)
- Median spread paid by takers: 0.152 vol points
- Share of toxic trades (hedged impact > median spread): 5s: 11.2%, 60s: 15.9%, 300s: 24.7%

## Hawkes process (taker buys, taker sells)

- Baseline rates: 0.0266 / 0.0241 per second
- Branching matrix: [[0.257, 0.116], [0.156, 0.204]] (spectral radius 0.368)
- Memory: 0.4 s
- Time-rescaling residual means (should be 1): [1.0, 1.0]

## Toxicity models (test period)

| Feature set | AUC (toxic) | corr(pred, realised impact) | AUC vs ground truth |
|---|---|---|---|
| pre_trade | 0.794 | 0.326 | n/a (real data) |
| rfq | 0.797 | 0.329 | n/a (real data) |

## Backtest (test period)

| Strategy | Fill rate | Adverse fills | P&L total (USD) | P&L per fill | Hourly Sharpe | Max inventory (lots) |
|---|---|---|---|---|---|---|
| fixed spread | 18.4% | 15.1% | 3,105 | 0.86 | 0.10 | 22.0 |
| GLFT (inventory-aware) | 24.2% | 23.7% | 5,947 | 1.26 | 0.16 | 21.8 |
| GLFT + toxicity (pre-trade) | 22.7% | 20.5% | 7,914 | 1.78 | 0.26 | 20.9 |
| GLFT + toxicity (RFQ) | 22.8% | 20.6% | 8,088 | 1.82 | 0.26 | 20.9 |
| oracle (unattainable) | 22.1% | 12.7% | 16,693 | 3.87 | 0.53 | 21.1 |

### Scaling the toxicity shift

| Model | Scale | Fill rate | Adverse fills | P&L per fill | Hourly Sharpe |
|---|---|---|---|---|---|
| pre_trade | 0.0 | 24.2% | 23.7% | 1.26 | 0.16 |
| pre_trade | 0.5 | 23.5% | 22.0% | 1.57 | 0.22 |
| pre_trade | 1.0 | 22.7% | 20.5% | 1.78 | 0.26 |
| pre_trade | 1.5 | 22.0% | 19.1% | 2.02 | 0.29 |
| pre_trade | 2.0 | 21.6% | 18.1% | 2.20 | 0.32 |
| pre_trade | 3.0 | 20.6% | 16.9% | 2.65 | 0.42 |
| pre_trade | 4.0 | 19.8% | 16.6% | 2.86 | 0.45 |
| rfq | 0.0 | 24.2% | 23.7% | 1.26 | 0.16 |
| rfq | 0.5 | 23.4% | 22.1% | 1.58 | 0.22 |
| rfq | 1.0 | 22.8% | 20.6% | 1.82 | 0.26 |
| rfq | 1.5 | 22.1% | 19.0% | 2.00 | 0.29 |
| rfq | 2.0 | 21.6% | 17.8% | 2.23 | 0.32 |
| rfq | 3.0 | 20.7% | 16.7% | 2.61 | 0.39 |
| rfq | 4.0 | 19.9% | 16.6% | 2.82 | 0.44 |

Figures: fig1_markouts_by_toxicity.png, fig2_cumulative_pnl.png, fig3_frontier.png, fig4_hawkes_qq.png
