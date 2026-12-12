"""Run the full study: markouts -> Hawkes -> toxicity models -> quoting backtests.

Examples
--------
Validate on the simulated market (no internet needed):
    python scripts/run_study.py --synthetic --out results/synthetic

Run on real Deribit trades downloaded with scripts/download.py:
    python scripts/run_study.py --data data/btc_options_trades.csv.gz --out results/deribit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omm import backtest, hawkes, markouts, quoting, synthetic, toxicity  # noqa: E402

HORIZONS = (5, 60, 300)


def load(args) -> pd.DataFrame:
    if args.synthetic:
        return synthetic.generate(synthetic.MarketConfig(seed=args.seed))
    path = Path(args.data)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV / CSV.GZ / Parquet of Deribit option trades")
    ap.add_argument("--synthetic", action="store_true", help="use the simulated market")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--horizon", type=int, default=60, help="markout horizon in seconds")
    ap.add_argument("--hedge-latency", type=float, default=5.0, help="seconds until the delta hedge is on")
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--q-max", type=float, default=20.0, help="inventory limit in vega lots")
    ap.add_argument("--clip", type=float, default=5.0, help="max contracts filled per trade")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if not args.synthetic and not args.data:
        ap.error("give --data or --synthetic")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h = args.horizon
    summary = {"config": vars(args)}

    # 1. Markouts -------------------------------------------------------------
    print("1/6 Preparing trades and computing markouts ...")
    df = markouts.add_markouts(markouts.prepare(load(args)), horizons=HORIZONS,
                               hedge_latency=args.hedge_latency)
    cut = df["t"].quantile(args.train_frac)
    summary["data"] = {
        "trades": int(len(df)),
        "instruments": int(df["instrument_name"].nunique()),
        "start": str(pd.to_datetime(df["timestamp"].min(), unit="ms", utc=True)),
        "end": str(pd.to_datetime(df["timestamp"].max(), unit="ms", utc=True)),
        "screen_trades": int(df["screen"].sum()),
        "block_trades": int(df["is_block"].sum()),
        "multi_leg_trades": int(df["multi_leg"].sum()),
        "median_paid_volpts": float(df["paid_volpts"].median()),
        "mean_mm_pnl_volpts": {str(x): float(df[f"mm_pnl_{x}"].mean()) for x in HORIZONS},
        "toxic_rate": {str(x): float(df[f"toxic_{x}"].mean()) for x in HORIZONS},
    }
    if "informed_type" in df:
        summary["data"]["by_informed_type"] = (
            df.groupby("informed_type")[["paid_volpts", f"hedged_impact_{h}", f"mm_pnl_{h}"]]
            .mean().round(4).to_dict(orient="index"))

    # 2. Hawkes ---------------------------------------------------------------
    print("2/6 Fitting the bivariate Hawkes process on the training period ...")
    train_raw = df[df["t"] <= cut]
    hp = toxicity.fit_hawkes(train_raw)
    pt, pm, _ = toxicity.parent_events(train_raw)
    resid = hawkes.time_rescaling_residuals(pt - pt[0], pm, hp)
    summary["hawkes"] = {
        "mu_per_s": hp.mu.tolist(), "alpha": hp.alpha.tolist(), "beta_per_s": hp.beta,
        "memory_seconds": 1 / hp.beta, "spectral_radius": hp.branching_spectral_radius,
        "residual_mean": [float(r.mean()) for r in resid],
        "ks_stat_vs_exp1": [float(stats.kstest(r, "expon").statistic) for r in resid],
    }

    # 3. Toxicity models --------------------------------------------------------
    print("3/6 Training toxicity models (pre-trade and RFQ feature sets) ...")
    F = toxicity.build_features(df, hp)
    # Models, intensity and backtest use screen trades only: negotiated blocks and
    # multi-leg package legs never hit a market maker's screen quotes. (Features
    # still see all trades, since every trade is public information.)
    S = F[F["screen"]]
    train, test = S[S["t"] <= cut], S[S["t"] > cut].reset_index(drop=True)
    models = {"pre_trade": toxicity.train(train, toxicity.PRE_TRADE, h, seed=args.seed),
              "rfq": toxicity.train(train, toxicity.RFQ, h, seed=args.seed)}
    summary["toxicity"] = {k: toxicity.evaluate(m, test, h) for k, m in models.items()}

    # 4. Quoting model ------------------------------------------------------------
    print("4/6 Calibrating the quoting model ...")
    lvl = markouts.vol_level(F)
    fit = quoting.calibrate_intensity(train["paid_volpts"], train["t"].max() - train["t"].min())
    sigma_iv = float(lvl.diff().dropna().std() / np.sqrt(60))
    lot = float((train["vega_pt"] * train["amount"].clip(upper=args.clip)).median())
    kw = dict(sigma_iv=sigma_iv, lot_vega=lot, A=fit.A, k=fit.k, q_max=args.q_max)
    base0, _ = quoting.GLFTQuoter(gamma=1e-6, **kw).half_spread_and_skew()
    gamma = quoting.gamma_for_skew(kw, 2 * base0 / args.q_max)
    Q = quoting.GLFTQuoter(gamma=gamma, **kw)
    base, omega = Q.half_spread_and_skew()
    summary["quoting"] = {"A_per_s": fit.A, "k_per_volpt": fit.k, "sigma_iv_volpts_per_sqrt_s": sigma_iv,
                          "lot_vega_usd_per_volpt": lot, "gamma_per_usd": gamma,
                          "half_spread_volpts": base, "skew_per_lot_volpts": omega}

    # 5. Backtests ----------------------------------------------------------------
    print("5/6 Backtesting strategies on the test period ...")
    cfg = backtest.BacktestConfig(horizon=h, clip_contracts=args.clip)
    test_v = test.dropna(subset=[f"hedged_impact_{h}"]).reset_index(drop=True)
    pred = {k: m.expected_impact(test_v) for k, m in models.items()}
    runs = [
        backtest.run(test_v, Q, lvl, cfg, "fixed spread", inventory_aware=False),
        backtest.run(test_v, Q, lvl, cfg, "GLFT (inventory-aware)"),
        backtest.run(test_v, Q, lvl, cfg, "GLFT + toxicity (pre-trade)", shift=pred["pre_trade"]),
        backtest.run(test_v, Q, lvl, cfg, "GLFT + toxicity (RFQ)", shift=pred["rfq"]),
        backtest.run(test_v, Q, lvl, cfg, "oracle (unattainable)", shift=test_v[f"hedged_impact_{h}"].to_numpy()),
    ]
    summary["backtest"] = {r.name: r.metrics for r in runs}

    frontier = []
    for key in pred:
        for lam in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            r = backtest.run(test_v, Q, lvl, cfg, f"{key} x{lam}", shift=lam * pred[key])
            frontier.append({"model": key, "scale": lam, **r.metrics})
    summary["frontier"] = frontier

    # 6. Figures and tables ---------------------------------------------------------
    print("6/6 Writing figures and tables ...")
    figures(test_v, models, runs, frontier, resid, out, h)
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=float))
    write_markdown(summary, out)
    print(f"Done. See {out / 'results.md'}")


def figures(test, models, runs, frontier, resid, out, h):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

    # Markout curves by predicted toxicity quintile.
    p = models["rfq"].p_toxic(test)
    qn = pd.qcut(p, 5, labels=[f"Q{i}" for i in range(1, 6)])
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, g in test.groupby(qn, observed=True):
        ax.plot([0] + list(HORIZONS), [0] + [g[f"hedged_impact_{x}"].mean() for x in HORIZONS],
                marker="o", label=f"{name}")
    ax.axhline(test["paid_volpts"].median(), ls="--", c="grey", lw=1, label="median spread paid")
    ax.set_xlabel("seconds after the trade")
    ax.set_ylabel("hedged impact (vol points)")
    ax.set_title("Markouts by predicted toxicity quintile (Q5 = most toxic)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig1_markouts_by_toxicity.png")
    plt.close(fig)

    # Cumulative P&L.
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in runs:
        ax.plot(r.hourly_pnl.index - r.hourly_pnl.index[0], r.hourly_pnl.cumsum() / 1000, label=r.name)
    ax.set_xlabel("hours into the test period")
    ax.set_ylabel("cumulative P&L (USD thousands)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig2_cumulative_pnl.png")
    plt.close(fig)

    # Frontier: fill rate vs adverse fills / P&L as the toxicity shift is scaled.
    fr = pd.DataFrame(frontier)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for key, g in fr.groupby("model"):
        axes[0].plot(g["fill_rate"], g["adverse_fill_rate"], marker="o", label=key)
        axes[1].plot(g["scale"], g["pnl_per_fill_usd"], marker="o", label=key)
    axes[0].set_xlabel("fill rate")
    axes[0].set_ylabel("adverse fill rate")
    axes[0].set_title("Trade-off as the toxicity shift grows")
    axes[1].set_xlabel("scale on the toxicity shift")
    axes[1].set_ylabel("P&L per fill (USD)")
    for a in axes:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_frontier.png")
    plt.close(fig)

    # Hawkes goodness of fit: QQ plot of time-rescaled residuals.
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for i, r in enumerate(resid):
        q = np.sort(r)
        th = stats.expon.ppf((np.arange(1, len(q) + 1) - 0.5) / len(q))
        ax.plot(th, q, ".", ms=2, label=["taker buys", "taker sells"][i])
    lim = np.percentile(np.concatenate(resid), 99.5)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Exp(1) quantiles")
    ax.set_ylabel("rescaled inter-arrival times")
    ax.set_title("Hawkes fit: time-rescaling QQ")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig4_hawkes_qq.png")
    plt.close(fig)


def write_markdown(s, out):
    lines = [f"# Results ({s['data']['start']} to {s['data']['end']})", ""]
    d = s["data"]
    lines += [f"- Trades analysed: {d['trades']:,} across {d['instruments']} instruments "
              f"({d['screen_trades']:,} screen trades; {d['block_trades']:,} block and {d['multi_leg_trades']:,} "
              f"multi-leg trades excluded from fills)",
              f"- Median spread paid by takers: {d['median_paid_volpts']:.3f} vol points",
              f"- Share of toxic trades (hedged impact > median spread): "
              + ", ".join(f"{k}s: {v:.1%}" for k, v in d["toxic_rate"].items()), ""]
    hk = s["hawkes"]
    lines += ["## Hawkes process (taker buys, taker sells)", "",
              f"- Baseline rates: {hk['mu_per_s'][0]:.4f} / {hk['mu_per_s'][1]:.4f} per second",
              f"- Branching matrix: {np.round(hk['alpha'], 3).tolist()} (spectral radius {hk['spectral_radius']:.3f})",
              f"- Memory: {hk['memory_seconds']:.1f} s",
              f"- Time-rescaling residual means (should be 1): {np.round(hk['residual_mean'], 3).tolist()}", ""]
    lines += ["## Toxicity models (test period)", "", "| Feature set | AUC (toxic) | corr(pred, realised impact) | AUC vs ground truth |",
              "|---|---|---|---|"]
    for k, v in s["toxicity"].items():
        gt = f"{v['auc_informed_ground_truth']:.3f}" if "auc_informed_ground_truth" in v else "n/a (real data)"
        lines.append(f"| {k} | {v['auc_toxic']:.3f} | {v['corr_pred_vs_realised_impact']:.3f} | {gt} |")
    lines += ["", "## Backtest (test period)", "",
              "| Strategy | Fill rate | Adverse fills | P&L total (USD) | P&L per fill | Hourly Sharpe | Max inventory (lots) |",
              "|---|---|---|---|---|---|---|"]
    for name, m in s["backtest"].items():
        lines.append(f"| {name} | {m['fill_rate']:.1%} | {m['adverse_fill_rate']:.1%} | {m['pnl_total_usd']:,.0f} | "
                     f"{m['pnl_per_fill_usd']:.2f} | {m['hourly_sharpe']:.2f} | {m['max_abs_inventory_lots']:.1f} |")
    first = next(iter(s["backtest"].values()))
    if "fill_rate_informed" in first:
        lines += ["", "### Who gets filled (simulated data only: ground truth known)", "",
                  "| Strategy | Fill rate, informed takers | Fill rate, uninformed takers |", "|---|---|---|"]
        for name, m in s["backtest"].items():
            lines.append(f"| {name} | {m['fill_rate_informed']:.1%} | {m['fill_rate_uninformed']:.1%} |")
    lines += ["", "### Scaling the toxicity shift", "",
              "| Model | Scale | Fill rate | Adverse fills | P&L per fill | Hourly Sharpe |", "|---|---|---|---|---|---|"]
    for r in s["frontier"]:
        lines.append(f"| {r['model']} | {r['scale']} | {r['fill_rate']:.1%} | {r['adverse_fill_rate']:.1%} | "
                     f"{r['pnl_per_fill_usd']:.2f} | {r['hourly_sharpe']:.2f} |")
    lines += ["", "Figures: fig1_markouts_by_toxicity.png, fig2_cumulative_pnl.png, fig3_frontier.png, fig4_hawkes_qq.png", ""]
    (out / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
