"""Download Deribit option trades for a date range.

Example (one week of BTC options, roughly 100-300k trades):
    python scripts/download.py --currency BTC --start 2026-11-02 --end 2026-11-09 \
        --out data/btc_options_trades.csv.gz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omm.data_deribit import download_trades  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--currency", default="BTC", choices=["BTC", "ETH"])
    ap.add_argument("--start", required=True, help="UTC date, e.g. 2026-11-02")
    ap.add_argument("--end", required=True, help="UTC date (exclusive), e.g. 2026-11-09")
    ap.add_argument("--out", default="data/btc_options_trades.csv.gz")
    args = ap.parse_args()

    print(f"Downloading {args.currency} option trades {args.start} -> {args.end} ...")
    df = download_trades(args.currency, args.start, args.end)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} trades to {out}")


if __name__ == "__main__":
    main()
