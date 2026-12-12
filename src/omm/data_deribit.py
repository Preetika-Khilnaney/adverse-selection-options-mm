"""Download public Deribit option trades.

Deribit publishes every trade ever made on its public history API, no account
or key needed:

    https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time

Each trade carries the fields this project needs: timestamp, instrument,
price (in the base coin), amount, taker direction, index price, mark price
and the trade's implied volatility.

Run from the command line (see scripts/download.py) on a machine with
internet access.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HISTORY_URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"

KEEP = ["timestamp", "trade_id", "instrument_name", "price", "amount", "direction",
        "index_price", "mark_price", "iv", "block_trade_id", "liquidation", "trade_seq"]

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def _get(params: dict, retries: int = 5, pause: float = 0.25) -> dict:
    url = HISTORY_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.loads(resp.read().decode())
            time.sleep(pause)  # stay well inside public rate limits
            return payload["result"]
        except (urllib.error.URLError, TimeoutError, KeyError) as exc:
            wait = 2 ** attempt
            print(f"  request failed ({exc}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url}")


def download_trades(currency: str, start: str, end: str, count: int = 1000) -> pd.DataFrame:
    """All option trades for ``currency`` (BTC or ETH) between two UTC dates.

    ``start`` / ``end`` are ISO strings, e.g. "2026-11-01" or "2026-11-01T12:00".
    Pages forward in time; duplicates at page boundaries are removed.
    """
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    t1 = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
    rows, cursor, pages = [], t0, 0
    while cursor < t1:
        res = _get({"currency": currency, "kind": "option", "start_timestamp": cursor,
                    "end_timestamp": t1, "count": count, "sorting": "asc",
                    "include_old": "true"})
        trades = res.get("trades", [])
        if not trades:
            break
        rows.extend(trades)
        last = trades[-1]["timestamp"]
        pages += 1
        if pages % 20 == 0:
            ts = datetime.fromtimestamp(last / 1000, tz=timezone.utc)
            print(f"  {len(rows):,} trades so far, up to {ts:%Y-%m-%d %H:%M} UTC")
        if not res.get("has_more", False):
            break
        # Next page starts at the last timestamp; duplicates are dropped below.
        cursor = last if last > cursor else last + 1
    if not rows:
        raise RuntimeError("No trades returned. Check the currency and the dates.")
    df = pd.DataFrame(rows)
    for col in KEEP:
        if col not in df:
            df[col] = np.nan
    df = df[KEEP].drop_duplicates("trade_id").sort_values(["timestamp", "trade_seq"])
    return df.reset_index(drop=True)


def parse_instruments(names: pd.Series) -> pd.DataFrame:
    """'BTC-27DEC26-100000-C' -> expiry (08:00 UTC), strike, is_call."""
    parts = names.str.split("-", expand=True)
    exp_str = parts[1]
    day = exp_str.str[:-5].astype(int)
    mon = exp_str.str[-5:-2].map(MONTHS)
    year = 2000 + exp_str.str[-2:].astype(int)
    expiry = pd.to_datetime(dict(year=year, month=mon, day=day), utc=True) + pd.Timedelta(hours=8)
    return pd.DataFrame({
        "expiry": expiry,
        "strike": parts[2].astype(float),
        "is_call": parts[3].eq("C"),
    }, index=names.index)
