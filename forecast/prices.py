"""Hourly Binance spot candles, reduced to one row per coin and UTC day.

Binance publishes yesterday's file at about 02:00-03:00 UTC. Every download is
checked against the published SHA-256 before it is used.
"""
import hashlib
import io
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ARCHIVE = "https://data.binance.vision/data/spot/daily/klines"
SYMBOLS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
MIN_HOURS = 22  # Binance paused trading for about two hours on 24 March 2023


class NotPublished(Exception):
    """The archive has no file for this day yet."""


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NotPublished(url) from e
        raise


def parse(raw_zip):
    """Closing prices indexed by the UTC hour in which each candle opened."""
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), header=None)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()]
    t = d[0].astype("int64")
    t = t.where(t < 10**14, t // 1000)  # the archive moved from ms to microseconds in 2025
    return pd.Series(d[4].astype(float).values, index=pd.to_datetime(t.values, unit="ms", utc=True))


def download_day(asset, day, get=_get):
    symbol = SYMBOLS[asset]
    url = f"{ARCHIVE}/{symbol}/1h/{symbol}-1h-{day:%Y-%m-%d}.zip"
    raw = get(url)
    expected = get(url + ".CHECKSUM").decode().split()[0]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {url}")
    return parse(raw)


def summarise_day(asset, day, closes, previous_close):
    """Realised volatility: square root of the summed squared hourly log returns."""
    if len(closes) < MIN_HOURS:
        raise ValueError(f"{asset} {day:%Y-%m-%d}: only {len(closes)} hourly prices")
    if set(closes.index.strftime("%Y-%m-%d")) != {f"{day:%Y-%m-%d}"}:
        raise ValueError(f"{asset} {day:%Y-%m-%d}: file holds other dates")
    r = np.diff(np.log(np.concatenate([[previous_close], closes.sort_index().values])))
    return dict(asset=asset, day=day, close=closes.sort_index().iloc[-1],
                rv=float(np.sqrt((r ** 2).sum())), n_hours=len(closes))
