"""
    python -m forecast run      download new days, forecast, score
    python -m forecast check    exit 1 if accuracy has dropped or the data is stale
    python -m forecast seed     rebuild data/daily.csv from the project's hourly prices
    python -m forecast fit      refit on 2023-25 and rewrite model.json

run is safe to repeat: a forecast that has been written is never changed, only its
actual value is filled in. Each forecast is one of
- backtest: 2026 days before the daily job started;
- live: written within 12 hours of the start of the day it covers;
- late: written after that, because a run was missed.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import model, prices, score, site

HERE = Path(__file__).parent
DATA = HERE / "data"
HOURLY = HERE.parent / "data/processed/text/sentiment-v2/hourly_prices.csv.gz"
DAY = pd.Timedelta(days=1)
BACKTEST_START = pd.Timestamp("2026-01-01")
LIVE_LIMIT = pd.Timedelta(hours=12)
STALE_AFTER = pd.Timedelta(days=3)
COLUMNS = ["day", "asset", "kind", "issued_at_utc", "forecast", "low", "high", "storm_chance", "baseline", "actual"]


def read_daily():
    return pd.read_csv(DATA / "daily.csv", parse_dates=["day"])


def read_forecasts():
    path = DATA / "forecasts.csv"
    return pd.read_csv(path, parse_dates=["day"]) if path.exists() else pd.DataFrame(columns=COLUMNS)


def seed():
    h = pd.read_csv(HOURLY, usecols=["asset", "hour_open_utc", "close"])
    h["hour"] = pd.to_datetime(h.hour_open_utc, utc=True)
    rows = []
    for asset, g in h.groupby("asset"):
        closes = g.set_index("hour").close.sort_index()
        previous = None
        for day, c in closes.groupby(closes.index.tz_localize(None).floor("D")):
            if previous is not None and day < BACKTEST_START:
                rows.append(prices.summarise_day(asset, day, c, previous))
            previous = c.iloc[-1]
    DATA.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(DATA / "daily.csv", index=False)


def update(daily, now, download=prices.download_day):
    """Append every published day. Both coins must be there before a day is added."""
    last = {a: g.sort_values("day").iloc[-1] for a, g in daily.groupby("asset")}
    day, close = min(r.day for r in last.values()) + DAY, {a: r.close for a, r in last.items()}
    rows = []
    while day + DAY <= now:
        try:
            new = [prices.summarise_day(a, day, download(a, day), close[a]) for a in prices.SYMBOLS]
        except prices.NotPublished:
            break
        rows += new
        close = {r["asset"]: r["close"] for r in new}
        day += DAY
    return pd.concat([daily, pd.DataFrame(rows)], ignore_index=True) if rows else daily


def add_forecasts(old, daily, fitted, now, first_run):
    parts = []
    for asset, g in daily.groupby("asset"):
        f = model.features(g)
        f = f[f.index >= BACKTEST_START]
        p = model.predict(fitted, asset, f).rename_axis("day").reset_index()
        p["asset"], p["issued_at_utc"] = asset, now.strftime("%Y-%m-%dT%H:%M:%SZ")
        p["kind"] = ["live" if now - d <= LIVE_LIMIT else "backtest" if first_run else "late" for d in p.day]
        parts.append(p)
    new = pd.concat(parts)
    if len(old):
        known = pd.MultiIndex.from_frame(old[["day", "asset"]])
        new = new[~pd.MultiIndex.from_frame(new[["day", "asset"]]).isin(known)]
        new = pd.concat([old.drop(columns="actual"), new.astype({"day": old.day.dtype})])
    actual = daily[["day", "asset", "rv"]].rename(columns={"rv": "actual"})
    out = new.merge(actual, on=["day", "asset"], how="left")
    return out[COLUMNS].sort_values(["day", "asset"]).reset_index(drop=True)


def scoreboard(forecasts, fitted, now):
    out = dict(updated_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), alerts=[], assets={})
    for asset, rows in forecasts.groupby("asset"):
        m = fitted["assets"][asset]
        out["assets"][asset] = dict(storm_level=m["storm_level"], **{
            kind: score.summary(rows[rows.kind == kind], m["mean"], m["storm_level"]) for kind in ("backtest", "live")})
        out["alerts"] += score.alerts(rows, asset)
    return out


def run(now, download=prices.download_day):
    old, fitted = read_forecasts(), model.load()
    daily = update(read_daily(), now, download)
    forecasts = add_forecasts(old, daily, fitted, now, first_run=len(old) == 0)
    daily.to_csv(DATA / "daily.csv", index=False)
    forecasts.to_csv(DATA / "forecasts.csv", index=False, float_format="%.6f")
    board = scoreboard(forecasts, fitted, now)
    (DATA / "scoreboard.json").write_text(json.dumps(board, indent=2) + "\n")
    (DATA / "site.json").write_text(site.build(forecasts, daily, board))
    for r in forecasts[forecasts.day == forecasts.day.max()].itertuples():
        print(f"{r.day:%a %d %b %Y} {r.asset} ({r.kind}): volatility {r.forecast:.2%}, "
              f"likely {r.low:.2%} to {r.high:.2%}, storm chance {r.storm_chance:.0%}")


def check(now):
    problems = json.loads((DATA / "scoreboard.json").read_text())["alerts"]
    last = read_daily().day.max()
    if now - last > STALE_AFTER:
        problems.append(f"no new prices since {last:%Y-%m-%d}")
    print("\n".join(problems) or "all checks passed")
    return 1 if problems else 0


def main():
    p = argparse.ArgumentParser(prog="python -m forecast", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "check", "seed", "fit"])
    command = p.parse_args().command
    now = pd.Timestamp.now("UTC").tz_localize(None)
    if command == "run":
        run(now)
    elif command == "check":
        sys.exit(check(now))
    elif command == "seed":
        seed()
    else:
        model.MODEL_FILE.write_text(json.dumps(model.fit(read_daily()), indent=1) + "\n")


if __name__ == "__main__":
    main()
