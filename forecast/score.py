"""Accuracy of the forecasts and the alert that fires when it drops."""
import numpy as np

WINDOW = 60
MIN_COVERAGE = 0.65  # the band is built to hold 80% of days


def summary(rows, train_mean, storm_level):
    r = rows.dropna(subset=["actual"])
    if len(r) == 0:
        return dict(n_days=0)
    y = np.log(r.actual)
    out = dict(n_days=len(r))
    for name in ("forecast", "baseline"):
        e = y - np.log(r[name])
        out[f"r2_{name}"] = float(1 - (e ** 2).sum() / ((y - train_mean) ** 2).sum())
        out[f"error_{name}"] = float(np.sqrt((e ** 2).mean()))
    out["band_coverage"] = float(((r.actual >= r.low) & (r.actual <= r.high)).mean())
    out["storm_days"] = int((r.actual > storm_level).sum())
    out["storm_brier"] = float((((r.actual > storm_level) - r.storm_chance) ** 2).mean())
    return out


def alerts(rows, asset, window=WINDOW):
    r = rows.dropna(subset=["actual"]).sort_values("day").tail(window)
    if len(r) < window:
        return []
    y, found = np.log(r.actual), []
    model, base = (float(((y - np.log(r[c])) ** 2).mean()) for c in ("forecast", "baseline"))
    if model > base:
        found.append(f"{asset}: worse than the baseline over the last {window} days")
    coverage = ((r.actual >= r.low) & (r.actual <= r.high)).mean()
    if coverage < MIN_COVERAGE:
        found.append(f"{asset}: only {coverage:.0%} of the last {window} days fell inside the band")
    return found
