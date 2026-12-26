"""The forecast: ridge regression on log realised volatility.

Inputs are the volatility of the past day, week and month (the HAR model of Corsi,
2009) and the weekday being forecast. The baseline is the team's original model: past
day, 90-day expected move and size of the last return. Both are fitted once on 2023-25
(python -m forecast fit) and stored as plain numbers in model.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_FILE = Path(__file__).with_name("model.json")
HAR = ["past_day", "past_week", "past_month"]
WEEKDAY = [f"weekday_{k}" for k in range(7)]
FEATURES = {"model": HAR + WEEKDAY, "baseline": ["past_day", "expected_move", "abs_return"]}
TRAIN = ("2023-01-01", "2025-12-31")
BAND = (0.1, 0.9)
STORM_QUANTILE = 0.8


def features(daily):
    """One row per target day, built only from the days before it. The last row is the
    day after the data ends."""
    d = daily.sort_values("day").set_index("day")
    d = d.reindex(pd.date_range(d.index.min(), d.index.max() + pd.Timedelta(days=1), freq="D"))
    if d.rv.iloc[:-1].isna().any():
        raise ValueError(f"missing days: {list(d.index[:-1][d.rv.iloc[:-1].isna()].strftime('%Y-%m-%d'))}")
    ret = np.log(d.close).diff()
    f = pd.DataFrame(index=d.index)
    f["past_day"] = np.log(d.rv)
    f["past_week"] = 0.5 * np.log((d.rv ** 2).rolling(7).sum())
    f["past_month"] = 0.5 * np.log((d.rv ** 2).rolling(30, min_periods=28).sum())
    f["expected_move"] = np.log(ret.rolling(90, min_periods=25).std())
    f["abs_return"] = (np.exp(ret) - 1).abs()
    f = f.shift(1)
    for k in range(7):
        f[f"weekday_{k}"] = (f.index.dayofweek == k).astype(float)
    f["actual"] = np.log(d.rv)
    return f


def _fit(train, columns):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(train[columns])
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(s.transform(train[columns]), train.actual)
    coef = m.coef_ / s.scale_
    return dict(intercept=float(m.intercept_ - (coef * s.mean_).sum()),
                coef={c: float(b) for c, b in zip(columns, coef)}, alpha=float(m.alpha_))


def linear(params, f):
    return params["intercept"] + sum(f[c] * b for c, b in params["coef"].items())


def _past_errors(train, columns, blocks=8):
    """Errors on blocks the model had not seen, used for the band and the storm chance."""
    n, out = len(train), []
    for block in np.array_split(np.arange(int(n * 0.4), n), blocks):
        p = _fit(train.iloc[:block[0] - 1], columns)
        test = train.iloc[block]
        out.append(test.actual - linear(p, test))
    return pd.concat(out)


def fit(daily):
    out = dict(trained_on=list(TRAIN), band=list(BAND), assets={})
    for asset, g in daily.groupby("asset"):
        train = features(g).loc[TRAIN[0]:TRAIN[1]].dropna()
        errors = _past_errors(train, FEATURES["model"])
        out["assets"][asset] = dict(
            n_days=len(train), mean=float(train.actual.mean()),
            storm_level=float(np.exp(train.actual.quantile(STORM_QUANTILE))),
            errors=[round(float(q), 5) for q in np.quantile(errors, np.linspace(0.005, 0.995, 100))],
            **{name: _fit(train, cols) for name, cols in FEATURES.items()})
    return out


def load(path=MODEL_FILE):
    return json.loads(Path(path).read_text())


def predict(model, asset, f):
    """Forecasts in volatility units (0.02 means a typical daily move of about 2%)."""
    m = model["assets"][asset]
    centre = linear(m["model"], f)
    errors = np.array(m["errors"])
    low, high = np.quantile(errors, model["band"])
    gap = np.log(m["storm_level"]) - centre
    return pd.DataFrame(dict(
        forecast=np.exp(centre), low=np.exp(centre + low), high=np.exp(centre + high),
        storm_chance=[float((errors > g).mean()) for g in gap],
        baseline=np.exp(linear(m["baseline"], f))), index=f.index)
