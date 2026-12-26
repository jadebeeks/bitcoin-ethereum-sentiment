"""The data behind the website: docs/index.html reads this as site.json."""
import json

import numpy as np

HISTORY_START = "2025-12-01"
TRAIN = ("2023-01-01", "2025-12-31")
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def direction_hits(rows, history):
    """How often the forecast was right that a day would be rougher or calmer than the
    day before. This is the question visitors answer in the game."""
    r = rows.dropna(subset=["actual"]).set_index("day")
    before = history.shift(1).reindex(r.index)
    return float(((r.forecast > before) == (r.actual > before)).mean())


def build(forecasts, daily, board):
    out = dict(updated_at_utc=board["updated_at_utc"], alerts=board["alerts"], assets={})
    for asset, rows in forecasts.groupby("asset"):
        d = daily[daily.asset == asset].set_index("day").sort_index()
        train = d.loc[TRAIN[0]:TRAIN[1]]
        typical = np.exp(np.log(train.rv).groupby(train.index.dayofweek).mean())
        out["assets"][asset] = dict(
            storm_level=round(board["assets"][asset]["storm_level"], 5),
            scores={k: board["assets"][asset][k] for k in ("backtest", "live")},
            game_hit_rate=round(direction_hits(rows, d.rv), 4),
            weekdays=[[WEEKDAYS[k], round(v, 5)] for k, v in typical.items()],
            history=[[f"{t:%Y-%m-%d}", round(v, 5)] for t, v in d.rv.loc[HISTORY_START:].items()],
            forecasts=[[f"{r.day:%Y-%m-%d}", r.kind, *(round(v, 5) for v in (r.forecast, r.low, r.high, r.storm_chance)),
                        None if np.isnan(r.actual) else round(r.actual, 5)] for r in rows.sort_values("day").itertuples()])
    return json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
