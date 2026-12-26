import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from forecast import __main__ as job  # noqa: E402
from forecast import model, prices, score, site  # noqa: E402

FITTED = model.load()


def fake_daily(end="2026-03-31", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-09-01", end, freq="D")
    return pd.concat([pd.DataFrame(dict(
        asset=a, day=days, close=100 * np.exp(rng.normal(0, 0.02, len(days)).cumsum()),
        rv=rng.uniform(0.01, 0.04, len(days)), n_hours=24)) for a in ("BTC", "ETH")], ignore_index=True)


def fake_zip(day, unit):
    t = pd.date_range(day, periods=24, freq="h", tz="UTC").as_unit("ns").asi8 // {"ms": 10**6, "us": 10**3}[unit]
    text = "\n".join(f"{x},1,1,1,{100 + i},1" for i, x in enumerate(t))
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", text)
    return b.getvalue()


@pytest.mark.parametrize("unit", ["ms", "us"])
def test_both_timestamp_formats_give_the_same_hours(unit):
    s = prices.parse(fake_zip("2026-01-05", unit))
    assert s.index[0] == pd.Timestamp("2026-01-05", tz="UTC") and s.index[-1].hour == 23


def test_a_corrupted_download_is_rejected():
    raw = fake_zip("2026-01-05", "us")
    good = hashlib.sha256(raw).hexdigest().encode() + b"  x.zip"
    day = pd.Timestamp("2026-01-05")
    assert len(prices.download_day("BTC", day, lambda u: good if u.endswith("CHECKSUM") else raw)) == 24
    with pytest.raises(ValueError, match="checksum"):
        prices.download_day("BTC", day, lambda u: good if u.endswith("CHECKSUM") else raw + b"x")


def test_incomplete_or_wrong_days_are_rejected():
    s = prices.parse(fake_zip("2026-01-05", "us"))
    with pytest.raises(ValueError, match="hourly prices"):
        prices.summarise_day("BTC", pd.Timestamp("2026-01-05"), s.iloc[:10], 100)
    with pytest.raises(ValueError, match="other dates"):
        prices.summarise_day("BTC", pd.Timestamp("2026-01-06"), s, 100)


def test_forecast_uses_no_information_from_the_day_it_predicts_or_later():
    d = fake_daily()
    d = d[d.asset == "BTC"]
    day = pd.Timestamp("2026-02-10")
    changed = d.copy()
    changed.loc[changed.day >= day, ["rv", "close"]] *= 5
    a, b = (model.predict(FITTED, "BTC", model.features(x).loc[[day]]) for x in (d, changed))
    pd.testing.assert_frame_equal(a, b)
    changed.loc[changed.day == day - job.DAY, "rv"] *= 5
    assert not np.allclose(a.forecast, model.predict(FITTED, "BTC", model.features(changed).loc[[day]]).forecast)


def test_a_missing_day_stops_the_forecast():
    d = fake_daily()
    d = d[(d.asset == "BTC") & (d.day != pd.Timestamp("2026-02-10"))]
    with pytest.raises(ValueError, match="2026-02-10"):
        model.features(d)


def test_written_forecasts_never_change_and_kinds_are_right():
    d = fake_daily("2026-03-31")
    now = pd.Timestamp("2026-04-01 04:30")
    first = job.add_forecasts(pd.DataFrame(), d, FITTED, now, True)
    assert set(first[first.day == "2026-04-01"].kind) == {"live"}
    assert set(first[first.day < "2026-04-01"].kind) == {"backtest"}
    longer = fake_daily("2026-04-03", seed=1)
    second = job.add_forecasts(first, longer, FITTED, pd.Timestamp("2026-04-04 04:30"), False)
    keep = ["day", "asset", "kind", "issued_at_utc", "forecast", "low", "high", "baseline"]
    pd.testing.assert_frame_equal(second[second.day <= "2026-04-01"][keep].reset_index(drop=True),
                                  first[keep].reset_index(drop=True), check_dtype=False)
    assert set(second[second.day.between("2026-04-02", "2026-04-03")].kind) == {"late"}
    assert set(second[second.day == "2026-04-04"].kind) == {"live"}
    assert second[second.day == "2026-04-01"].actual.notna().all()


def test_update_waits_until_both_coins_are_published():
    d = fake_daily("2026-03-31")

    def download(asset, day):
        if asset == "ETH" and day == pd.Timestamp("2026-04-02"):
            raise prices.NotPublished
        return prices.parse(fake_zip(day, "us"))
    out = job.update(d, pd.Timestamp("2026-04-03 04:30"), download)
    assert out.groupby("asset").day.max().eq(pd.Timestamp("2026-04-01")).all()


def scored(model_error, n=60):
    y = np.full(n, 0.02)
    return pd.DataFrame(dict(day=pd.date_range("2026-01-01", periods=n), actual=y, forecast=y * np.exp(model_error),
                             baseline=y * np.exp(0.3), low=y * np.exp(model_error) * 0.7, high=y * np.exp(model_error) * 1.4))


def test_alert_fires_when_accuracy_drops_and_not_before():
    assert score.alerts(scored(0.1), "BTC") == []
    assert len(score.alerts(scored(0.9), "BTC")) == 2
    assert score.alerts(scored(0.9, n=59), "BTC") == []


def test_saved_model_reproduces_the_2026_result():
    f = pd.read_csv(ROOT / "forecast/data/forecasts.csv", parse_dates=["day"])
    f = f[(f.day <= "2026-11-29")]
    for asset, expected in (("BTC", 0.499), ("ETH", 0.406)):
        got = score.summary(f[f.asset == asset], FITTED["assets"][asset]["mean"], FITTED["assets"][asset]["storm_level"])
        assert got["n_days"] == 333 and got["r2_forecast"] == pytest.approx(expected, abs=0.002)
        assert got["r2_forecast"] > got["r2_baseline"] + 0.15


def test_model_file_is_plain_numbers():
    assert set(json.loads(model.MODEL_FILE.read_text())["assets"]) == {"BTC", "ETH"}


def test_website_data_matches_the_forecast_file():
    f = pd.read_csv(ROOT / "forecast/data/forecasts.csv", parse_dates=["day"])
    board = json.loads((ROOT / "forecast/data/scoreboard.json").read_text())
    d = json.loads(site.build(f, job.read_daily(), board))
    last = f[f.asset == "BTC"].sort_values("day").iloc[-1]
    row = d["assets"]["BTC"]["forecasts"][-1]
    assert row[0] == f"{last.day:%Y-%m-%d}" and row[2] == pytest.approx(last.forecast, abs=1e-5) and row[6] is None
    assert len(d["assets"]["ETH"]["weekdays"]) == 7
