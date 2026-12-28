# Daily volatility forecast

Forecasts how much Bitcoin and Ethereum prices will move today, not which way. Added by Jade Beeks after the course project; the original project was by Jade Beeks, Avisa Ansari, Marie Chikovani and Patrick Morton.

| R², January to 29 November 2026 | Team baseline | This model |
|---|---|---|
| Bitcoin | 0.22 | 0.50 |
| Ethereum | 0.19 | 0.41 |

The model is a ridge regression on the volatility of the past day, week and month, plus the weekday. It was chosen on 2023-24 data, fitted once on 2023-25 and then tested on 2026. Coefficients are in `model.json`.

## Run it

```bash
docker build -t btc-eth-forecast .
docker run --rm -v "$PWD/forecast/data:/app/forecast/data" btc-eth-forecast          # today's forecast
docker run --rm -v "$PWD/forecast/data:/app/forecast/data" btc-eth-forecast check    # accuracy and freshness
```

Without Docker: `pip install -r forecast/requirements.txt`, then `python -m forecast run`. Tests: `python -m pytest tests/forecast`.

## How it works

1. Downloads yesterday's hourly prices from Binance's public archive and checks each file's SHA-256.
2. Writes a forecast, an 80% range and the chance of a stormy day (among the most volatile 20% of days in 2023-25).
3. Fills in what happened and updates `data/scoreboard.json`. A written forecast is never changed.
4. Fails with an alert if, over 60 days, the model does worse than the baseline or under 65% of days fall inside the range.

`.github/workflows/daily-forecast.yml` runs this every day, with one attempt an hour from 03:23 to 11:23 UTC because GitHub often starts scheduled runs late.

## Limits

- Binance publishes a day's prices at about 02:00-03:00 UTC, so the forecast appears a few hours into the day it covers. It only uses prices from before that day.
- Forecasts marked `backtest` were calculated afterwards. Those marked `live` were written on the day, before the result was known. `late` means a run was missed.
- In 2026 the model ranked the stormiest days no better than the baseline. It says nothing about direction and is not trading advice.
