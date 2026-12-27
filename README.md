# Can public sentiment predict Bitcoin and Ethereum?

We scored 465,187 news articles, Reddit posts, Telegram messages and official statements from 2023 to 2025 to find out. **Sentiment follows prices; it does not reliably predict them.** What can be predicted is how much prices will move, and a daily forecast built on that finding runs in this repository.

## Findings

- **Prices move first.** A rise over the past 24 hours is followed by more positive sentiment for every source and both coins, in 2023-24 and again in 2025. None of the 18 tests in the other direction holds up after correcting for multiple testing.
- **Volatility is predictable, direction is not.** Next-day return forecasts are no better than the average in every model tried.
- **Simple beats complicated.** Past volatility plus the weekday explains about half of the variation in Bitcoin's daily volatility. Adding sentiment, text volume, futures data or the Fear & Greed Index did not improve it on 2023-24 data.

| R² for next-day volatility | Team baseline | With past week, month and weekday |
|---|---|---|
| Bitcoin, 2026 test | 0.22 | **0.50** |
| Ethereum, 2026 test | 0.19 | **0.41** |

The 2026 test covers 1 January to 29 November. The model was chosen on 2023-24 data before the 2026 prices were scored.

![Effect of hourly sentiment on later returns](data/processed/text/sentiment-v2/effects/charts/effects_2023_24_vs_2025.png)

## Daily forecast and website

```bash
docker build -t btc-eth-forecast .
docker run --rm -v "$PWD/forecast/data:/app/forecast/data" btc-eth-forecast
```

It downloads and checks yesterday's prices, writes a forecast that is never changed afterwards, scores it once the day is over, and raises an alert if accuracy drops. See [forecast/README.md](forecast/README.md).

The [website](https://jadebeeks.github.io/bitcoin-ethereum-sentiment/) shows the latest forecast and its track record, with a ten-round game against the model. To view it locally: `python -m http.server -d docs`.

## Report and presentation

- [Presentation](docs/presentation.pdf) (16 slides): the quickest way into the original study.
- [Final report](docs/final-report.pdf) (74 pages): full methods and results. Section 8 has the main results.

Both are the team's course work from December 2026. In this copy of the report, Jade corrected one sentence about NVIDIA on page 4 and added section 9.3, a short summary of the daily forecast, the 2026 test and the website, which came afterwards. The presentation covers the original study only.

## Who did what

This began as a four-person Big Data project at IE University (September to December 2026). The team repository is [mariechikovani/BD-Project](https://github.com/mariechikovani/BD-Project).

| | Main contributions |
|---|---|
| Jade Beeks | Text pipeline and sentiment scoring, hourly sentiment tests, crypto prices and targets, final datasets in DuckDB, purged walk-forward evaluation |
| Marie Chikovani | PostgreSQL database and integration, Parquet and storage benchmarks |
| Avisa Ansari | Stock-market data preparation and features, equity and model-comparison analysis |
| Patrick Morton | Intraday event study around SEC, Kraken, Musk and Trump posts |

The `forecast` folder, its 2026 test and the daily job were added by Jade after the course.

## What is in here

| Folder | Contents |
|---|---|
| `forecast/` | Daily forecast, its data and scoreboard |
| `src/`, `tests/` | Data collection, sentiment scoring, final datasets, evaluation and tests |
| `data/` | Scores, daily and weekly tables and results. No article or post text |
| `notebooks/`, `database/`, `docs/` | Analysis notebooks, SQL, the website and documentation |

[docs/pipeline.md](docs/pipeline.md) explains how to run the original pipeline and [EXCLUDED.md](EXCLUDED.md) lists what was left out.

## Limits

- The sentiment score agrees only moderately with people: Cohen's kappa 0.28 against four raters on 100 news and official texts. A small effect could be hidden, and social posts were not checked by hand.
- The team also looked at 2025 returns earlier in the course, so 2025 is not a fully untouched test for returns. 2026 is.
- The forecast ranked the stormiest days of 2026 no better than the baseline. It says nothing about direction and is not trading advice.
- FinBERT is licensed for non-commercial use.
