# Central Bank Tone Tracker

**Can an LLM read Fed statements well enough to trade on them?**

This project scores the hawkish/dovish tone of every FOMC policy statement since 2015 with a large language model, measures how US rates, FX and equities react to *changes* in tone, and tests whether that reaction can be traded out-of-sample.

## Key findings

| | Result |
|---|---|
| **Tone scoring** | 98 FOMC statements (2015–2026) scored from -2 (very dovish) to +2 (very hawkish); scores line up with known episodes (Mar 2020 emergency cut: -2.0; Jun 2022 75bp hike: +1.5; Sep 2024 first cut: -1.5) |
| **Event study** | A +1 hawkish tone surprise moves the **US 2-year yield up ~5.3bp over 5 days** (t = 2.79). The reaction *builds* over several days rather than happening at once |
| **Backtest (US2Y)** | Rule chosen on 2015–21 only. **Out-of-sample 2022–26: 18 trades, 67% hit rate, +7.4bp per trade, t = 2.45, permutation p = 0.015** |
| **Backtest (EURUSD)** | No tradable effect out-of-sample (p = 0.50) |
| **No effect found** | USDJPY, US 10-year yield, S&P 500 |

**In one line:** Fed tone surprises predict a multi-day drift in front-end US rates, but not in FX or equities.

![Tone timeline](output/tone_timeline.png)

![Backtest equity curve](output/backtest_equity.png)

Full write-up: [docs/research_note.md](docs/research_note.md)

## Method

1. **Scrape** every FOMC statement from federalreserve.gov (2015–2026), with retries and caching.
2. **Score** each statement with an LLM (Google `gemini-3.5-flash-lite`, temperature 0) using a fixed prompt that returns a score from -2 to +2 and a one-line reason.
3. **Tone surprise** = score minus the previous scheduled meeting's score. Unscheduled releases (e.g. the March 2020 emergency cuts) are excluded.
4. **Event study:** regress market moves 0–10 trading days after each statement on the tone surprise (OLS, heteroskedasticity-robust standard errors).
5. **Backtest:** after a hawkish (dovish) surprise, bet on the 2y yield rising (falling) and EURUSD falling (rising). Enter at the close on the statement day (no look-ahead), hold N days, after transaction costs. Parameters are chosen on 2015–2021 only, then tested on 2022–2026, with a 2,000-run permutation test.

## Data

| Data | Source |
|---|---|
| FOMC statements | federalreserve.gov |
| USDJPY, EURUSD, Dollar Index, S&P 500 | Yahoo Finance (`yfinance`) |
| US 2y and 10y Treasury yields | FRED (DGS2, DGS10) |

## Repository structure

```
cb-tone-tracker/
├── src/
│   ├── scrape_fed.py        # download FOMC statements
│   ├── get_market_data.py   # download FX, equity and yield data
│   ├── score_tone.py        # LLM tone scoring
│   ├── event_study.py       # market reaction regressions + charts
│   └── backtest.py          # out-of-sample trading test
├── data/                    # statements, scores, market data, event moves
├── output/                  # charts and result tables
└── docs/research_note.md    # full write-up
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# add your free Gemini API key (aistudio.google.com) to a .env file:
# GEMINI_API_KEY=your-key

python src/scrape_fed.py
python src/get_market_data.py
python src/score_tone.py
python src/event_study.py
python src/backtest.py
```

## Limitations

- **LLM look-ahead:** the model's training data likely covers much of 2022–2024, so it may score those statements with hindsight. Statements after its training cutoff are the cleanest test.
- **"Surprise" is measured against the previous statement, not market expectations.** A better measure would use fed funds futures pricing.
- **Small sample:** 18 out-of-sample trades.
- **Daily data:** a 5–7 day window includes other news (CPI, payrolls).
- **Many tests:** 6 assets × 11 horizons were examined in the event study; some significance can arise by chance. The 2y result is more credible because it is economically intuitive, consistent across horizons and holds out-of-sample.

## Next steps

- Validate LLM scores against a hand-labelled sample and a second method (FinBERT).
- Measure surprises against market pricing (fed funds futures) and use intraday data.
- Extend to other central banks (ECB, BoJ, MAS).
- Generate an automated weekly central bank brief.
