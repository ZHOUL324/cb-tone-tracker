# Reading the Fed with an LLM: Do Tone Surprises Move Markets?

*Research note · December 2026*

## Summary

I use a large language model to score the hawkish/dovish tone of 98 FOMC policy statements from 2015 to 2026, and test whether *changes* in tone move US rates, FX and equities. A more hawkish statement than the previous one is followed by a rise in the US 2-year yield that **builds over about a week** (+5.3bp per unit of surprise after 5 days, t = 2.79). A simple rule that trades this drift, with parameters chosen on 2015–2021 data only, **remained profitable out-of-sample in 2022–2026** (18 trades, 67% hit rate, +7.4bp per trade, permutation p = 0.015). The same signal has no reliable effect on EURUSD, USDJPY, the 10-year yield or the S&P 500.

## 1. Question

Markets parse every word of an FOMC statement. Two questions follow:

1. Can an LLM turn statement language into a consistent, numeric measure of policy stance?
2. Does the *change* in that measure contain information that markets have not fully priced by the close on the day of the statement?

If markets absorbed Fed communication instantly, the answer to (2) would be no.

## 2. Data and method

**Statements.** All FOMC policy statements from January 2015 to October 2026 were scraped from federalreserve.gov. Releases that are not rate decisions (framework reviews, lending facilities) were filtered out, leaving 98 statements. Unscheduled releases, mainly the March 2020 emergency actions, were excluded from the market tests, leaving 93 meetings with a measurable surprise.

**Tone score.** Each statement (header and voting list removed) was scored by Google's `gemini-3.5-flash-lite` at temperature 0, using a fixed prompt asking for a score from -2 (very dovish) to +2 (very hawkish) based only on the rate decision, forward guidance and the assessment of the economy, plus a one-sentence justification.

**Sanity check.** The scores match well-known episodes:

| Statement | Event | Score |
|---|---|---|
| 15 Mar 2020 | Emergency cut to zero | -2.0 |
| 15 Jun 2022 | 75bp hike | +1.5 |
| 2 Nov 2022 | 75bp hike, but signals slower pace ahead | +1.0 |
| 20 Sep 2023 | Pause with hawkish bias | +0.5 |
| 18 Sep 2024 | First cut of the cycle (50bp) | -1.5 |

The November 2022 score is notable: despite a large hike, the model registered the softer forward guidance, which is the same nuance markets traded on that day.

**Tone surprise.** Markets price the expected stance in advance, so the signal is the change in score from the previous scheduled meeting.

**Market data.** Daily USDJPY, EURUSD, the Dollar Index and the S&P 500 (Yahoo Finance), and US 2-year and 10-year Treasury yields (FRED).

## 3. Event study

For each meeting, I measure each asset's move from the close before the statement to 0–10 trading days after it, and regress that move on the tone surprise (robust standard errors).

**Move per +1 hawkish surprise:**

| Asset | Day 0 | Day 1 | Day 5 |
|---|---|---|---|
| **US 2y yield (bp)** | +1.3 (t 1.2) | +2.5 (t 1.6) | **+5.3 (t 2.8)** |
| EURUSD (%) | -0.12 (t -1.5) | -0.17 (t -1.4) | -0.24 (t -1.6) |
| Dollar Index (%) | +0.09 (t 1.1) | +0.10 (t 0.9) | +0.12 (t 0.6) |
| USDJPY (%) | ~0 | ~0 | ~0 |
| US 10y yield (bp) | ~0 | ~0 | ~0 |
| S&P 500 (%) | ~0 | ~0 | ~0 |

Three points stand out:

- **The 2-year yield responds in the expected direction, and the response grows over several days.** This is consistent with gradual absorption of Fed communication, a form of post-announcement drift.
- **The dollar moves in the right direction against the euro**, but the effect is only borderline significant.
- **USDJPY, long-end yields and equities show no relationship.** These are plausibly driven by other forces: BoJ policy and intervention for the yen, term premia and growth expectations for the 10-year, and the economic backdrop for equities.

The R² of the 2-year regression is about 0.05. Fed tone is one input among many in a 5-day window, but a systematic one.

![Event response](../output/event_response.png)

## 4. Backtest

**Rule.** After a hawkish (dovish) surprise, take a position that profits if the 2-year yield rises (falls). Enter at the close on the statement day, since the statement is released at 2pm and the trade must be placed after it. Hold for N days. Costs: 0.5bp per trade for the 2-year yield and 0.02% for EURUSD.

**Avoiding overfitting.** The holding period (1–10 days) and the minimum surprise needed to trade (0.25–1.0) were chosen using **2015–2021 only**, by highest t-stat. The chosen rule was then applied unchanged to **2022–2026**. A permutation test (2,000 random reorderings of the surprises) estimates how often luck alone would do as well.

| US 2y yield, hold 7 days, trade if surprise ≥ 0.25 | 2015–2021 (in-sample) | **2022–2026 (out-of-sample)** |
|---|---|---|
| Trades | 27 | 18 |
| Hit rate | 70% | 67% |
| Average P&L per trade | +2.9bp | +7.4bp |
| Total P&L | +79.5bp | +133bp |
| t-stat | 2.17 | 2.45 |
| Max drawdown | -12.5bp | -21.5bp |
| Permutation p-value | – | **0.015** |

The result is not a single lucky parameter choice: every 5-, 7- and 10-day setting was profitable in-sample. As a rough guide, 133bp of yield move on a 2-year note (duration about 1.9) is roughly a 2.5% unlevered price return over 18 short trades.

**EURUSD** failed: the best in-sample rule relied on only 7 trades (t = 1.08) and earned nothing out-of-sample (p = 0.50).

![Backtest equity](../output/backtest_equity.png)

## 5. Limitations

1. **LLM look-ahead bias.** The model's training data likely includes much of 2022–2024, so its scores may reflect hindsight. This is the most important caveat. Statements released after its training cutoff provide the cleanest test, but they are few.
2. **The surprise measure is crude.** It compares the statement to the last one, not to market expectations. Fed funds futures pricing would give a true market surprise.
3. **Small sample.** 18 out-of-sample trades, concentrated in an unusually active policy cycle (2022–2026), which likely amplified the P&L.
4. **Daily data.** A 7-day window also contains CPI releases, payrolls and other news.
5. **Multiple testing.** Six assets and eleven horizons were examined. The 2-year result is more credible than a random hit because it is economically intuitive, monotonic across horizons and survives out-of-sample, but it should still be treated as provisional.

## 6. Conclusion and next steps

LLM-derived Fed tone surprises appear to carry information about front-end US rates that is not fully priced on the day, while FX and equities show no comparable effect. Next steps, in order of value:

- Measure surprises against fed funds futures pricing, and use intraday data around the 2pm release.
- Validate the LLM scores against hand-labelled statements and a second model (e.g. FinBERT).
- Restrict the test to statements after the LLM's training cutoff.
- Extend to the ECB, BoJ and MAS to test whether the effect generalises across G10 and Asian central banks.
