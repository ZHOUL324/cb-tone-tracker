"""Event study: do FOMC tone surprises move FX, rates and equities?"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

TONE = Path("data/tone_scores.csv")
MKT = Path("data/market_data.csv")
OUT = Path("output")

# Unscheduled / non-standard releases: excluded so they don't distort the results
UNSCHEDULED = pd.to_datetime(["2019-10-11", "2020-03-03", "2020-03-15", "2020-03-23", "2020-08-27"])

ASSETS = {            # column: (label, kind, expected sign after a hawkish surprise)
    "US2Y":   ("US 2y yield (bp)",  "yield", +1),
    "US10Y":  ("US 10y yield (bp)", "yield", +1),
    "DXY":    ("Dollar index (%)",  "price", +1),
    "USDJPY": ("USDJPY (%)",        "price", +1),
    "EURUSD": ("EURUSD (%)",        "price", -1),
    "SPX":    ("S&P 500 (%)",       "price", -1),
}
HORIZONS = range(0, 11)   # trading days after the statement (0 = same-day close)
MAIN_H = 1                # main horizon for the scatter charts


def move(series, date, h, kind):
    """Change from the last close BEFORE the statement to h trading days after it."""
    s = series.dropna()
    before, after = s[s.index < date], s[s.index >= date]
    if before.empty or len(after) <= h:
        return np.nan
    p0, p1 = before.iloc[-1], after.iloc[h]
    return (p1 - p0) * 100 if kind == "yield" else np.log(p1 / p0) * 100   # bp or %


def regress(y, x):
    """OLS of market move on tone surprise, with robust standard errors."""
    d = pd.concat([y, x], axis=1).dropna()
    m = sm.OLS(d.iloc[:, 0], sm.add_constant(d.iloc[:, 1])).fit(cov_type="HC1")
    return m.params.iloc[1], m.bse.iloc[1], m.tvalues.iloc[1], m.rsquared, int(m.nobs)


def main():
    OUT.mkdir(exist_ok=True)

    # 1. Tone surprises (scheduled meetings only)
    tone = pd.read_csv(TONE, parse_dates=["date"]).sort_values("date")
    tone = tone[~tone["date"].isin(UNSCHEDULED)].copy()
    tone["surprise"] = tone["score"].diff()
    tone = tone.dropna(subset=["surprise"]).set_index("date")
    print(f"{len(tone)} scheduled statements with a tone surprise")

    # 2. Market moves after each statement
    mkt = pd.read_csv(MKT, index_col="date", parse_dates=True).sort_index()
    moves = {}
    for col, (_, kind, _) in ASSETS.items():
        for h in HORIZONS:
            moves[f"{col}_h{h}"] = [move(mkt[col], d, h, kind) for d in tone.index]
    events = pd.concat([tone[["score", "surprise"]],
                        pd.DataFrame(moves, index=tone.index)], axis=1)
    events.to_csv("data/event_moves.csv")

    # 3. Regressions: move = a + beta * surprise
    rows = []
    for col, (label, _, expected) in ASSETS.items():
        for h in HORIZONS:
            b, se, t, r2, n = regress(events[f"{col}_h{h}"], events["surprise"])
            rows.append({"asset": col, "horizon": h, "beta": b, "se": se, "t_stat": t,
                         "r2": r2, "n": n, "sign_as_expected": np.sign(b) == expected})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "event_study_results.csv", index=False)

    pd.set_option("display.float_format", "{:.2f}".format)
    for h in (0, 1, 5):
        print(f"\n=== Move per +1 hawkish surprise, {h} day(s) after ===")
        print(res[res.horizon == h][["asset", "beta", "t_stat", "r2", "n", "sign_as_expected"]]
              .to_string(index=False))

    # 4. Chart 1: scatter of surprise vs move (main horizon)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (col, (label, _, _)) in zip(axes.flat, ASSETS.items()):
        y = events[f"{col}_h{MAIN_H}"]
        ax.scatter(events["surprise"], y, alpha=0.6)
        r = res[(res.asset == col) & (res.horizon == MAIN_H)].iloc[0]
        xs = np.linspace(events["surprise"].min(), events["surprise"].max(), 50)
        ax.plot(xs, y.mean() - r.beta * events["surprise"].mean() + r.beta * xs, color="red")
        ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
        ax.set_title(f"{label}\nbeta={r.beta:.2f}, t={r.t_stat:.1f}")
        ax.set_xlabel("Tone surprise (+ = more hawkish)")
    fig.suptitle(f"Market move {MAIN_H} day after FOMC statement vs tone surprise")
    plt.tight_layout(); plt.savefig(OUT / "event_scatter.png", dpi=110); plt.close(fig)

    # 5. Chart 2: how the reaction builds over 0-10 days (beta with 95% band)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (col, (label, _, _)) in zip(axes.flat, ASSETS.items()):
        r = res[res.asset == col]
        ax.plot(r.horizon, r.beta, marker="o")
        ax.fill_between(r.horizon, r.beta - 1.96 * r.se, r.beta + 1.96 * r.se, alpha=0.2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(label); ax.set_xlabel("Trading days after statement")
    fig.suptitle("Market response per +1 hawkish tone surprise (95% confidence band)")
    plt.tight_layout(); plt.savefig(OUT / "event_response.png", dpi=110); plt.close(fig)

    print("\nSaved: output/event_study_results.csv, output/event_scatter.png, "
          "output/event_response.png, data/event_moves.csv")


if __name__ == "__main__":
    main()