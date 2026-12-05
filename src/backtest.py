"""Backtest: trade the post-FOMC drift in the 2y yield and EURUSD.

Rule: after a hawkish tone surprise, bet on the 2y yield rising / EURUSD falling
(opposite for dovish). Enter at the close on the statement day, hold N days.
Parameters are chosen on 2015-2021 only, then tested on 2022-2026.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TONE = Path("data/tone_scores.csv")
MKT = Path("data/market_data.csv")
OUT = Path("output")

UNSCHEDULED = pd.to_datetime(["2019-10-11", "2020-03-03", "2020-03-15", "2020-03-23", "2020-08-27"])
TRAIN_END = pd.Timestamp("2021-12-31")

ASSETS = {   # column: (unit, kind, expected sign after a hawkish surprise, round-trip cost)
    "US2Y":   ("bp", "yield", +1, 0.5),
    "EURUSD": ("%",  "price", -1, 0.02),
}
HOLDS = [1, 2, 3, 5, 7, 10]          # holding periods to test (trading days)
THRESHOLDS = [0.25, 0.5, 1.0]        # minimum |surprise| needed to trade
N_SHUFFLES = 2000


def forward_move(series, date, hold, kind):
    """Move from the close ON the statement day to `hold` trading days later."""
    s = series.dropna()
    after = s[s.index >= date]
    if len(after) <= hold:
        return np.nan
    p0, p1 = after.iloc[0], after.iloc[hold]
    return (p1 - p0) * 100 if kind == "yield" else np.log(p1 / p0) * 100


def run(events, col, hold, th, expected, cost):
    """P&L of each trade (after costs) for one parameter set."""
    signal = np.sign(events["surprise"]).where(events["surprise"].abs() >= th, 0)
    move = events[f"{col}_fwd{hold}"]
    pnl = expected * signal * move - cost * (signal != 0)
    return pnl[(signal != 0) & move.notna()]


def stats(pnl):
    n = len(pnl)
    if n < 3 or pnl.std() == 0:
        return {"trades": n}
    years = max((pnl.index[-1] - pnl.index[0]).days / 365.25, 1)
    cum = pnl.cumsum()
    return {
        "trades": n,
        "hit_rate": (pnl > 0).mean(),
        "avg_pnl": pnl.mean(),
        "total_pnl": pnl.sum(),
        "t_stat": pnl.mean() / pnl.std() * np.sqrt(n),
        "sharpe": pnl.mean() / pnl.std() * np.sqrt(n / years),
        "max_drawdown": (cum - cum.cummax()).min(),
    }


def shuffle_pvalue(test, col, hold, th, expected, cost, actual_total, rng):
    """Share of random surprise orderings that do at least as well as the real one."""
    wins = 0
    for _ in range(N_SHUFFLES):
        fake = test.copy()
        fake["surprise"] = rng.permutation(fake["surprise"].values)
        if run(fake, col, hold, th, expected, cost).sum() >= actual_total:
            wins += 1
    return wins / N_SHUFFLES


def show(title, s):
    print(f"  {title}: " + ", ".join(
        f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)

    tone = pd.read_csv(TONE, parse_dates=["date"]).sort_values("date")
    tone = tone[~tone["date"].isin(UNSCHEDULED)].copy()
    tone["surprise"] = tone["score"].diff()
    events = tone.dropna(subset=["surprise"]).set_index("date")[["score", "surprise"]]

    mkt = pd.read_csv(MKT, index_col="date", parse_dates=True).sort_index()
    for col, (_, kind, _, _) in ASSETS.items():
        for h in HOLDS:
            events[f"{col}_fwd{h}"] = [forward_move(mkt[col], d, h, kind) for d in events.index]

    train = events[events.index <= TRAIN_END]
    test = events[events.index > TRAIN_END]
    print(f"Train: {len(train)} meetings (2015-2021) | Test: {len(test)} meetings (2022-2026)")

    summary = []
    fig, axes = plt.subplots(len(ASSETS), 1, figsize=(11, 4.5 * len(ASSETS)))
    for ax, (col, (unit, _, expected, cost)) in zip(axes, ASSETS.items()):
        # 1. Search parameters on TRAIN data only
        grid = []
        for h in HOLDS:
            for th in THRESHOLDS:
                s = stats(run(train, col, h, th, expected, cost))
                s.update(hold=h, threshold=th)
                grid.append(s)
        grid = pd.DataFrame(grid)
        print(f"\n===== {col}: in-sample grid 2015-2021 (P&L in {unit}, after costs) =====")
        print(grid[["hold", "threshold", "trades", "hit_rate", "avg_pnl", "total_pnl", "t_stat"]]
              .round(2).to_string(index=False))

        best = grid.sort_values("t_stat", ascending=False).iloc[0]
        h, th = int(best["hold"]), float(best["threshold"])

        # 2. Apply the chosen rule to both periods
        pnl_train = run(train, col, h, th, expected, cost)
        pnl_test = run(test, col, h, th, expected, cost)
        s_train, s_test = stats(pnl_train), stats(pnl_test)
        p = shuffle_pvalue(test, col, h, th, expected, cost, pnl_test.sum(), rng)

        print(f"\n>>> {col} chosen rule: hold {h} days, trade when |surprise| >= {th}")
        show("IN-SAMPLE  2015-2021", s_train)
        show("OUT-SAMPLE 2022-2026", s_test)
        print(f"  Shuffle test p-value (out-of-sample): {p:.3f}")

        summary.append({"asset": col, "hold": h, "threshold": th,
                        **{f"train_{k}": v for k, v in s_train.items()},
                        **{f"test_{k}": v for k, v in s_test.items()},
                        "test_shuffle_p": p})

        # 3. Equity curve
        cum = pd.concat([pnl_train, pnl_test]).cumsum()
        ax.plot(cum.index, cum.values, marker=".", lw=1.2)
        ax.axvline(TRAIN_END, ls="--", color="grey")
        ax.axhline(0, color="black", lw=0.6)
        ax.text(TRAIN_END, ax.get_ylim()[1], "  out-of-sample ->", va="top", color="grey")
        ax.set_title(f"{col}: cumulative P&L ({unit}, after costs) - hold {h}d, |surprise| >= {th}, "
                     f"test p={p:.2f}")

    plt.tight_layout()
    plt.savefig(OUT / "backtest_equity.png", dpi=110)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(OUT / "backtest_summary.csv", index=False)
    print("\nSaved: output/backtest_summary.csv, output/backtest_equity.png")


if __name__ == "__main__":
    main()