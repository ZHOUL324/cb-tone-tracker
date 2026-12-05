"""Download daily FX, equity and yield data into data/market_data.csv"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

START = "2014-12-01"   # a little before the first statement
OUT = Path("data/market_data.csv")

YAHOO = {               # column name : Yahoo ticker
    "USDJPY": "USDJPY=X",
    "EURUSD": "EURUSD=X",
    "DXY": "DX-Y.NYB",
    "SPX": "^GSPC",
}
FRED = {                # column name : FRED series id (yields in %)
    "US2Y": "DGS2",
    "US10Y": "DGS10",
}


def retry(func, *args, tries=5):
    for attempt in range(1, tries + 1):
        try:
            return func(*args)
        except Exception as e:
            if attempt == tries:
                raise
            print(f"  retry {attempt} in {5 * attempt}s ({type(e).__name__})")
            time.sleep(5 * attempt)


def get_yahoo(ticker):
    df = yf.download(ticker, start=START, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    return df["Close"].squeeze()


def get_fred(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
    return df.iloc[:, 0].loc[START:]


def main():
    data = {}
    for name, ticker in YAHOO.items():
        print("Yahoo:", name)
        data[name] = retry(get_yahoo, ticker)
        time.sleep(2)
    for name, sid in FRED.items():
        print("FRED:", name)
        data[name] = retry(get_fred, sid)

    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.groupby(df.index).last().sort_index()
    df.index.name = "date"
    df.to_csv(OUT)

    print(f"\nSaved {len(df)} rows to {OUT}")
    print("Missing values per column:\n", df.isna().sum())
    print(df.tail())

    df.plot(subplots=True, figsize=(10, 12), title="Market data overview")
    plt.tight_layout()
    Path("output").mkdir(exist_ok=True)
    plt.savefig("output/market_overview.png", dpi=100)
    print("Chart saved to output/market_overview.png")


if __name__ == "__main__":
    main()