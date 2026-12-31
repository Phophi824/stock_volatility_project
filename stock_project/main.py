"""Stock market volatility and return analysis (Python + SQLite).

python main.py           download real prices from Yahoo Finance
python main.py --sample  use made-up data (offline testing only)
"""
import math
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis

TICKERS = ["NPN.JO", "SBK.JO", "SOL.JO", "MTN.JO", "SHP.JO"]
BENCHMARK = "STX40.JO"          # Top 40 ETF, used as the market
START, END = "2021-01-01", "2026-01-01"   # END is excluded
RISK_FREE = 0.07                # assumption: replace with a current T-bill rate

HERE = Path(__file__).parent
SAMPLE = "--sample" in sys.argv
OUT = HERE / ("output_sample" if SAMPLE else "output")


def download_prices():
    import yfinance as yf
    raw = yf.download(TICKERS + [BENCHMARK], start=START, end=END, auto_adjust=True)
    if raw.empty:
        sys.exit("No data downloaded. Check your internet connection and tickers.")
    close = raw["Close"]
    missing = [t for t in close.columns if close[t].isna().all()]
    if missing:
        sys.exit(f"No data for: {missing}")
    ratio = close / close.median()
    high, low = ratio > 30, ratio < 1 / 30
    print("Unit errors corrected:", (high.sum() + low.sum()).to_dict())
    close = close.mask(high, close / 100).mask(low, close * 100)
    return close


def sample_prices():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(START, END, inclusive="left")
    market = rng.normal(0.0004, 0.010, len(dates))
    data = {BENCHMARK: market}
    for i, t in enumerate(TICKERS):
        data[t] = (0.6 + 0.2 * i) * market + rng.normal(0.0001, 0.012, len(dates))
    return 100 * (1 + pd.DataFrame(data, index=dates)).cumprod()


def load_database(close):
    con = sqlite3.connect(OUT / "stocks.db")
    con.create_function("SQRT", 1, lambda x: None if x is None else math.sqrt(x))
    con.executescript("""
        DROP TABLE IF EXISTS prices;
        CREATE TABLE prices (
            ticker TEXT NOT NULL,
            date   TEXT NOT NULL,
            close  REAL NOT NULL CHECK (close > 0),
            PRIMARY KEY (ticker, date)
        );""")
    long = close.rename_axis(index="date", columns="ticker").stack().rename("close").dropna().reset_index()
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    long.to_sql("prices", con, if_exists="append", index=False)
    return con


def read_queries():
    blocks = (HERE / "queries.sql").read_text().split("-- name: ")[1:]
    return dict(block.split("\n", 1) for block in blocks)


def save_chart(df, title, ylabel, name, kind="line"):
    ax = df.plot(kind=kind, figsize=(10, 5), title=title)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def main():
    OUT.mkdir(exist_ok=True)
    con = load_database(sample_prices() if SAMPLE else download_prices())
    q = read_queries()
    con.executescript(q["daily_returns"])

    params = {"rf": RISK_FREE, "benchmark": BENCHMARK}
    run = lambda name: pd.read_sql(q[name], con, params=params)

    summary = run("summary").merge(run("max_drawdown"), on="ticker").merge(run("beta"), on="ticker")
    summary.to_csv(OUT / "summary.csv", index=False)
    run("monthly_returns").to_csv(OUT / "monthly_returns.csv", index=False)
    print(summary.round(3).to_string(index=False))

    returns = pd.read_sql("SELECT ticker, date, close, ret FROM daily_returns", con, parse_dates=["date"])

    big = returns[returns.ret.abs() > 0.30]
    if not big.empty:
        print("\nWARNING: daily moves over 30%. Check these for data errors:")
        print(big.to_string(index=False))

    prices = returns.pivot(index="date", columns="ticker", values="close").dropna()
    save_chart(prices / prices.iloc[0] * 100, "Growth of 100 invested", "Value", "growth.png")

    vol = run("rolling_volatility")
    vol["date"] = pd.to_datetime(vol["date"])
    save_chart(vol.pivot(index="date", columns="ticker", values="vol_30d"),
               "30-day rolling annualised volatility", "Volatility", "rolling_volatility.png")

    save_chart(summary.set_index("ticker")[["annual_return", "annual_volatility"]],
               "Return versus risk", "Per year", "risk_return.png", kind="bar")

    corr = returns.pivot(index="date", columns="ticker", values="ret").corr()
    corr.to_csv(OUT / "correlation.csv")
    print("\nCorrelation of daily returns:\n", corr.round(2))
    analysis.run_all(prices, BENCHMARK, RISK_FREE, OUT)
    con.close()


if __name__ == "__main__":
    main()
