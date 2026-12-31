# Stock Market Volatility and Return Analysis (JSE)

## Aim
Measure and compare the return and risk of five JSE shares against a Top 40 ETF, 2021 to 2025.

## Research questions
1. Which share had the highest return and which the highest volatility?
2. Did higher risk come with higher return?
3. How sensitive is each share to the market (beta)?
4. How does volatility change over time?

## How to run
    pip install -r requirements.txt
    python main.py            # real data, needs internet
    python main.py --sample   # made-up data, testing only

Extra analysis (`analysis.py`): CAGR, beta significance tests, Jarque-Bera normality test, GARCH(1,1) and equal-weight versus minimum-variance portfolios.

## Method
| Measure | Calculation |
|---|---|
| Daily return | P(t) / P(t-1) - 1 |
| Annualised return | mean daily return x 252 (arithmetic, not compound growth) |
| Annualised volatility | standard deviation of daily returns x sqrt(252) |
| Sharpe ratio | (annual return - risk-free rate) / annual volatility |
| Beta | covariance(share, market) / variance(market) |
| Maximum drawdown | largest fall from a previous peak |

Data: Yahoo Finance adjusted closing prices, stored in SQLite.
SQL does the calculations (window functions, joins, CTEs); Python downloads, loads and charts.

## Findings (complete after running on real data)
- Highest return:
- Highest volatility:
- Best Sharpe ratio:
- Highest and lowest beta:
- Periods when volatility spiked, and likely causes:

## Limitations
- Past returns do not predict future returns.
- Five hand-picked shares are not the whole market (selection bias).
- The risk-free rate is held constant at an assumed 7%.
- Volatility treats rises and falls alike.
- Yahoo data can contain errors, especially for JSE listings.
