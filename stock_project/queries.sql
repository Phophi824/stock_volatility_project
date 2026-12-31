-- name: daily_returns
DROP VIEW IF EXISTS daily_returns;
CREATE VIEW daily_returns AS
SELECT ticker, date, close,
       close / LAG(close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS ret
FROM prices;

-- name: summary
-- Annualised return, volatility and Sharpe ratio (252 trading days)
WITH s AS (
  SELECT ticker, COUNT(ret) AS n, AVG(ret) AS mean, SUM(ret*ret) AS sumsq
  FROM daily_returns WHERE ret IS NOT NULL GROUP BY ticker
)
SELECT ticker, n AS days,
       mean*252 AS annual_return,
       SQRT((sumsq - n*mean*mean)/(n-1)) * SQRT(252) AS annual_volatility,
       (mean*252 - :rf) / (SQRT((sumsq - n*mean*mean)/(n-1)) * SQRT(252)) AS sharpe
FROM s ORDER BY sharpe DESC;

-- name: rolling_volatility
WITH w AS (
  SELECT ticker, date,
         COUNT(ret)   OVER win AS n,
         AVG(ret)     OVER win AS mean,
         SUM(ret*ret) OVER win AS sumsq
  FROM daily_returns WHERE ret IS NOT NULL
  WINDOW win AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)
)
SELECT ticker, date, SQRT(MAX(sumsq - n*mean*mean, 0)/(n-1)) * SQRT(252) AS vol_30d
FROM w WHERE n = 30 ORDER BY ticker, date;

-- name: max_drawdown
WITH p AS (
  SELECT ticker, close / MAX(close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS dd
  FROM prices
)
SELECT ticker, MIN(dd) AS max_drawdown FROM p GROUP BY ticker;

-- name: beta
WITH j AS (
  SELECT s.ticker, s.ret AS x, m.ret AS y
  FROM daily_returns s JOIN daily_returns m ON s.date = m.date AND m.ticker = :benchmark
  WHERE s.ret IS NOT NULL AND m.ret IS NOT NULL
)
SELECT ticker, (AVG(x*y) - AVG(x)*AVG(y)) / (AVG(y*y) - AVG(y)*AVG(y)) AS beta
FROM j GROUP BY ticker;

-- name: monthly_returns
WITH m AS (
  SELECT ticker, strftime('%Y-%m', date) AS month, close,
         ROW_NUMBER() OVER (PARTITION BY ticker, strftime('%Y-%m', date) ORDER BY date DESC) AS rn
  FROM prices
)
SELECT ticker, month, close / LAG(close) OVER (PARTITION BY ticker ORDER BY month) - 1 AS monthly_return
FROM m WHERE rn = 1 ORDER BY ticker, month;
