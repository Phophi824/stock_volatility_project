"""Extra analysis: CAGR, beta tests, normality, GARCH(1,1) and portfolios."""
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from scipy.optimize import minimize


def run_all(prices, benchmark, rf, out):
    """prices: DataFrame of closes (date index, one column per ticker), common dates only."""
    ret = prices.pct_change().dropna()
    shares = [c for c in ret.columns if c != benchmark]
    years = (prices.index[-1] - prices.index[0]).days / 365.25

    tests, garch = [], []
    for t in ret.columns:
        jb = stats.jarque_bera(ret[t])
        row = {"ticker": t,
               "cagr": (prices[t].iloc[-1] / prices[t].iloc[0]) ** (1 / years) - 1,
               "jarque_bera": jb.statistic, "normality_p": jb.pvalue}
        if t != benchmark:
            reg = stats.linregress(ret[benchmark], ret[t])
            t_one = (reg.slope - 1) / reg.stderr
            row.update(beta=reg.slope, r_squared=reg.rvalue ** 2,
                       p_beta_is_0=reg.pvalue,
                       p_beta_is_1=2 * stats.t.sf(abs(t_one), len(ret) - 2))
        tests.append(row)

        fit = arch_model(ret[t] * 100, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
        next_var = fit.forecast(horizon=1).variance.iloc[-1, 0]
        garch.append({"ticker": t, "alpha": fit.params["alpha[1]"], "beta_garch": fit.params["beta[1]"],
                      "persistence": fit.params["alpha[1]"] + fit.params["beta[1]"],
                      "next_day_vol_annualised": np.sqrt(next_var * 252) / 100,
                      "converged": fit.convergence_flag == 0})

    mean = ret[shares].mean().values * 252
    cov = ret[shares].cov().values * 252
    n = len(shares)
    equal = np.full(n, 1 / n)
    best = minimize(lambda w: w @ cov @ w, equal, method="SLSQP", bounds=[(0, 1)] * n,
                    constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                    options={"ftol": 1e-12})
    if not best.success:
        raise RuntimeError(f"Minimum variance optimisation failed: {best.message}")

    ports = []
    for name, w in (("equal_weight", equal), ("minimum_variance", best.x)):
        r, v = w @ mean, np.sqrt(w @ cov @ w)
        ports.append({"portfolio": name, "annual_return": r, "annual_volatility": v,
                      "sharpe": (r - rf) / v, **dict(zip(shares, w))})

    for name, rows in (("tests", tests), ("garch", garch), ("portfolios", ports)):
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name.upper()}\n{df.round(4).to_string(index=False)}")
