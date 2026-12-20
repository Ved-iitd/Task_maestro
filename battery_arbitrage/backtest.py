"""
MILP Battery Storage Arbitrage Optimizer & Backtester (`battery_arbitrage/backtest.py`):
  - Optimizes 24-hour charge/discharge schedule using `scipy.optimize.milp` on forecasted prices
  - Enforces physical BESS constraints: 10 MWh capacity, 2.5 MW power, 90% RTE, 10%-90% SOC,
    and binary variables preventing simultaneous charge + discharge
  - Settles P&L on actual IEX prices and benchmarks vs. a dumb Night-Charge/Evening-Discharge rule

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/battery_arbitrage/backtest.py
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from forecaster import train_and_forecast

CAPACITY_MWH = 10.0
MAX_POWER_MW = 2.5
ETA_C = math.sqrt(0.90)  # 90% round-trip efficiency
ETA_D = math.sqrt(0.90)
SOC_MIN = 0.10 * CAPACITY_MWH
SOC_MAX = 0.90 * CAPACITY_MWH
SOC_INIT = 0.50 * CAPACITY_MWH


def solve_milp_day(forecast_prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve 24-hr BESS arbitrage MILP. Variables: [c_0..23, d_0..23, soc_0..23, u_0..23]."""
    T = len(forecast_prices)
    n_vars = 4 * T

    # Minimize sum(p_t * (c_t - d_t))  <=>  Maximize revenue
    c_obj = np.zeros(n_vars)
    c_obj[:T] = forecast_prices
    c_obj[T : 2 * T] = -forecast_prices

    lb = np.zeros(n_vars)
    ub = np.zeros(n_vars)
    ub[:T] = MAX_POWER_MW
    ub[T : 2 * T] = MAX_POWER_MW
    lb[2 * T : 3 * T] = SOC_MIN
    ub[2 * T : 3 * T] = SOC_MAX
    ub[3 * T :] = 1.0  # Binary mode indicator u_t in {0, 1}

    integrality = np.zeros(n_vars)
    integrality[3 * T :] = 1

    rows, rhs_lb, rhs_ub = [], [], []

    # 1. SOC dynamics: soc_t - soc_{t-1} - eta_c*c_t + (1/eta_d)*d_t == 0
    for t in range(T):
        row = np.zeros(n_vars)
        row[2 * T + t] = 1.0
        row[t] = -ETA_C
        row[T + t] = 1.0 / ETA_D
        if t == 0:
            rows.append(row)
            rhs_lb.append(SOC_INIT)
            rhs_ub.append(SOC_INIT)
        else:
            row[2 * T + (t - 1)] = -1.0
            rows.append(row)
            rhs_lb.append(0.0)
            rhs_ub.append(0.0)

    # 2. End-of-day cyclic SOC >= SOC_INIT (prevents dumping battery on day end)
    row_end = np.zeros(n_vars)
    row_end[3 * T - 1] = 1.0
    rows.append(row_end)
    rhs_lb.append(SOC_INIT)
    rhs_ub.append(SOC_MAX)

    # 3. Mutual exclusivity: c_t <= P_max * u_t  and  d_t <= P_max * (1 - u_t)
    for t in range(T):
        r1 = np.zeros(n_vars)
        r1[t] = 1.0
        r1[3 * T + t] = -MAX_POWER_MW
        rows.append(r1)
        rhs_lb.append(-np.inf)
        rhs_ub.append(0.0)

        r2 = np.zeros(n_vars)
        r2[T + t] = 1.0
        r2[3 * T + t] = MAX_POWER_MW
        rows.append(r2)
        rhs_lb.append(-np.inf)
        rhs_ub.append(MAX_POWER_MW)

    constraints = LinearConstraint(np.array(rows), rhs_lb, rhs_ub)
    res = milp(c=c_obj, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)
    if not res.success:
        return np.zeros(T), np.zeros(T)
    return res.x[:T], res.x[T : 2 * T]


def dumb_baseline_day(T: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Dumb baseline: charge at night (01:00-04:00), discharge in evening (19:00-22:00)."""
    c = np.zeros(T)
    d = np.zeros(T)
    c[1:5] = 2.0  # 8 MWh charged
    d[19:23] = 2.0 * 0.90  # 7.2 MWh discharged after 90% RTE
    return c, d


def compute_trading_metrics(daily_pnl: np.ndarray) -> dict[str, float]:
    total_rev = float(np.sum(daily_pnl))
    rev_per_mwh = total_rev / CAPACITY_MWH
    mean_d = float(np.mean(daily_pnl))
    std_d = float(np.std(daily_pnl, ddof=1)) or 1e-9
    sharpe = (mean_d / std_d) * math.sqrt(252)

    cum = np.cumsum(daily_pnl)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    drawdown = peak - cum
    max_dd = float(np.max(drawdown)) if len(drawdown) else 0.0
    return {
        "total_revenue_inr": round(total_rev, 2),
        "revenue_per_mwh_inr": round(rev_per_mwh, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_inr": round(max_dd, 2),
    }


def main() -> None:
    test_df, fc_metrics = train_and_forecast(days=90, test_days=30)
    n_days = len(test_df) // 24

    milp_pnl, base_pnl = [], []
    for d in range(n_days):
        sl = test_df.iloc[d * 24 : (d + 1) * 24]
        actual_p = sl["price_inr_mwh"].to_numpy()
        forecast_p = sl["forecast_inr_mwh"].to_numpy()

        c_opt, d_opt = solve_milp_day(forecast_p)
        milp_pnl.append(float(np.sum(actual_p * (d_opt - c_opt))))

        c_base, d_base = dumb_baseline_day()
        base_pnl.append(float(np.sum(actual_p * (d_base - c_base))))

    m_milp = compute_trading_metrics(np.array(milp_pnl))
    m_base = compute_trading_metrics(np.array(base_pnl))
    pct_gain = round(((m_milp["total_revenue_inr"] - m_base["total_revenue_inr"]) / abs(m_base["total_revenue_inr"])) * 100.0, 1)

    print("=" * 65)
    print("⚡ IEX DAY-AHEAD BATTERY ARBITRAGE BACKTEST (30-Day Out-of-Sample)")
    print("=" * 65)
    print(f"Price Forecast  -> RMSE: ₹{fc_metrics['rmse_inr_mwh']}/MWh | MAPE: {fc_metrics['mape_pct']}%")
    print(f"Dumb Baseline   -> Rev: ₹{m_base['total_revenue_inr']:,.2f} (₹{m_base['revenue_per_mwh_inr']:,.2f}/MWh) | Sharpe: {m_base['sharpe_ratio']} | MaxDD: ₹{m_base['max_drawdown_inr']:,.2f}")
    print(f"MILP Arbitrage  -> Rev: ₹{m_milp['total_revenue_inr']:,.2f} (₹{m_milp['revenue_per_mwh_inr']:,.2f}/MWh) | Sharpe: {m_milp['sharpe_ratio']} | MaxDD: ₹{m_milp['max_drawdown_inr']:,.2f}")
    print(f"Improvement     -> +{pct_gain}% revenue over baseline!")
    print("=" * 65)


if __name__ == "__main__":
    main()
