"""Check public forecast tables, publication cutoffs, and rolling prediction identities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from monthly import predict, score_panel


def check_source(path, panel):
    """Reconstruct 12 public forecasts from source and compare with a state-space implementation."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    trades = pd.read_csv(path, usecols=["gu","date","area","amount","cancelled"], parse_dates=["date","cancelled"])
    trades = trades[(trades.area >= 20) & (trades.amount >= 5000)].copy()
    trades["ppm"] = trades.amount / trades.area
    saved = panel.set_index(["month","gu"])
    largest_error = 0
    for month in ["2022-07","2025-01","2026-03","2026-09"]:
        origin = pd.Timestamp(month+"-01")
        for gu in ["강남구","종로구","노원구"]:
            row = saved.loc[(month,gu)]
            mature = pd.Period(row.last_mature_month, "M")
            earlier = trades[(trades.gu == gu) & (trades.date <= mature.end_time)
                             & (trades.cancelled.isna() | (trades.cancelled >= origin))]
            assert (earlier.date + pd.Timedelta(days=30) < origin).all()
            index = pd.period_range("2020-01", mature, freq="M")
            medians = earlier.groupby(earlier.date.dt.to_period("M")).ppm.median().reindex(index)
            horizon = int(row.forecast_horizon)
            forecast, naive, phi, *_ = predict(medians, horizon)
            assert np.allclose([forecast, naive, phi], [row.sarima_ppm, row.naive_ppm, row.seasonal_phi])
            reference = SARIMAX(np.log(medians.ffill()).to_numpy(), order=(0,1,0), seasonal_order=(1,0,0,12))
            log_prediction = reference.filter([phi,0.01]).forecast(horizon)[-1]
            largest_error = max(largest_error, abs(np.exp(log_prediction)-forecast))
    assert largest_error < .001
    print(f"PASS 12 source reconstructions and state-space forecasts; max difference {largest_error:.3g} manwon/sqm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", type=Path, help="Also cross-check sampled predictions directly against raw trades with statsmodels")
    args = parser.parse_args()
    panel = pd.read_csv(HERE/"district_forecasts.csv")
    assert len(panel) == 81*25 and not panel.duplicated(["month","gu"]).any()
    origin = pd.PeriodIndex(panel.month,freq="M").start_time
    mature = pd.PeriodIndex(panel.last_mature_month,freq="M").end_time.normalize()
    assert ((mature + pd.Timedelta(days=30)) < origin).all()
    assert (((mature + pd.offsets.MonthEnd()) + pd.Timedelta(days=30)) >= origin).all()
    prices = pd.read_csv(HERE.parent/"analysis"/"monthly.csv").set_index("month")
    assert panel.groupby("month").uncancelled_n.sum().eq(prices.n).all()
    scores = pd.read_csv(HERE/"forecast_scores.csv")
    pd.testing.assert_frame_equal(score_panel(panel), scores, rtol=1e-11, atol=1e-11)
    rates = pd.read_csv(HERE/"mortgage.csv")
    vintages = pd.read_csv(HERE/"avm_rate_vintages.csv")
    assert len(rates) == 88 and rates.scheduled_release_date.notna().all()
    assert len(vintages)==81 and vintages.month.is_unique
    for row in vintages.itertuples():
        available = rates[rates.scheduled_release_date < row.month+"-01"]
        latest = available.sort_values("month").iloc[-1]
        assert row.source_month == latest.month and row.mortgage_rate_asof == latest.mortgage_rate_pct
    for _, frame in pd.read_csv(HERE/"rate_correlations.csv").groupby(["gu","rate","period"]):
        assert set(frame.lag) == set(range(1,7)) and frame.months.nunique()==1
        assert frame.iloc[:, -2:].abs().le(1).all().all()
    scores = pd.read_csv(HERE/"avm_scores.csv").set_index(["stage","features"])
    for row in pd.read_csv(HERE/"avm_paired.csv").itertuples():
        a,b = scores.loc[(row.stage,row.before)], scores.loc[(row.stage,row.after)]
        assert a.n == b.n == row.n and np.isclose(a.mape_pct-b.mape_pct,row.mape_reduction_pp)
    sensitivity = pd.read_csv(HERE/"avm_lexicon_sensitivity.csv")
    assert sensitivity.stage.is_unique and set(sensitivity.stage) == set(scores.index.get_level_values("stage"))
    for row in sensitivity.itertuples():
        baseline = scores.loc[(row.stage, "news")]
        assert baseline.n == row.n and np.isclose(baseline.mape_pct, row.news_mape_pct)
        assert np.isclose(row.news_mape_pct - row.news_plus_lex_mape_pct, row.mape_reduction_pp)
        assert 0 <= row.positive_months <= row.months and 0 <= row.positive_quarters <= row.quarters
    # Check a recursively generated annual AR process against its analytic conditional forecast.
    delta = [.02,-.03,.01,.04,-.02,.02,-.03,.01,.05,-.01,.01,-.04]
    for _ in range(48):
        delta.append(.6*delta[-12])
    series = pd.Series(np.exp(6.1+np.cumsum([0]+delta)))
    for steps in [2,3,15]:
        out, naive, phi, n, filled, method = predict(series, steps)
        expected = delta.copy()
        for _ in range(steps):
            expected.append(.6 * expected[-12])
        assert method=="seasonal_ar" and n==len(series) and filled==0
        assert np.isclose(phi,.6) and np.isclose(naive,series.iloc[-1])
        assert np.isclose(out,series.iloc[-1]*np.exp(sum(expected[-steps:])))
    print("PASS monthly exposure, publication calendar, denominators, paired metrics and seasonal recursion")
    if args.trades:
        check_source(args.trades, panel)


if __name__ == "__main__":
    main()
