"""Expanding monthly district forecasts using only information available before month start."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from run import asof_training, read_trades

START = "2020-01-01"
STOP = "2026-09-30"
STAGES = {
    "stress_2022H2": ("2022-07-01", "2023-01-01"),
    "validation_2025": ("2025-01-01", "2026-01-01"),
    "test_2026": ("2026-01-01", "2026-10-01"),
}


def predict(series, horizon):
    """Conditional LS for SARIMA(0,1,0)(1,0,0)[12] on log monthly medians."""
    known = series.dropna()
    if known.empty:
        return np.nan, np.nan, np.nan, 0, 0, "no_history"
    # No trailing month's value or future monthly observation is used to fill an earlier gap.
    series = series.loc[known.index[0]:].ffill()
    filled = len(series) - len(known)
    latest = float(series.iloc[-1])
    if len(known) < 24:
        return latest, latest, np.nan, len(known), filled, "warmup_naive"
    diffs = np.diff(np.log(series))
    past, current = diffs[:-12], diffs[12:]
    denom = past @ past
    phi = float(np.clip((past @ current) / denom, -.98, .98)) if denom > 0 else 0.
    seasonal_diffs = list(diffs)
    log_next = np.log(latest)
    for _ in range(horizon):
        change = phi * seasonal_diffs[-12]
        seasonal_diffs.append(change)
        log_next += change
    return float(np.exp(log_next)), latest, phi, len(known), filled, "seasonal_ar"


def forecasts(trades):
    districts = sorted(trades.gu.unique())
    months = pd.period_range(START, STOP, freq="M")
    sales = trades[["gu", "date", "cancelled", "actual_ppm"]].copy()
    sales["contract_month"] = sales.date.dt.to_period("M")
    actual = sales[sales.cancelled.isna()].groupby(["contract_month", "gu"]).actual_ppm.agg(["size","median"])
    assert actual.index.is_unique
    rows = []
    for month in months:
        origin = month.start_time
        last_possible_day = origin - pd.Timedelta(days=31)
        last_full = last_possible_day.to_period("M")
        if not last_possible_day.is_month_end:
            last_full -= 1
        # The monthly label only matures when even the month's last day's trade had 30 days to be reported.
        assert last_full.end_time.normalize() + pd.Timedelta(days=30) < origin
        horizon = month.ordinal - last_full.ordinal
        history = sales.loc[asof_training(sales, origin) & sales.contract_month.le(last_full)]
        window = pd.period_range(months[0], last_full, freq="M")
        medians = history.groupby(["contract_month", "gu"]).actual_ppm.median().unstack().reindex(index=window, columns=districts)
        for gu in districts:
            estimate, naive, phi, observed, filled, method = predict(medians[gu], horizon)
            if (month, gu) in actual.index:
                n, outcome = actual.loc[(month, gu)]
            else:
                n, outcome = 0, np.nan
            rows.append({
                "month": str(month), "gu": gu, "last_mature_month": str(last_full),
                "forecast_horizon": horizon, "observed_months": observed, "filled_past_months": filled,
                "method": method, "seasonal_phi": phi, "sarima_ppm": estimate, "naive_ppm": naive,
                "uncancelled_n": int(n), "actual_ppm": outcome,
            })
    panel = pd.DataFrame(rows)
    assert len(panel) == len(months) * len(districts)
    return panel


def score_panel(panel):
    records = []
    for stage, (start, stop) in STAGES.items():
        sample = panel.loc[panel.month.between(start[:7], stop[:7], inclusive="left")].copy()
        common = sample.dropna(subset=["sarima_ppm", "naive_ppm", "actual_ppm"])
        assert len(common) == sample.uncancelled_n.gt(0).sum() and common.method.eq("seasonal_ar").all()
        for model in ["naive", "sarima"]:
            ape = (common[f"{model}_ppm"] / common.actual_ppm - 1).abs()
            records.append({"stage": stage, "model": model, "district_months": len(common),
                            "unscored_zero_trades": len(sample)-len(common),
                            "districts": common.gu.nunique(), "months": common.month.nunique(),
                            "mape_pct": 100 * ape.mean(),
                            "mae_manwon_per_m2": (common[f"{model}_ppm"] - common.actual_ppm).abs().mean()})
    return pd.DataFrame(records)


def correlations(trades, mortgage, policy):
    """Retrospective descriptive CCF; all six lags and both rate series share a date mask."""
    clean = trades[trades.cancelled.isna()].copy()
    clean["month"] = clean.date.dt.to_period("M")
    prices = clean.groupby(["month", "gu"]).actual_ppm.median().unstack()
    prices["서울 전체"] = clean.groupby("month").actual_ppm.median()
    rate_index = mortgage.index.union(policy.index).sort_values()
    rates = pd.DataFrame({"mortgage": mortgage.mortgage_rate_pct, "policy": policy}, index=rate_index)
    observations = []
    for gu, series in prices.items():
        inputs = pd.DataFrame({"log_price": np.log(series), "price_change": np.log(series).diff()})
        for rate in rates:
            for lag in range(1, 7):
                inputs[f"{rate}_level_{lag}"] = rates[rate].shift(lag)
                inputs[f"{rate}_change_{lag}"] = rates[rate].diff().shift(lag)
        for period, end in [("through_2024", "2024-12"), ("full_descriptive", "2026-09")]:
            common = inputs.loc[:end].dropna()
            for rate in rates:
                for lag in range(1, 7):
                    observations.append({"period": period, "gu": gu, "rate": rate, "months": len(common),
                        "first_month": str(common.index[0]), "last_month": str(common.index[-1]), "lag": lag,
                        "pearson_logprice_rate_level": common.log_price.corr(common[f"{rate}_level_{lag}"]),
                        "pearson_logprice_change_rate_change": common.price_change.corr(common[f"{rate}_change_{lag}"])})
    return pd.DataFrame(observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", type=Path, default=HERE.parent/"trades/trades.csv.gz")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trades, _ = read_trades(args.trades, START, STOP)
    panel = forecasts(trades)
    panel.to_csv(args.out/"district_forecasts.csv", index=False, encoding="utf-8-sig")
    result = score_panel(panel)
    result.to_csv(args.out/"forecast_scores.csv", index=False, encoding="utf-8-sig")
    mortgage = pd.read_csv(HERE/"mortgage.csv")
    mortgage.index = pd.PeriodIndex(mortgage.month, freq="M")
    policy = pd.read_csv(HERE.parent/"macro/lagged.csv")
    policy.index = pd.PeriodIndex(policy.month, freq="M") - 1
    corr = correlations(trades, mortgage, policy.policy_rate_lag1)
    corr.to_csv(args.out/"rate_correlations.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
