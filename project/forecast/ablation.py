"""Paired chronological transaction AVM comparisons for market and news features."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from monthly import HERE, START, STOP, STAGES
import run as avm


def monthly_features(data, news_path):
    period = data.date.dt.to_period("M")
    price_panel = pd.read_csv(HERE / "district_forecasts.csv")
    price_panel["month"] = pd.PeriodIndex(price_panel.month, freq="M")
    lookup = price_panel.set_index(["month", "gu"]).sarima_ppm
    assert lookup.index.is_unique
    data["log_district_forecast"] = np.log(lookup.reindex(pd.MultiIndex.from_arrays([period, data.gu])).to_numpy())
    policy = pd.read_csv(HERE.parent / "macro/lagged.csv")
    policy.index = pd.PeriodIndex(policy.month, freq="M")
    data["policy_rate_lag1"] = period.map(policy.policy_rate_lag1)
    mortgage = pd.read_csv(HERE / "mortgage.csv", parse_dates=["scheduled_release_date"])
    mortgage["month"] = pd.PeriodIndex(mortgage.month, freq="M")
    used = []
    for month in sorted(period.unique()):
        available = mortgage[mortgage.scheduled_release_date.lt(month.start_time) & mortgage.month.lt(month)]
        if available.empty:
            raise ValueError(f"No mortgage history for {month}")
        last = available.sort_values("month").iloc[-1]
        used.append((month, last["month"], last.scheduled_release_date.date(), last.mortgage_rate_pct))
    provenance = pd.DataFrame(used, columns=["month", "source_month", "scheduled_release_date", "mortgage_rate_asof"])
    data["mortgage_rate_asof"] = period.map(provenance.set_index("month").mortgage_rate_asof)
    if data[["policy_rate_lag1", "mortgage_rate_asof"]].isna().any().any():
        raise ValueError("A required rate is missing")
    news_cols = []
    if news_path:
        news = pd.read_csv(news_path)
        target = pd.PeriodIndex(news.month, freq="M")
        source = pd.PeriodIndex(news.source_month, freq="M")
        if not target.is_unique or not (source == target - 1).all():
            raise ValueError("News must be keyed by target month with prior-month publication data")
        news.index = target
        if not period.isin(target).all():
            raise ValueError("News file must explicitly mark absent coverage throughout the sample")
        news_cols = ["news_count_lag1", *[f"news_topic_{i}_lag1" for i in range(1,5)], "news_missing_lag1"]
        for col in [*news_cols, "news_sent_lag1"]:
            data[col] = period.map(news[col])
    return news_cols, provenance


def paired_metrics(ape_prev, ape_next, month):
    reduction = 100 * (ape_prev - ape_next)
    sums = pd.Series(reduction.to_numpy()).groupby(month.to_numpy()).sum().to_numpy()
    # Exact sign-flip sensitivity at month level keeps within-month observations together.
    sign_flips = np.array(list(product([-1,1], repeat=len(sums))))
    p_month = (np.abs(sign_flips @ sums) >= abs(sums.sum()) - 1e-10).mean()
    return {"mape_reduction_pp": reduction.mean(),
            "wilcoxon_p_trade": float(wilcoxon(reduction, method="asymptotic").pvalue)
                                if reduction.ne(0).any() else 1.,
            "signflip_p_month": p_month, "positive_months": int((sums > 0).sum()), "months": len(sums)}


def predict_amount(train, target, features, log_price):
    x, v = avm.encode(train, target, features)
    estimate = np.exp(avm.boost(15).fit(x, log_price).predict(v)) * target.area
    assert np.isfinite(estimate).all()
    return estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", type=Path, default=HERE.parent/"trades/trades.csv.gz")
    parser.add_argument("--news", type=Path, default=HERE.parent/"news/monthly.csv")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    trades, _ = avm.read_trades(args.trades, START, STOP)
    avm.add_histories(trades)
    news_cols, provenance = monthly_features(trades, args.news)
    provenance.to_csv(args.out/"avm_rate_vintages.csv", index=False)
    specs = {"basic": avm.BASIC, "history_cluster": avm.BASIC + avm.HISTORY}
    specs["rates"] = specs["history_cluster"] + ["policy_rate_lag1", "mortgage_rate_asof"]
    specs["sarima"] = specs["rates"] + ["log_district_forecast"]
    if args.news:
        specs["news"] = specs["sarima"] + news_cols
    metrics, paired, quarters, stages, exploratory = [], [], [], {}, []
    for stage, (begin, end) in STAGES.items():
        fit = avm.asof_training(trades, begin)
        evaluate = trades.date.ge(begin) & trades.date.lt(end) & trades.cancelled.isna() & trades.baseline_ppm.notna()
        trades["cluster"] = avm.clusters(trades, fit)
        train = trades.loc[fit]
        target = trades.loc[evaluate]
        y = np.log(train.actual_ppm)
        if args.news and train[news_cols[:1]].dropna().empty:
            raise ValueError(f"No training exposure to news in {stage}")
        assert (train.date + pd.Timedelta(days=30)).max() < pd.Timestamp(begin)
        stages[stage] = {"training": len(train), "evaluation": len(target),
                         "last_training_contract": str(train.date.max().date()),
                         "warmup_train_no_forecast": int(train.log_district_forecast.isna().sum()),
                         "evaluation_no_forecast": int(target.log_district_forecast.isna().sum())}
        errors = {}
        for name, features in specs.items():
            # Frozen architecture across periods, including the 2022 stress episode.
            estimate = predict_amount(train, target, features, y)
            errors[name] = (estimate / target.amount - 1).abs()
            metrics.append({"stage": stage, "features": name, **avm.scores(target.amount, estimate)})
        month = target.date.dt.to_period("M").astype(str)
        quarter = target.date.dt.to_period("Q").astype(str)
        pairs = list(zip(list(specs)[:-1], list(specs)[1:]))
        pairs.append(("basic", list(specs)[-1]))
        for before, after in pairs:
            common = {"stage": stage, "before": before, "after": after}
            paired.append({**common, "n": len(target), **paired_metrics(errors[before], errors[after], month)})
            reduction = 100 * (errors[before] - errors[after])
            for name, group in reduction.groupby(quarter):
                quarters.append({**common, "quarter": name, "n": len(group), "mape_reduction_pp": group.mean()})
        if args.news:
            # A separate exploratory fit adds the previous month's dictionary score to the full news input.
            estimate = predict_amount(train, target, specs["news"] + ["news_sent_lag1"], y)
            lex_error = (estimate / target.amount - 1).abs()
            exploratory.append({
                "stage": stage, "n": len(target), "news_mape_pct": 100*errors["news"].mean(),
                "news_plus_lex_mape_pct": 100*lex_error.mean(),
                **paired_metrics(errors["news"], lex_error, month),
                "positive_quarters": int(((errors["news"]-lex_error).groupby(quarter).mean() > 0).sum()),
                "quarters": quarter.nunique(),
            })
        print(f"{stage} n={len(target):,}; {list(specs)}", flush=True)
    for name, records in [("avm_scores",metrics),("avm_paired",paired),("avm_quarters",quarters)]:
        pd.DataFrame(records).to_csv(args.out/f"{name}.csv", index=False, encoding="utf-8-sig")
    if exploratory:
        pd.DataFrame(exploratory).to_csv(args.out/"avm_lexicon_sensitivity.csv", index=False, encoding="utf-8-sig")
    def sha(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    info = {"stages": stages, "specifications": specs, "boost_leaf_nodes": 15,
            "trade_sha256": sha(args.trades), "news_sha256": sha(args.news) if args.news else None,
            "district_forecasts_sha256": sha(HERE/"district_forecasts.csv"),
            "mortgage_sha256": sha(HERE/"mortgage.csv")}
    (args.out/"avm_run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
