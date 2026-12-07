"""Audit trades at the strict +10% threshold without changing the frozen scorecard."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run import add_histories, read_trades

TARGET = Fraction(11, 10)
LOWER = Fraction(9, 10)
NEAR = 1e-7


def reference_rows(history, row):
    if row.known_complex:
        matches = history.loc[history.known_complex & history.complex_key.eq(row.complex_key)
                              & history.area_band.eq(row.area_band)]
        if not matches.empty:
            return matches
    for field in ["dong_key", "gu"]:
        matches = history.loc[history[field].eq(row[field])]
        if row[field] and not matches.empty:
            return matches
    return history


def audit(trades, results):
    period = json.loads((results/"run.json").read_text("utf-8"))["period"]
    d, _ = read_trades(trades, period["start"], period["stop"])
    add_histories(d)
    d = d.set_index("row_id")
    values = pd.read_csv(trades, dtype=str, usecols=["area", "amount"], keep_default_na=False)
    preds = pd.read_csv(results/"predictions.csv.gz", low_memory=False).set_index("row_id")
    selected_before = pd.Timestamp(period["test"])
    pdate = pd.to_datetime(preds.date)
    cancelled = pd.to_datetime(preds.cancelled)
    splits = {
        "test": preds.split.eq("test") & cancelled.isna(),
        "validation": preds.split.eq("validation") & cancelled.isna(),
        "validation_asof_selection": preds.split.eq("validation")
            & (cancelled.isna() | cancelled.ge(selected_before))
            & (pdate + pd.Timedelta(days=30)).lt(selected_before),
    }
    include = np.logical_or.reduce(list(splits.values()))
    original = d.loc[preds.index[include]]
    original_price = original.baseline_ppm * original.area
    ratio_float = original_price / original.amount
    near_upper = (ratio_float - float(TARGET)).abs().lt(NEAR)
    near_lower = (ratio_float - float(LOWER)).abs().lt(NEAR)
    hit_float = ((original_price-original.amount).abs() / original.amount).le(.1)
    over_float = original_price.gt(original.amount*1.1)
    hit_corrected = hit_float.copy()
    over_corrected = over_float.copy()
    upper_ties = pd.Series(False, index=original.index)
    lower_ties = upper_ties.copy()
    expires = d.date + pd.DateOffset(months=6)
    for rid, row in original.loc[near_upper | near_lower].iterrows():
        available = (d.date + pd.Timedelta(days=30) < row.date) & expires.ge(row.date)
        available &= d.cancelled.isna() | d.cancelled.ge(row.date)
        ref = reference_rows(d.loc[available], row)
        source = values.loc[ref.index]
        mean_ppm = sum((Fraction(i.amount) / Fraction(i.area) for i in source.itertuples()),
                       start=Fraction(0)) / len(source)
        target = values.loc[rid]
        ratio = mean_ppm * Fraction(target.area) / Fraction(target.amount)
        hit_corrected.at[rid] = LOWER <= ratio <= TARGET
        over_corrected.at[rid] = ratio > TARGET
        upper_ties.at[rid] = ratio == TARGET
        lower_ties.at[rid] = ratio == LOWER
    compare = pd.read_csv(results/"comparison.csv")
    choice = json.loads((results/"selection.json").read_text("utf-8"))
    populations = {}
    for name, mask in splits.items():
        rows = preds.loc[mask]
        ids = rows.index
        model_fraction = rows.pred_ppm / rows.actual_ppm
        stats = {
            "n": len(rows),
            "baseline_original_float_over_n": int(over_float.loc[ids].sum()),
            "baseline_exported_unit_over_n": int(rows.baseline_ppm.gt(1.1 * rows.actual_ppm).sum()),
            "baseline_fraction_over_n": int(over_corrected.loc[ids].sum()),
            "baseline_original_float_hit_n": int(hit_float.loc[ids].sum()),
            "baseline_exported_total_price_hit_n": int(((rows.baseline_ppm * rows.area - rows.amount).abs() / rows.amount).le(.1).sum()),
            "baseline_fraction_hit_n": int(hit_corrected.loc[ids].sum()),
            "lower_rows_rechecked": int(near_lower.loc[ids].sum()),
            "upper_rows_rechecked": int(near_upper.loc[ids].sum()),
            "exact_lower_ties": int(lower_ties.loc[ids].sum()),
            "exact_upper_ties": int(upper_ties.loc[ids].sum()),
            "selected_model_over_n": int(rows.pred_ppm.gt(1.1 * rows.actual_ppm).sum()),
            "selected_model_hit_n": int(((rows.pred_ppm * rows.area - rows.amount).abs()/rows.amount).le(.1).sum()),
            "selected_model_near_upper": int((model_fraction-1.1).abs().lt(NEAR).sum()),
            "selected_model_near_lower": int((model_fraction-.9).abs().lt(NEAR).sum()),
        }
        if name == "validation_asof_selection":
            published = next(x for x in choice["candidate_metrics"] if x["model"] == "baseline")
        else:
            published = compare.loc[compare.split.eq(name) & compare.model.eq("baseline")].iloc[0]
        assert stats["n"] == published["n"]
        for pct, count in [("over10_pct", "baseline_original_float_over_n"), ("hit10_pct", "baseline_original_float_hit_n")]:
            assert np.isclose(published[pct] * stats["n"] / 100, stats[count])
        populations[name] = stats
    test = populations["test"]
    result = {
        "test_n": test["n"], "cutoff_ratio": str(TARGET),
        "baseline_original_scorecard_float": test["baseline_original_float_over_n"],
        "baseline_exported_ten_digit_unit_prices": test["baseline_exported_unit_over_n"],
        "baseline_fraction_recheck": test["baseline_fraction_over_n"], "ratio_window": NEAR,
        "baseline_rows_in_window": test["upper_rows_rechecked"],
        "exact_ties_among_rechecked_rows": test["exact_upper_ties"],
        "selected_model_exported_unit_prices": test["selected_model_over_n"],
        "selected_model_rows_in_window": test["selected_model_near_upper"],
        "populations": populations,
        "source_sha256": hashlib.sha256(trades.read_bytes()).hexdigest(),
        "note": "Exact price and area fractions were evaluated for baseline trades within the ratio window. Outside the window the full-precision indicator was retained.",
    }
    return result


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", type=Path, default=project/"trades/trades.csv.gz")
    parser.add_argument("--results", type=Path, default=project/"models/results")
    parser.add_argument("--out", type=Path, default=project/"analysis/overvaluation_threshold.json")
    args = parser.parse_args()
    result = audit(args.trades, args.results)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result))
