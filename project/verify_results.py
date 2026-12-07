"""Reconcile the public scorecard with the district tables and cancellation counts."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def read_csv(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(check, message):
    if not check:
        raise ValueError(message)


def main():
    models = read_csv("models/results/comparison.csv")
    selected = read_json("models/results/selection.json")["selected"]
    segments = read_csv("models/results/segments.csv")
    checks = read_json("analysis/rq2.json")
    precision = read_json("analysis/overvaluation_threshold.json")
    coverage = read_csv("analysis/rq1_coverage.csv")
    subway = read_json("analysis/rq1.json")

    for period in ["validation", "test"]:
        total = next(r for r in models if r["split"] == period and r["model"] == selected)
        districts = [r for r in segments if r["split"] == period and r["dimension"] == "gu"]
        require(len({r["segment"] for r in districts}) == len(districts) == 25,
                f"{period}: expected 25 distinct districts")
        n = sum(int(r["n"]) for r in districts)
        require(n == int(total["n"]), f"{period}: district counts disagree with model denominator")
        for metric in ["mape_pct", "hit10_pct", "mae_eok", "over10_pct"]:
            pooled = sum(float(r[metric]) * int(r["n"]) for r in districts) / n
            require(math.isclose(pooled, float(total[metric]), abs_tol=1e-8),
                    f"{period}: {metric} disagrees with district totals")

    test = {r["model"]: r for r in models if r["split"] == "test"}
    require(precision["baseline_exported_ten_digit_unit_prices"] == checks["over_baseline"],
            "Exported-unit-price baseline count differs from RQ2")
    for expected, method in [(checks["over_final"], selected),
                             (precision["baseline_original_scorecard_float"], "baseline")]:
        total = test[method]
        require(int(total["n"]) == checks["price_n"], "Price assessment denominators disagree")
        require(round(float(total["over10_pct"]) * checks["price_n"] / 100) == expected,
                f"{method}: original scorecard overprediction counts disagree")
    require(checks["top_n"] == math.ceil(checks["n"] * 0.05), "Top 5% denominator differs")
    require(math.isclose(checks["top_c"] / checks["top_n"], checks["precision"]),
            "Observed cancellation precision differs")
    require(math.isclose(checks["cancelled"] / checks["n"], checks["prevalence"]),
            "Overall cancellation prevalence differs")
    require(sum(int(r["sum"]) for r in coverage) == subway["matched"], "Coordinate match total differs")
    print(f"Verified 25 districts across both periods, {checks['price_n']:,} price outcomes, "
          f"{checks['n']:,} cancellation outcomes and {subway['matched']:,} coordinate matches.")


if __name__ == "__main__":
    main()
