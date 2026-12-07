"""Re-estimate the original RQ1 specification at alternative station cutoffs."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inference import in_scope, regress_cluster, trades

import numpy as np
import pandas as pd


def main():
    source = trades()
    geo = pd.read_csv(HERE / "trade_geo.csv.gz", usecols=["row_id","distance_m","complex_key"])
    if not np.array_equal(source.row_id, geo.row_id):
        raise ValueError("Row IDs are out of order")
    data = source.loc[in_scope(source) & source.cancelled.isna()].merge(
        geo, on="row_id", how="left", validate="one_to_one"
    )
    data["located"] = data.distance_m.notna()
    complete = data.year.between(1850, data.date.dt.year) & data.floor.notna()
    d = data.loc[data.located & complete].copy()
    if d.complex_key.isna().any():
        raise ValueError("All fitted observations must have a known cluster ID")
    estimates = []
    for label, cutoff, keep in (
        ("450m", 450, np.ones(len(d), dtype=bool)),
        ("500m", 500, np.ones(len(d), dtype=bool)),
        ("550m", 550, np.ones(len(d), dtype=bool)),
        ("500m_exclude_450_to_550", 500, d.distance_m.lt(450) | d.distance_m.gt(550)),
    ):
        subset = d.loc[keep]
        near = subset.distance_m.le(cutoff)
        result = regress_cluster(subset, near.astype(float), subset.complex_key)
        estimates.append(dict(specification=label, n=len(subset), near_n=int(near.sum()),
                              far_n=int((~near).sum()), excluded_band=len(d)-len(subset), **result))
    estimates = pd.DataFrame(estimates)
    baseline_file = HERE.parent / "analysis" / "rq1.json"
    if baseline_file.exists():
        ref = json.loads(baseline_file.read_text(encoding="utf-8"))
        middle = estimates.loc[estimates.specification.eq("500m")].iloc[0]
        assert middle.n == ref["matched"] and middle.clusters == ref["binary"]["clusters"]
        for name in ("log_coef","lo","hi","pct"):
            np.testing.assert_allclose(middle[name],ref["binary"][name],rtol=1e-7,atol=1e-8)
    estimates.to_csv(HERE/"sensitivity.csv",index=False,encoding="utf-8-sig")
    match_summary = (data.groupby("located").agg(
        n=("row_id","size"), median_ppm_manwon=("ppm","median"), median_area_m2=("area","median")
    ).reset_index())
    coverage = data.groupby("gu").located.agg(["sum","size","mean"]).rename(
        columns={"sum":"matched_n","size":"eligible_n","mean":"matched_rate"}
    ).sort_values(["matched_rate","eligible_n"],ascending=False).reset_index()
    payload = {"eligible_n":len(data),"located_n":int(data.located.sum()),
               "regression_n":len(d),"located_missing_controls_n":int((data.located & ~complete).sum()),
               "groups":match_summary.to_dict(orient="records"),
               "highest_coverage":coverage.head(3).to_dict(orient="records"),
               "lowest_coverage":coverage.tail(3).iloc[::-1].to_dict(orient="records"),
               "specifications":estimates.to_dict(orient="records")}
    coverage.to_csv(HERE/"district_coverage_eligible.csv",index=False,encoding="utf-8-sig")
    (HERE/"sensitivity.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),
                                         encoding="utf-8")
    print(json.dumps(payload,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
