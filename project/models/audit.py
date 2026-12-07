"""Audit published predictions and compare 32 real history values to direct enumeration."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run import add_histories, read_trades, scores, write_json


def check(trades, results):
    record = json.loads((results/"run.json").read_text("utf-8"))
    period = record["period"]
    df,_ = read_trades(trades,period["start"],period["stop"])
    pred = pd.read_csv(results/"predictions.csv.gz", keep_default_na=False, low_memory=False)
    add_histories(df)
    p = pred.set_index("row_id")
    d = df.set_index("row_id")
    assert p.index.is_unique
    assert set(p.index) == set(d.loc[d.date.ge(period["validation"])].index)
    assert (d.loc[p.index,"source_row_id"].astype(str).to_numpy() == p.source_row_id.astype(str).to_numpy()).all()
    assert (p.upper_ppm >= p.lower_ppm).all() and (p.lower_ppm > 0).all()
    assert np.allclose(p.residual_rate, p.actual_ppm/p.pred_ppm-1, atol=2e-8)
    assert np.allclose(p.pred_amount, p.pred_ppm*p.area, rtol=2e-8)
    assert np.allclose(p.lower_amount, p.lower_ppm*p.area, rtol=2e-8)
    assert np.allclose(p.upper_amount, p.upper_ppm*p.area, rtol=2e-8)
    assigned_until = d.date + pd.DateOffset(months=6)
    max_diff = 0.
    rng = np.random.default_rng(42)
    sample = rng.choice(p.index, min(32,len(p)), replace=False)
    for rid in sample:
        row=d.loc[rid]
        available = ((d.date + pd.Timedelta(days=30) < row.date) & (assigned_until >= row.date)
            & (d.cancelled.isna() | (d.cancelled >= row.date)))
        g=d.loc[available]
        cx=g.loc[g.known_complex & (g.complex_key==row.complex_key) & (g.area_band==row.area_band)] if row.known_complex else g.iloc[:0]
        assert len(cx)==p.at[rid,"history_n"], rid
        dn=g.loc[g.dong_key.eq(row.dong_key)] if row.dong else g.iloc[:0]
        for key,reference in [("complex_area",cx),("dong",dn),("gu",g.loc[g.gu.eq(row.gu)]),("seoul",g)]:
            if len(reference):
                direct=reference.actual_ppm.mean()
                assert p.at[rid,"baseline_level"]==key
                assert np.isclose(p.at[rid,"baseline_ppm"],direct,rtol=1e-8), rid
                max_diff=max(max_diff,abs(p.at[rid,"baseline_ppm"]-direct))
                break
    stats=pd.read_csv(results/"comparison.csv")
    boundary_counts={}
    for row in stats.itertuples():
        g=p.loc[(p.split==row.split)&(p.cancelled=="")]
        yhat=g.baseline_ppm if row.model=="baseline" else g[row.model]
        x=scores(g.amount,yhat*g.area)
        assert x["n"]==row.n
        assert np.isclose(x["mape_pct"],row.mape_pct,atol=2e-7)
        # The baseline often lands at exactly 10%. Check its original precision from the raw history,
        # while also quantifying how many hit decisions change after the CSV precision conversion.
        if row.model=="baseline":
            direct_ppm=d.loc[g.index,"baseline_ppm"]
            assert np.allclose(yhat,direct_ppm,rtol=1e-8)
            full=scores(g.amount,direct_ppm*g.area)
            assert np.isclose(full["hit10_pct"],row.hit10_pct,rtol=0,atol=1e-8)
            boundary_counts[row.split]=int(round((x["hit10_pct"]-full["hit10_pct"])*row.n/100))
        else:
            assert np.isclose(x["hit10_pct"],row.hit10_pct,rtol=0,atol=1e-8)
    audit={"predictions":len(pred),"unique_source_rows":p.source_row_id.nunique(),"reference_rows_checked":len(sample),
        "max_abs_unit_price_difference_from_direct_enumeration":max_diff,"comparison_rows_recomputed":len(stats),
        "baseline_csv_minus_unrounded_hit_count":boundary_counts,"all_unrounded_baseline_and_exported_model_hit_rates_verified":True,"result":"PASS"}
    write_json(results/"audit.json",audit)
    print(json.dumps(audit))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trades",type=Path)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    args=parser.parse_args()
    check(args.trades,args.results)
