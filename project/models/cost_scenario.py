"""Post-hoc illustration of the cost of referring trades for appraisal. All currency is 만원."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


FEE = 50.0
LOAN_FRACTION = .50
PD_SCENARIOS = [.005, .01, .02]
CANDIDATES = [("no_referrals", None), ("width_gt_50pct",.50), ("width_gt_40pct",.40),
              ("width_gt_30pct",.30), ("width_gt_20pct",.20), ("width_gt_10pct",.10), ("all_referrals",None)]


def referral_mask(width, name, threshold):
    if name == "no_referrals":
        return np.zeros(len(width), dtype=bool)
    if name == "all_referrals":
        return np.ones(len(width), dtype=bool)
    return width > threshold


def evaluate(data, split, scenario_pd, policy, threshold):
    # No current observed sale price, realized loss, or future cancellation enters the referral decision.
    width = (data.upper_amount.to_numpy()-data.lower_amount.to_numpy())/data.pred_amount.to_numpy()
    refer = referral_mask(width,policy,threshold)
    price = data.amount.to_numpy()
    predicted = data.pred_amount.to_numpy()
    positive_error = np.maximum(predicted - price, 0)
    loss = positive_error * LOAN_FRACTION * scenario_pd
    remaining_loss = loss[~refer].sum()
    referral_fee = FEE * refer.sum()
    total = referral_fee + remaining_loss
    adverse = predicted > price*1.10
    assert np.isfinite(width).all() and (width>=0).all()
    assert np.isclose(loss.sum()-loss[refer].sum(),remaining_loss)
    assert np.isclose(total, np.where(refer,FEE,loss).sum())
    if not np.any(refer):
        assert np.isclose(total,loss.sum())
    if np.all(refer):
        assert total == len(data)*FEE
    return {"split":split,"pd":scenario_pd,"policy":policy,"width_threshold":threshold,
            "n":len(data),"referral_n":int(refer.sum()),"referral_pct":refer.mean()*100,
            "over10_n":int(adverse.sum()),"over10_referred":int((adverse&refer).sum()),
            "remaining_proxy_loss_manwon":float(remaining_loss),"fee_manwon":float(referral_fee),
            "cost_manwon":float(total),"cost_per_1000_manwon":float(total*1000/len(data)),
            "saving_vs_no_referral_per_1000_manwon":float((loss.sum()-total)*1000/len(data))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    args=parser.parse_args()
    source=args.results/"predictions.csv.gz"
    x=pd.read_csv(source,usecols=["row_id","date","cancelled","split","amount","pred_amount","lower_amount","upper_amount","model","baseline_ppm"],
        parse_dates=["date","cancelled"],low_memory=False)
    selection=json.loads((args.results/"selection.json").read_text("utf-8"))
    cutoff=pd.Timestamp(selection["fixed_test_start"])
    assert x.model.nunique()==1 and x.model.iloc[0]==selection["selected"]
    assert x.row_id.is_unique and x[["amount","pred_amount","lower_amount","upper_amount","baseline_ppm"]].notna().all().all()
    val=x.loc[x.split.eq("validation") & (x.date+pd.Timedelta(days=30)<cutoff) & (x.cancelled.isna() | x.cancelled.ge(cutoff))]
    test=x.loc[x.split.eq("test") & x.cancelled.isna()]
    assert len(val)==next(m["n"] for m in selection["candidate_metrics"] if m["model"]==selection["selected"])
    reference=pd.read_csv(args.results/"comparison.csv")
    selected_test=reference.loc[reference.split.eq("test") & reference.model.eq(selection["selected"])]
    assert len(test)==selected_test.n.iloc[0]
    records=[]
    chosen={}
    for scenario_pd in PD_SCENARIOS:
        v=[evaluate(val,"validation",scenario_pd,policy,threshold) for policy,threshold in CANDIDATES]
        records.extend(v)
        # Ties resolve to fewer referrals and then original candidate order. No test rows participate.
        chosen[scenario_pd]=min(v,key=lambda a:(a["cost_manwon"],a["referral_n"]))["policy"]
    for scenario_pd in PD_SCENARIOS:
        for policy,threshold in CANDIDATES:
            records.append(evaluate(test,"test",scenario_pd,policy,threshold))
    table=pd.DataFrame(records)
    table["selected_for_this_pd_using_validation"]=[p==chosen[d] for p,d in zip(table.policy,table.pd)]
    table["policy_fixed_at_base_pd"] = table.policy.eq(chosen[.01])
    table.to_csv(args.results/"cost_scenario.csv",index=False,encoding="utf-8-sig")
    with source.open("rb") as fh:
        digest=hashlib.file_digest(fh,"sha256").hexdigest()
    selected=table.loc[table.selected_for_this_pd_using_validation].drop(columns="width_threshold")
    fixed=table.loc[(table.split=="test") & table.policy_fixed_at_base_pd].drop(columns="width_threshold")
    meta={"status":"POST_HOC_ILLUSTRATION","prediction_sha256":digest,"point_model":selection["selected"],
          "decision_information":"(upper_amount - lower_amount)/pred_amount; strict > threshold; no observed amount at decision",
          "selection_rule":"minimum validation cost; ties go to fewer referrals then fixed order",
          "split":"2025 contracts observable before 2026-01-01 (30-day reporting proxy and cancellation as known); 2026 Jan-Sep snapshot-uncancelled test",
          "fee_manwon":FEE,"loan_fraction":LOAN_FRACTION,"assumed_pd":PD_SCENARIOS,
          "expected_loss_without_review":"max(predicted_amount-transaction_amount,0) * loan_fraction * assumed_pd",
          "assumption":"referral perfectly eliminates modeled excess-value loss; observed sale price is used as a proxy for valuation",
          "post_hoc":"scenario specified after main test results had been viewed; only validation outcomes determined the policy",
          "results_per_pd":selected.to_dict(orient="records"),"fixed_base_pd_test_sensitivity":fixed.to_dict(orient="records")}
    (args.results/"cost_scenario.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),"utf-8")
    print(selected[["split","pd","policy","n","referral_n","referral_pct","cost_per_1000_manwon","saving_vs_no_referral_per_1000_manwon"]].to_string(index=False))


if __name__=="__main__":
    main()
