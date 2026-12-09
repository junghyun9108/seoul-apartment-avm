"""Build the offline Korean report from model summaries and transaction-level SHAP results."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median
from data_tables import render_data_tables
from initial_view import initial_view

HERE = Path(__file__).resolve().parent


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metrics(row):
    return {key: round(float(row[key]), 6) for key in
            ["mape_pct", "hit10_pct", "over10_pct", "mae_eok"]} | {"n": int(row["n"])}


def extract(project, audit_path=None):
    a, m = project / "analysis", project / "models/results"
    periods = ("test", "validation")
    data = {"comparison": {s:{} for s in (*periods, "selection")},
            "district":{s:{} for s in periods},"history": {s:{} for s in periods}}
    for row in read_table(m / "comparison.csv"):
        data["comparison"][row["split"]][row["model"]] = metrics(row)
    selection = read_json(m / "selection.json")
    data["selected"] = selection["selected"]
    for row in selection["candidate_metrics"]:
        data["comparison"]["selection"][row["model"]] = metrics(row)
    for row in read_table(m / "segments.csv"):
        if row["dimension"] == "gu" or row["dimension"] == "all":
            data["district"][row["split"]][row["segment"]] = metrics(row)
        if row["dimension"] == "baseline_level":
            data["history"][row["split"]][row["segment"]] = metrics(row)
    for row in read_table(m / "intervals.csv"):
        if row["dimension"] in ("gu","all"):
            detail = data["district"][row["split"]][row["segment"]]
            assert detail["n"] == int(row["n"])
            detail.update(coverage_pct=round(float(row["coverage_pct"]),6),
                          median_width_pct=round(float(row["median_width_pct"]),6))
    data["monthly"] = [dict(month=r["month"], n=int(r["n"]), ppm=round(float(r["med_ppm"]),3))
                       for r in read_table(a / "monthly.csv")]
    eda, rq1, rq2 = (read_json(a / f"{n}.json") for n in ["eda", "rq1","rq2"])
    data["counts"] = {k:eda[k] for k in ["raw","in_scope","uncancelled","gu"]}
    data["rq1"] = {k:rq1[k] for k in ["eligible","matched","near","far"]}
    data["sensitivity"] = {
        r["specification"]:{key:round(float(r[key]),6) for key in ["pct","lo","hi"]} | {"n":int(r["n"])}
        for r in read_table(project / "geo/sensitivity.csv")}
    data["rq2"] = {k:rq2[k] for k in ["n","cancelled","top_n","top_c","price_n","over_final",
                                      "cancel_comparison","direct_comparison"]}
    # Resolve exact +/-10% ties from the audit bound to the same input.
    audit = read_json(audit_path or a/"overvaluation_threshold.json")
    if audit["source_sha256"] != read_json(m/"run.json")["source_sha256"]:
        raise ValueError("The model and boundary audit were computed on different snapshots.")
    adjusted = {}
    for period, key in [("test","test"),("validation","validation"),("selection","validation_asof_selection")]:
        baseline = data["comparison"][period]["baseline"]
        rec = audit["populations"][key]
        if rec["n"] != baseline["n"]:
            raise ValueError(f"Incorrect denominator for {period}")
        if round(baseline["n"]*baseline["over10_pct"]/100) != rec["baseline_original_float_over_n"]:
            raise ValueError(f"Original baseline and audit differ for {period}")
        corrected = {k:rec[k] for k in ["n","baseline_original_float_over_n","baseline_original_float_hit_n",
                   "baseline_fraction_hit_n","baseline_fraction_over_n","exact_upper_ties","exact_lower_ties",
                   "baseline_exported_unit_over_n","selected_model_over_n"]}
        adjusted[period]=corrected
        baseline["over10_pct"] = round(100*rec["baseline_fraction_over_n"]/rec["n"],6)
        baseline["hit10_pct"] = round(100*rec["baseline_fraction_hit_n"]/rec["n"],6)
    data["boundaryAudit"]={"trades_sha256":audit["source_sha256"],"populations":adjusted}
    data["rq3"] = {row["segment"]:round(float(row["delta_pp"]),6) for row in read_table(m / "rq3.csv")
                   if row["split"]=="validation" and row["dimension"]=="quarter"}
    # Only group summaries leave this process. Every rank group contains 10 cases.
    if not (a/"review50_checked.csv").is_file():
        data["review"] = read_json(a/"review50_summary.json")["rank_groups"]
        return data
    review = sorted(read_table(a/"review50_checked.csv"),key=lambda x:(-float(x["residual_rate"]),int(x["row_id"])))
    assert len(review)==50 and len({r["row_id"] for r in review})==50
    def summarize(group):
        return dict(n=len(group), median_residual=round(100*median(float(g["residual_rate"]) for g in group),4),
                    median_actual=round(median(float(g["amount"]) for g in group)/10000,4),
                    median_prediction=round(median(float(g["pred_amount"]) for g in group)/10000,4),
                    no_history=sum(int(g["comparable_n"])==0 for g in group),
                    above_interval=sum(float(g["amount"])>float(g["upper_amount"]) for g in group))
    data["review"] = {"all":summarize(review),
                      **{str(i//10):summarize(review[i:i+10]) for i in range(0,50,10)}}
    return data


def check(data):
    for split in ("test","validation"):
        district=data["district"][split]
        assert len(district)==26 and sum(row["n"] for g,row in district.items() if g!="all")==district["all"]["n"]
        assert all(r["n"]==district["all"]["n"] for r in data["comparison"][split].values())
    assert data["selected"]=="rf" and len(data["monthly"])==81
    assert all(data["review"][str(i)]["n"]==10 for i in range(5))
    assert data["rq2"]["price_n"]==data["district"]["test"]["all"]["n"]
    for p,audit in data["boundaryAudit"]["populations"].items():
        baseline=data["comparison"][p]["baseline"]
        assert abs(baseline["over10_pct"]-100*audit["baseline_fraction_over_n"]/audit["n"])<.000001
        assert abs(baseline["hit10_pct"]-100*audit["baseline_fraction_hit_n"]/audit["n"])<.000001


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,help="Full research project, required only to recalculate aggregates")
    p.add_argument("--audit",type=Path,help="Optional boundary audit path when extracting from a separate full project")
    p.add_argument("--snapshot",type=Path,default=HERE/"snapshot.json")
    p.add_argument("--output",type=Path,default=HERE/"index.html")
    args=p.parse_args()
    data=extract(args.project,args.audit) if args.project else read_json(args.snapshot)
    check(data)
    if args.project:
        args.snapshot.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    template=(HERE/"template.html").read_text(encoding="utf-8")
    assert template.count("__REVIEWED_DATA__")==1
    from extension import market_explorer, result_sections, trade_explorer
    result_project = args.project or HERE.parent / "project"
    fields = initial_view(data)
    fields["extension-results"] = result_sections()
    fields["market-explorer"] = market_explorer(result_project)
    fields["trade-explorer"] = trade_explorer(result_project)
    fields["data-tables"] = render_data_tables(data)
    markup = re.sub(r"\{\{([a-z][a-z0-9-]*)\}\}", lambda match: fields[match[1]], template)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(markup.replace("__REVIEWED_DATA__",payload),encoding="utf-8",newline="\n")
    print(f"{args.output.name} · {args.output.stat().st_size:,} bytes")


if __name__=="__main__":
    main()
