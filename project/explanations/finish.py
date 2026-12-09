"""Validate the full feature matrix, then publish the top five contributors and remainder."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import HERE, digest


def finish(work, sensitivity, destination):
    metadata=json.loads((work/"reproduction.json").read_text("utf-8"))
    cols=metadata["features"]
    labels=metadata["feature_labels"]
    chunks=[]
    summaries=[]
    for split in ("validation","test"):
        evidence=metadata["splits"][split]
        data=pd.read_csv(work/f"{split}_keys.csv.gz")
        base=evidence["base_log_ppm"]
        phi=np.fromfile(work/f"{split}.phi",dtype="<f8").reshape(len(data),len(cols))
        if not np.isfinite(phi).all():
            raise ValueError(f"{split}: nonfinite attribution")
        check=json.loads((work/f"{split}_reference.json").read_text("utf-8"))
        errors=[]
        for rec in check:
            assert data.row_id.iloc[rec["index"]]==rec["row_id"]
            errors.append(float(np.max(np.abs(phi[rec["index"]]-np.array(rec["shap"])))))
        reconstruct=base+phi.sum(axis=1)
        full_error=np.max(np.abs(reconstruct-data.pred_log_ppm))
        order=np.argsort(-np.abs(phi),axis=1,kind="stable")
        five=order[:,:5]
        values=np.take_along_axis(phi,five,axis=1)
        remainder=np.take_along_axis(phi,order[:,5:],axis=1).sum(axis=1)
        top1=np.bincount(five[:,0],minlength=len(cols))
        top5=np.bincount(five.ravel(),minlength=len(cols))
        for i,feature in enumerate(cols):
            summaries.append({"split":split,"feature":feature,"label":labels[feature],"n":len(data),
                "top1_count":top1[i],"top5_count":top5[i],"top5_pct":100*top5[i]/len(data),
                "mean_abs_shap":np.abs(phi[:,i]).mean(),"mean_signed_shap":phi[:,i].mean()})
        evidence.update({"exhaustive_checked_rows":len(check),"coalitions_per_check":2**len(cols),
                         "max_abs_diff_from_independent_exhaustive_shap":max(errors),
                         "max_abs_full_prediction_reconstruction_log_error":float(full_error)})
        assert max(errors)<1e-9 and full_error<1e-9
        if sensitivity:
            eight=np.fromfile(sensitivity/f"{split}.phi",dtype="<f8").reshape(phi.shape)
            first_base=np.mean(evidence["reference_row_predictions_log"][:8])
            assert np.max(np.abs(first_base+eight.sum(axis=1)-data.pred_log_ppm))<1e-9
            alternative=np.argsort(-np.abs(eight),axis=1,kind="stable")[:,:5]
            match_per_row=(five[:,:,None]==alternative[:,None,:]).any(axis=2).sum(axis=1)
            evidence["reference_sensitivity_first_8_of_32"]={
                "same_top1_pct":float(100*np.mean(five[:,0]==alternative[:,0])),
                "mean_common_features_among_top5":float(match_per_row.mean()),
                "at_least_3_common_of_5_pct":float(100*(match_per_row>=3).mean())}
        data["split"]=split
        data["base_log_ppm"]=base
        for k in range(5):
            data[f"feature_{k+1}"]=np.asarray(cols)[five[:,k]]
            data[f"shap_{k+1}"]=values[:,k]
        data["other_shap_sum"]=remainder
        chunks.append(data)
    combined=pd.concat(chunks,ignore_index=True)
    assert combined.row_id.is_unique and combined.source_row_id.is_unique
    fields=["row_id","source_row_id","split","base_log_ppm","pred_log_ppm"]
    fields.extend(key for i in range(1,6) for key in [f"feature_{i}",f"shap_{i}"])
    fields.append("other_shap_sum")
    destination.mkdir(parents=True,exist_ok=True)
    output=destination/"trade_shap_top5.csv.gz"
    combined[fields].to_csv(output,index=False,float_format="%.12g",compression={"method":"gzip","mtime":0,"compresslevel":7})
    back=pd.read_csv(output)
    assert np.array_equal(combined.row_id,back.row_id)
    contributions=back[[f"shap_{i}" for i in range(1,6)]].to_numpy()
    assert np.all(np.diff(np.abs(contributions),axis=1)<=1e-11)
    export_error=np.max(np.abs(back.base_log_ppm+contributions.sum(axis=1)+back.other_shap_sum-back.pred_log_ppm))
    assert export_error<1e-9
    pd.DataFrame(summaries).sort_values(["split","mean_abs_shap"],ascending=[True,False]).to_csv(
        destination/"feature_summary.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
    metadata.update({"method":"exact interventional Shapley under a finite uniform background of 32 training observations",
                     "output_rows":len(back),"output_sha256":digest(output),"output_units":"log(transaction amount in 10,000 KRW per square metre)",
                     "max_abs_reconstruction_log_error_after_gzip_roundtrip":float(export_error),"status":"PASS"})
    (destination/"explanation_audit.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"{len(back):,} unique rows. Export round-trip max log error {export_error:.3e}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=HERE/".work")
    parser.add_argument("--sensitivity",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    finish(args.work,args.sensitivity,args.out)
