"""Rebuild each original RF with the original feature pipeline and verify every prediction."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "models"))
import run as original
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

FEATURE_LABELS = {
    "area": "전용면적", "floor": "층", "age": "건축연수", "gu": "자치구", "dong_key": "법정동",
    "history_n": "단지·면적대 거래 수", "complex_n": "단지 거래 수", "log_baseline": "비교거래 기준시세",
    "log_dong": "법정동 과거 시세", "log_gu": "자치구 과거 시세", "month_index": "계약월",
    "cluster": "단지 군집", "policy_rate_lag1": "전월 말 기준금리", "station_m": "최근접 역 거리",
    "geo_known": "역 거리 매칭 여부",
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def store_input(work, split, forest, xv, ref):
    # Use float32 for features, matching sklearn's internal tree input precision.
    with (work / f"{split}.bin").open("wb") as handle:
        handle.write(struct.pack("<5i", 463231, len(xv), xv.shape[1], len(ref), len(forest.estimators_)))
        xv.astype("<f4").tofile(handle)
        ref.astype("<f4").tofile(handle)
        for tree in forest.estimators_:
            t = tree.tree_
            handle.write(struct.pack("<i", t.node_count))
            t.children_left.astype("<i4").tofile(handle)
            t.children_right.astype("<i4").tofile(handle)
            t.feature.astype("<i4").tofile(handle)
            t.threshold.astype("<f8").tofile(handle)
            t.value[:, 0, 0].astype("<f8").tofile(handle)


def prepare(work):
    results = PROJECT / "models" / "results"
    source = PROJECT / "trades" / "trades.csv.gz"
    meta = json.loads((results / "run.json").read_text("utf-8"))
    assert digest(source) == meta["source_sha256"]
    window = meta["period"]
    df, _ = original.read_trades(source, window["start"], window["stop"])
    original.add_histories(df)
    extra = original.enrich(df, PROJECT / "macro" / "lagged.csv", PROJECT / "geo" / "trade_geo.csv.gz")
    columns = original.BASIC + original.HISTORY + extra
    selected = json.loads((results / "selection.json").read_text("utf-8"))
    assert selected["selected"] == "rf" and selected["expanded_features"] == columns
    assert set(columns) == set(FEATURE_LABELS)
    saved = pd.read_csv(results / "predictions.csv.gz", usecols=["row_id","source_row_id","split","rf","pred_ppm"])
    assert saved.row_id.is_unique and saved.source_row_id.is_unique
    evidence = {"source_prediction_sha256":digest(results/"predictions.csv.gz"),
                "model_code_sha256":digest(PROJECT/"models"/"run.py"),"input_sha256":digest(source),
                "features":columns,"feature_labels":FEATURE_LABELS,"splits":{}}
    work.mkdir(parents=True, exist_ok=True)
    for split in ("test","validation"):
        cutoff = pd.Timestamp(window[split])
        trainmask = original.asof_training(df,cutoff)
        evmask = df.date.ge(cutoff)
        if split == "validation":
            evmask &= df.date.lt(window["test"])
        df["cluster"] = original.clusters(df, trainmask)
        train, evaluation = df.loc[trainmask].copy(), df.loc[evmask].copy()
        for c in ["area","floor","age"]:
            fill = train[c].median()
            train[c] = train[c].fillna(0 if pd.isna(fill) else fill)
            evaluation[c] = evaluation[c].fillna(0 if pd.isna(fill) else fill)
        xf, xv = original.encode(train,evaluation,columns)
        model = RandomForestRegressor(n_estimators=64,max_depth=18,min_samples_leaf=7,max_samples=.7,
            max_features=.85,random_state=42,n_jobs=4).fit(xf,np.log(train.actual_ppm.to_numpy()))
        logp = model.predict(xv)
        aligned = saved.set_index("row_id").loc[evaluation.row_id]
        assert aligned.split.eq(split).all() and len(aligned)==int(saved.split.eq(split).sum())
        assert np.array_equal(aligned.source_row_id.to_numpy(), evaluation.source_row_id.to_numpy())
        logerr = max(np.abs(logp - np.log(aligned.rf.to_numpy())).max(),
                     np.abs(logp - np.log(aligned.pred_ppm.to_numpy())).max())
        if logerr > 1e-8:
            raise ValueError(f"{split} original RF reproduction failed: max log difference {logerr}")
        # Four distinct transactions per historical unit-price octile, sampled without replacement.
        # Keeping the first draw in each octile independent enables a nested eight-row sensitivity check.
        ids = np.argsort(train.actual_ppm.to_numpy(),kind="stable")
        rng = np.random.default_rng(42)
        groups = np.array_split(ids,8)
        first = [rng.choice(group) for group in groups]
        refs = np.concatenate([first]+[rng.choice(group[group!=i],3,replace=False) for i,group in zip(first,groups)])
        ref = xf[refs]
        reference_preds = model.predict(ref)
        evidence["splits"][split] = {"training_rows":len(train),"evaluated_rows":len(evaluation),
            "max_log_difference_vs_published_rf":float(logerr), "reference_source_rows":train.source_row_id.iloc[refs].tolist(),
            "reference_row_predictions_log":reference_preds.tolist(),"base_log_ppm":float(reference_preds.mean()),
            "tree_nodes":sum(t.tree_.node_count for t in model.estimators_)}
        ids = evaluation[["row_id","source_row_id"]].copy()
        ids["pred_log_ppm"] = logp
        ids.to_csv(work/f"{split}_keys.csv.gz",index=False)
        store_input(work,split,model,xv,ref)
        # These small independent checks are enumerated with the actual sklearn model, not the evaluator.
        test_indices = np.linspace(0,len(evaluation)-1,3,dtype=int)
        coalition_codes = np.arange(1 << len(columns),dtype=np.uint32)
        masks = (coalition_codes[:,None] & (1 << np.arange(len(columns)))) != 0
        exact = []
        from math import comb
        for i in test_indices:
            game = np.zeros(len(masks))
            for r in ref:
                game += model.predict(np.where(masks,xv[i],r)) / len(ref)
            values = []
            size = masks.sum(axis=1)
            for j in range(len(columns)):
                without = np.flatnonzero(~masks[:,j])
                w = np.array([1/(len(columns)*comb(len(columns)-1,int(k))) for k in range(len(columns))])
                values.append(float(w[size[without]] @ (game[without|(1<<j)]-game[without])))
            exact.append({"index":int(i),"row_id":int(evaluation.row_id.iloc[i]),"shap":values})
        (work/f"{split}_reference.json").write_text(json.dumps(exact),encoding="utf-8")
        (work/"reproduction.json").write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding="utf-8")
        print(f"{split}: {len(evaluation):,} predictions, max log difference {logerr:.3e}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=HERE/".work")
    with threadpool_limits(limits=4):
        prepare(parser.parse_args().work)
