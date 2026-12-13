"""Time-ordered Seoul apartment price evaluation. Run with --help for options."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "4"

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score, r2_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


FIELDS = ["date", "gu", "dong", "name", "lot", "area", "floor", "year", "amount", "cancelled", "deal_type"]
BASIC = ["area", "floor", "age", "gu", "dong_key"]
HISTORY = ["history_n", "complex_n", "log_baseline", "log_dong", "log_gu", "month_index", "cluster"]
NAMES = ["baseline", "hedonic", "rf", "boost_basic", "boost_expanded", "lightgbm", "xgboost"]
GBM = ["lightgbm", "xgboost"]


def gbm_grid(library):
    """Eight configurations per library: learning rate x rounds x tree complexity."""
    complexity = {"lightgbm": [{"num_leaves": 31}, {"num_leaves": 127}],
                  "xgboost": [{"max_depth": 6}, {"max_depth": 10}]}[library]
    leaf_floor = {"lightgbm": {"min_child_samples": 25}, "xgboost": {"min_child_weight": 25}}[library]
    return [{"learning_rate": lr, "n_estimators": n, **c, **leaf_floor}
            for lr in (0.05, 0.1) for n in (300, 600) for c in complexity]


def make_gbm(library, params):
    if library == "lightgbm":
        return lgb.LGBMRegressor(objective="regression", random_state=42, n_jobs=8,
                                 deterministic=True, force_row_wise=True, verbose=-1, **params)
    return xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=8, **params)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_trades(path, start, stop):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    absent = set(FIELDS) - set(raw)
    if absent:
        raise ValueError(f"Missing input columns {absent}")
    df = raw[FIELDS].copy()
    df["row_id"] = np.arange(len(df))
    df["source_row_id"] = raw["row_id"] if "row_id" in raw else df["row_id"].astype(str)
    for c in ["gu", "dong", "name", "lot", "deal_type"]:
        df[c] = df[c].fillna("").str.strip()
    for c in ["area", "floor", "year", "amount"]:
        df[c] = pd.to_numeric(df[c].str.replace(",", "", regex=False), errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    filled = df["cancelled"].str.strip().ne("")
    df["cancelled"] = pd.to_datetime(df["cancelled"], errors="coerce")
    if (filled & df["cancelled"].isna()).any():
        raise ValueError("Unparseable nonempty cancellation field: check source mapping")
    criteria = [
        ("missing_price_date_or_location", df[["area", "amount", "date"]].isna().any(axis=1) | df["gu"].eq("")),
        ("outside_period", ~df["date"].between(start, stop)),
        ("area_below_20sqm", df["area"] < 20),
        ("amount_below_5000_manwon", df["amount"] < 5000),
    ]
    keep = pd.Series(True, index=df.index)
    counts = {"input": len(df)}
    for reason, excluded in criteria:
        counts[reason] = int((keep & excluded).sum())
        keep &= ~excluded
    df = df.loc[keep].sort_values(["date", "row_id"]).reset_index(drop=True)
    counts["eligible"] = len(df)
    if not len(df):
        raise ValueError("No eligible transactions")
    df["actual_ppm"] = df["amount"] / df["area"]
    df["dong_key"] = df["gu"] + "|" + df["dong"]
    df["complex_key"] = df["dong_key"] + "|" + df["lot"] + "|" + df["name"]
    df["known_complex"] = df["dong"].ne("") & (df["name"].ne("") | df["lot"].ne(""))
    df["area_band"] = np.select([df["area"] <= 60, df["area"] <= 85], ["S", "M"], default="L")
    df["age"] = (df.date.dt.year - df.year).where(df.year.between(1900, df.date.dt.year))
    df["month_index"] = df.date.dt.year * 12 + df.date.dt.month - 2020 * 12
    return df, counts


def group_history(df, keys, usable, start_day, end_day):
    """A sale contributes from presumed publication until expiry or known cancellation."""
    codes = pd.factorize(pd.MultiIndex.from_frame(df[keys]), sort=False)[0] if keys else np.zeros(len(df), dtype=int)
    days = df.date.to_numpy(dtype="datetime64[D]").astype("int64")
    valid = usable & (start_day < end_day)
    stride = 100000
    if not (days.min() > 0 and max(end_day.max(), days.max()) < stride):
        raise ValueError("Unsupported date range in event keys")
    starts = codes[valid] * stride + start_day[valid]
    ends = codes[valid] * stride + end_day[valid]
    event = np.concatenate([starts, ends])
    order = np.argsort(event, kind="stable")
    query = codes * stride + days
    offsets = np.searchsorted(event[order], query, side="right")
    ones = np.ones(len(starts), dtype=np.int64)
    event_counts = np.concatenate([ones, -ones])[order]
    ppm = df.actual_ppm.to_numpy()[valid]
    values = np.concatenate([ppm, -ppm])[order]
    counts = np.r_[0, np.cumsum(event_counts)][offsets]
    sums = np.r_[0.0, np.cumsum(values)][offsets]
    means = np.divide(sums, counts, out=np.full(len(df), np.nan), where=counts > 0)
    return counts, means


def add_histories(df):
    days = df.date.to_numpy(dtype="datetime64[D]").astype("int64")
    first = days + 31
    expiry = ((df.date + pd.DateOffset(months=6)) + pd.Timedelta(days=1)).to_numpy(dtype="datetime64[D]").astype("int64")
    cancel = df.cancelled.to_numpy(dtype="datetime64[D]").astype("int64")
    end = np.where(df.cancelled.notna(), np.minimum(expiry, cancel + 1), expiry)
    all_rows = np.ones(len(df), dtype=bool)
    definitions = [
        ("cm", ["complex_key", "area_band"], df.known_complex.to_numpy()),
        ("cx", ["complex_key"], df.known_complex.to_numpy()),
        ("dn", ["dong_key"], df.dong.ne("").to_numpy()),
        ("gu", ["gu"], all_rows), ("city", [], all_rows),
    ]
    for label, keys, usable in definitions:
        n, mean = group_history(df, keys, usable, first, end)
        df[label + "_n"] = n
        df[label + "_mean"] = mean
    df["history_n"] = df.cm_n
    df["complex_n"] = df.cx_n
    cols = ["cm_mean", "dn_mean", "gu_mean", "city_mean"]
    df["baseline_ppm"] = df[cols].bfill(axis=1).iloc[:, 0]
    df["baseline_level"] = np.select([df[c].notna() for c in cols], ["complex_area", "dong", "gu", "seoul"], default="unavailable")
    df["log_baseline"] = np.log(df.baseline_ppm)
    df["log_dong"] = np.log(df.dn_mean.fillna(df.gu_mean).fillna(df.city_mean))
    df["log_gu"] = np.log(df.gu_mean.fillna(df.city_mean))


def enrich(df, macro_file, geo_file):
    extra = []
    if macro_file:
        rates = pd.read_csv(macro_file).set_index("month").policy_rate_lag1
        df["policy_rate_lag1"] = df.date.dt.strftime("%Y-%m").map(rates)
        if df.policy_rate_lag1.isna().any():
            raise ValueError("Date coverage gap in lagged policy rates")
        extra.append("policy_rate_lag1")
    if geo_file:
        geo = pd.read_csv(geo_file, low_memory=False)
        join = "source_row_id" if "source_row_id" in geo else "row_id"
        source = df.source_row_id if join == "source_row_id" or geo[join].dtype == object else df.row_id
        idx = geo.set_index(join)
        if not idx.index.is_unique:
            raise ValueError("Multiple geographic records for single transaction")
        df["station_m"] = source.map(idx["distance_m"])
        df["geo_known"] = df.station_m.notna().astype(int)
        if not df.geo_known.sum():
            raise ValueError("No transaction joins to station coordinates")
        extra.extend(["station_m", "geo_known"])
        if "households" in idx:
            df["households"] = source.map(idx.households)
    return extra


def asof_training(df, cutoff):
    cutoff = pd.Timestamp(cutoff)
    return (df.date + pd.Timedelta(days=30) < cutoff) & (df.cancelled.isna() | (df.cancelled >= cutoff))


def cluster_features(df):
    return pd.DataFrame({
        "building_age": df.age.fillna(-1),
        "prior_complex_count_log1p": np.log1p(df.complex_n),
        "prior_local_unit_price_log": df.log_dong,
    }, index=df.index)


def clusters(df, fitmask, out=None):
    x = cluster_features(df)
    ix = df.loc[fitmask & df.known_complex].drop_duplicates("complex_key", keep="last").index
    if len(ix) < 10:
        return np.zeros(len(df), dtype=int)
    med = x.loc[ix].median().fillna(0)
    scaler = StandardScaler().fit(x.loc[ix].fillna(med))
    z = scaler.transform(x.loc[ix].fillna(med))
    rng = np.random.default_rng(42)
    sample = rng.choice(len(z), min(1500, len(z)), replace=False)
    scores = {}
    fitted = {}
    for k in range(3, min(8, len(ix) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=3, random_state=42).fit(z)
        labels = km.labels_[sample]
        if 1 < len(np.unique(labels)) < len(sample):
            scores[k] = float(silhouette_score(z[sample], labels))
            fitted[k] = km
    if not scores:
        return np.zeros(len(df), dtype=int)
    best = max(scores, key=scores.get)
    km = fitted[best]
    labels = km.predict(scaler.transform(x.fillna(med)))
    if out:
        profile = df.loc[ix, ["complex_key","gu","dong","name","age","complex_n","dn_mean"]].copy()
        profile["cluster"] = km.labels_
        profile[["pc1","pc2"]] = PCA(2).fit_transform(z)
        profile.to_csv(out / "cluster_coordinates.csv", index=False, encoding="utf-8-sig")
        profile.groupby("cluster").agg(complexes=("complex_key","size"), mean_age=("age","mean"), mean_history_n=("complex_n","mean"), mean_dong_ppm=("dn_mean","mean")).to_csv(out / "cluster_profiles.csv", encoding="utf-8-sig")
        aris = [adjusted_rand_score(km.labels_, KMeans(n_clusters=best, n_init=3, random_state=seed).fit_predict(z)) for seed in range(10)]
        write_json(out / "cluster_diagnostics.json", {"selected_k":best, "silhouette":scores, "min_ari":float(min(aris)), "median_ari":float(np.median(aris)), "n":len(ix)})
    return labels


def encode(train, frame, cols):
    """Frozen category vocabulary and imputation for trees; unknown positions are ordinal sentinels."""
    a, b = {}, {}
    for col in cols:
        if col in ("gu", "dong_key"):
            levels = pd.Index(sorted(train[col].unique()))
            a[col] = levels.get_indexer(train[col])
            b[col] = levels.get_indexer(frame[col])
        else:
            fill = train[col].median()
            if pd.isna(fill):
                fill = -1.0
            a[col] = train[col].fillna(fill)
            b[col] = frame[col].fillna(fill)
    return pd.DataFrame(a).to_numpy(dtype=float), pd.DataFrame(b).to_numpy(dtype=float)


def boost(leaves=15, q=None):
    return HistGradientBoostingRegressor(loss="squared_error" if q is None else "quantile", quantile=q,
        max_iter=110, max_leaf_nodes=leaves, learning_rate=.09, min_samples_leaf=25,
        l2_regularization=.3, early_stopping=False, random_state=42)


def scores(actual, pred):
    y, p = np.asarray(actual, float), np.asarray(pred, float)
    ok = np.isfinite(y) & np.isfinite(p) & (y>0)
    if not ok.any():
        return {"n":0}
    y, p = y[ok], p[ok]
    ape = np.abs(y-p)/y
    return {"n":len(y),"mape_pct":float(np.mean(ape)*100), "hit10_pct":float(np.mean(ape<=.1)*100),
        "mae_eok":float(np.mean(np.abs(y-p))/10000),"r2_total_price":float(r2_score(y,p)) if len(y)>1 else None,
        "over10_pct":float(np.mean(p>y*1.1)*100)}


def fit_stage(df, fitmask, evaluate, leaves, extra, gbm_params, out=None, chosen=None, validation_out=None, test_start=None):
    local = df.copy()
    local["cluster"] = clusters(df, fitmask, out)
    train, target = local.loc[fitmask], local.loc[evaluate].copy()
    if len(train)<100 or len(target)==0:
        raise ValueError(f"Insufficient training/target rows {len(train)} / {len(target)}")
    y = np.log(train.actual_ppm.to_numpy())
    target["baseline"] = target.baseline_ppm
    cols = BASIC[:]
    num = ["area","floor","age"]
    ct = ColumnTransformer([("categorical",OneHotEncoder(handle_unknown="ignore", drop="first"),["dong_key"]),("numeric",StandardScaler(),num)])
    hedonic = make_pipeline(ct, LinearRegression())
    for c in num:
        fill = train[c].median()
        train = train.assign(**{c: train[c].fillna(0 if pd.isna(fill) else fill)})
        target[c] = target[c].fillna(0 if pd.isna(fill) else fill)
    hedonic.fit(train[cols],y)
    target["hedonic"] = np.exp(hedonic.predict(target[cols]))
    xb, eb = encode(train,target,BASIC)
    expanded_cols = BASIC+HISTORY+extra
    xe, ee = encode(train,target,expanded_cols)
    basic = boost(leaves).fit(xb,y)
    expanded = boost(leaves).fit(xe,y)
    target["boost_basic"] = np.exp(basic.predict(eb))
    target["boost_expanded"] = np.exp(expanded.predict(ee))
    forest = RandomForestRegressor(n_estimators=64, max_depth=18, min_samples_leaf=7,
        max_samples=.7, max_features=.85, random_state=42, n_jobs=4).fit(xe,y)
    target["rf"] = np.exp(forest.predict(ee))
    qs = [np.exp(boost(leaves,q).fit(xe,y).predict(ee)) for q in (.05,.95)]
    target["lower_ppm"],target["upper_ppm"] = np.minimum(*qs),np.maximum(*qs)
    estimators = {"rf":(forest,xe,ee,expanded_cols), "boost_expanded":(expanded,xe,ee,expanded_cols), "boost_basic":(basic,xb,eb,BASIC)}
    for library in GBM:
        model = make_gbm(library, gbm_params[library]).fit(xe, y)
        target[library] = np.exp(model.predict(ee))
        estimators[library] = (model, xe, ee, expanded_cols)
    if validation_out:
        best = min(metrics_table(target,test_start),key=lambda r:r["mape_pct"])["model"]
        if best in estimators:
            model,_,matrix,names=estimators[best]
            rng=np.random.default_rng(42)
            eligible=(target.cancelled.isna()|(target.cancelled>=test_start))&(target.date+pd.Timedelta(days=30)<test_start)&target.baseline_ppm.notna()
            complete=np.flatnonzero(eligible)
            sample=rng.choice(complete,min(2000,len(complete)),replace=False)
            def neg_ape(estimator, data, log_truth):
                return -float(np.mean(np.abs(np.exp(estimator.predict(data)-log_truth)-1)))
            imp=permutation_importance(model,matrix[sample],np.log(target.actual_ppm.iloc[sample]),scoring=neg_ape,n_repeats=5,random_state=42)
            pd.DataFrame({"variable":names,"mape_increase_pp":100*imp.importances_mean,"sd_pp":100*imp.importances_std,
                "validation_sample":len(sample)}).sort_values("mape_increase_pp",ascending=False).to_csv(validation_out/"permutation_importance.csv",index=False)
    if out:
        pd.DataFrame({"variable":expanded_cols,"rf_impurity_importance":forest.feature_importances_}).sort_values("rf_impurity_importance",ascending=False).to_csv(out/"importance.csv",index=False)
        if chosen in estimators:
            model, train_matrix, test_matrix, names = estimators[chosen]
            explain(model, train_matrix, test_matrix, names, target, chosen, out)
            if chosen in GBM:
                contributions(model, chosen, test_matrix, names, target, out)
    return target


LABELS = {"area": "전용면적", "floor": "층", "age": "건축연수", "gu": "자치구", "dong_key": "법정동",
          "history_n": "동일 단지·면적대 비교거래 수", "complex_n": "단지 거래 수", "log_baseline": "비교거래 기준시세",
          "log_dong": "법정동 평균 단가", "log_gu": "자치구 평균 단가", "month_index": "계약 시점",
          "cluster": "단지 군집", "policy_rate_lag1": "전월 기준금리", "station_m": "역까지 거리", "geo_known": "좌표 확인 여부"}


def contributions(model, chosen, matrix, names, target, out):
    """Per-trade TreeSHAP (path-dependent) from the library itself, log price scale."""
    if chosen == "lightgbm":
        phi = model.predict(matrix, pred_contrib=True)
    else:
        phi = model.get_booster().predict(xgb.DMatrix(matrix), pred_contribs=True)
    shap, base = phi[:, :-1], phi[:, -1]
    if not np.allclose(base + shap.sum(axis=1), np.log(target[chosen].to_numpy()), atol=1e-5):
        raise ValueError("Contributions do not add up to the log prediction")
    order = np.argsort(-np.abs(shap), axis=1)[:, :5]
    rows = np.arange(len(shap))[:, None]
    top = pd.DataFrame({"row_id": target.row_id.to_numpy(), "source_row_id": target.source_row_id.to_numpy(),
                        "base_log_ppm": base, "pred_log_ppm": np.log(target[chosen].to_numpy())})
    for k in range(5):
        top[f"feature_{k+1}"] = np.array(names)[order[:, k]]
        top[f"shap_{k+1}"] = shap[rows[:, 0], order[:, k]]
    top.to_csv(out / "contributions_top5.csv.gz", index=False, float_format="%.6g",
               compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    in_top5 = np.zeros_like(shap, dtype=bool)
    in_top5[rows, order] = True
    pd.DataFrame({"split": "test", "feature": names, "label": [LABELS.get(n, n) for n in names], "n": len(shap),
                  "top1_count": [int((order[:, 0] == i).sum()) for i in range(len(names))],
                  "top5_count": in_top5.sum(axis=0), "top5_pct": 100 * in_top5.mean(axis=0),
                  "mean_abs_shap": np.abs(shap).mean(axis=0), "mean_signed_shap": shap.mean(axis=0)}
                 ).sort_values("top1_count", ascending=False).to_csv(out / "contribution_summary.csv", index=False, encoding="utf-8-sig")


def explain(model, train_matrix, test_matrix, names, target, chosen, out):
    """Predetermined two-case group permutation Shapley estimates, log price scale."""
    selected = target.reset_index(drop=True)
    rng = np.random.default_rng(42)
    group_defs = {
        "면적과 층": ["area","floor"], "건축연수":["age"], "자치구와 법정동":["gu","dong_key"],
        "과거 거래 건수":["history_n","complex_n"],"과거 비교거래 시세":["log_baseline","log_dong","log_gu"],
        "계약시기와 금리":["month_index","policy_rate_lag1"],"단지 군집":["cluster"],
        "지하철 접근성":["station_m","geo_known"]}
    groups = {g:[names.index(n) for n in cols if n in names] for g,cols in group_defs.items()}
    groups = {g:i for g,i in groups.items() if i}
    keys=list(groups)
    if sorted(i for group in groups.values() for i in group)!=list(range(len(names))):
        raise ValueError("Unmapped attribution column")
    ordinary=selected.index[selected.cancelled.isna() & selected.actual_ppm.between(selected.lower_ppm,selected.upper_ppm)]
    ratio=selected.actual_ppm/selected[chosen]-1
    cases=[("highest_positive_residual",int(ratio.idxmax()))]
    if len(ordinary):
        cases.append(("first_non_cancelled_inside_interval",int(ordinary[0])))
    ref=train_matrix[rng.choice(len(train_matrix),64,replace=len(train_matrix)<64)]
    orders=[rng.permutation(len(keys)) for _ in range(len(ref))]
    rows=[]
    for reason,num in cases:
        stack=[]
        for i,order in enumerate(orders):
            hybrid=ref[i].copy()
            path=[hybrid.copy()]
            for group in order:
                indices=groups[keys[group]]
                hybrid[indices]=test_matrix[num,indices]
                path.append(hybrid.copy())
            stack.extend(path)
        paths=model.predict(np.array(stack)).reshape(len(ref),len(keys)+1)
        shap=np.zeros(len(keys))
        for i,order in enumerate(orders):
            shap[order]+=np.diff(paths[i])
        shap/=len(ref)
        base=float(paths[:,0].mean())
        value=float(paths[0,-1])
        if not np.isclose(base+shap.sum(),value,atol=1e-9):
            raise ValueError("Local attribution sum differs from log prediction")
        for g,v in zip(keys,shap):
            rows.append({"case":reason,"row_id":selected.at[num,"row_id"],"source_row_id":selected.at[num,"source_row_id"],
                "group":g,"contribution_log_ppm":v,"reference_log_ppm":base,"prediction_log_ppm":value,"reference_rows":len(ref)})
    pd.DataFrame(rows).to_csv(out/"case_attributions.csv",index=False,encoding="utf-8-sig")


def quarter_tune(df, validation_start, out):
    records = []
    begin = pd.Timestamp(validation_start)
    for fold in range(5):
        a = begin - pd.DateOffset(months=3*(5-fold))
        b = a + pd.DateOffset(months=3)
        fitmask = asof_training(df,a)
        # Hyperparameter scoring only uses final-known outcomes available as of selection.
        ev = df.date.ge(a)&df.date.lt(b)&(df.cancelled.isna() | (df.cancelled>=begin))&(df.date+pd.Timedelta(days=30)<begin)
        if fitmask.sum()<100 or ev.sum()<10:
            continue
        frame = df.copy()
        # Tune tree size on the basic predictor to keep compute small and reuse it for both specifications.
        train,test = frame.loc[fitmask],frame.loc[ev]
        x,e = encode(train,test,BASIC)
        for leaves in (15,31):
            pred = np.exp(boost(leaves).fit(x,np.log(train.actual_ppm)).predict(e))*test.area
            records.append({"fold":fold+1,"start":str(a.date()),"end_exclusive":str(b.date()),"leaves":leaves,**scores(test.amount,pred)})
    if not records:
        raise ValueError("Insufficient earlier data to score chronological tuning folds")
    tab = pd.DataFrame(records)
    tab.to_csv(out/"tuning.csv",index=False)
    return int(tab.groupby("leaves").mape_pct.mean().idxmin())


def tune_gbm(df, validation_start, extra, out):
    """Same five quarterly folds as quarter_tune, on the expanded features with fold-time clusters."""
    records = []
    begin = pd.Timestamp(validation_start)
    cols = BASIC + HISTORY + extra
    for fold in range(5):
        a = begin - pd.DateOffset(months=3*(5-fold))
        b = a + pd.DateOffset(months=3)
        fitmask = asof_training(df,a)
        ev = df.date.ge(a)&df.date.lt(b)&(df.cancelled.isna() | (df.cancelled>=begin))&(df.date+pd.Timedelta(days=30)<begin)
        if fitmask.sum()<100 or ev.sum()<10:
            continue
        frame = df.copy()
        frame["cluster"] = clusters(df, fitmask)
        train,test = frame.loc[fitmask],frame.loc[ev]
        x,e = encode(train,test,cols)
        for library in GBM:
            for params in gbm_grid(library):
                pred = np.exp(make_gbm(library,params).fit(x,np.log(train.actual_ppm)).predict(e))*test.area
                records.append({"fold":fold+1,"start":str(a.date()),"library":library,
                                "params":json.dumps(params,sort_keys=True),**scores(test.amount,pred)})
        print(f"  GBM tuning fold {fold+1} done",flush=True)
    tab = pd.DataFrame(records)
    tab.to_csv(out/"tuning_gbm.csv",index=False)
    mean = tab.groupby(["library","params"]).mape_pct.mean().reset_index()
    return {lib: json.loads(g.loc[g.mape_pct.idxmin(),"params"]) for lib,g in mean.groupby("library")}


def metrics_table(frame, actual_known_at=None):
    ok = frame.cancelled.isna() if actual_known_at is None else (frame.cancelled.isna() | (frame.cancelled>=actual_known_at)) & (frame.date+pd.Timedelta(days=30)<actual_known_at)
    tab=frame.loc[ok].dropna(subset=NAMES)
    return [{"model":name,**scores(tab.amount,tab[name]*tab.area)} for name in NAMES]


def report_results(frame, best, out):
    frame["model"]=best
    frame["pred_ppm"]=frame[best]
    for new,unit in [("pred_amount","pred_ppm"),("lower_amount","lower_ppm"),("upper_amount","upper_ppm")]:
        frame[new]=frame[unit]*frame.area
    frame["residual_rate"]=frame.actual_ppm/frame.pred_ppm-1
    frame["quarter"]=frame.date.dt.to_period("Q").astype(str)
    frame["coverage90"]=frame.actual_ppm.between(frame.lower_ppm,frame.upper_ppm)
    frame["width_pct"]=100*(frame.upper_ppm-frame.lower_ppm)/frame.pred_ppm
    if "households" in frame:
        frame["household_band"]=pd.cut(frame.households,bins=[0,299,999,np.inf],labels=["small_lt300","mid_300_999","large_1000plus"]).astype("string").fillna("unknown")
    evalmask=frame.cancelled.isna() & frame[NAMES].notna().all(axis=1)
    comparison, strata, rq3, intervals = [],[],[],[]
    for split, entire in frame.groupby("split"):
        g=entire.loc[evalmask.loc[entire.index]]
        for m in NAMES:
            comparison.append({"split":split,"model":m,**scores(g.amount,g[m]*g.area)})
        groups = [("all","all",g)]
        for var in ["gu","baseline_level","cluster","quarter"] + (["household_band"] if "household_band" in frame else []):
            groups.extend((var,str(k),gr) for k,gr in g.groupby(var))
        for dim,segment,data in groups:
            record={"split":split,"dimension":dim,"segment":segment}
            strata.append({**record,**scores(data.amount,data.pred_amount)})
            intervals.append({**record,"n":len(data),"coverage_pct":100*data.coverage90.mean(),"median_width_pct":data.width_pct.median()})
            if dim not in ["all","quarter"]:
                continue
            a=(data.boost_basic-data.actual_ppm).abs()/data.actual_ppm
            b=(data.boost_expanded-data.actual_ppm).abs()/data.actual_ppm
            delta=a-b
            p=1. if np.allclose(delta,0) else float(wilcoxon(delta,alternative="two-sided",method="asymptotic").pvalue)
            rq3.append({**record,"n":len(data),"basic_mape_pct":a.mean()*100,"expanded_mape_pct":b.mean()*100,"delta_pp":delta.mean()*100,"paired_wilcoxon_p":p})
    for fname, records in [("comparison",comparison),("segments",strata),("rq3",rq3),("intervals",intervals)]:
        pd.DataFrame(records).to_csv(out/(fname+".csv"),index=False,encoding="utf-8-sig")
    export=["row_id","source_row_id"]+FIELDS+["split","actual_ppm","pred_ppm","lower_ppm","upper_ppm","pred_amount","lower_amount","upper_amount","residual_rate","baseline_ppm","history_n","baseline_level","cluster","model","hedonic","rf","boost_basic","boost_expanded"]+GBM+[c for c in ["policy_rate_lag1","station_m","households"] if c in frame]
    frame[export].to_csv(out/"predictions.csv.gz",index=False,float_format="%.10g",compression={"method":"gzip","compresslevel":4,"mtime":0})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    p.add_argument("--macro",type=Path)
    p.add_argument("--geo",type=Path)
    p.add_argument("--start",default="2020-01-01")
    p.add_argument("--validation",default="2025-01-01")
    p.add_argument("--test",default="2026-01-01")
    p.add_argument("--stop",default="2026-09-30")
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    df,quality=read_trades(args.input,args.start,args.stop)
    add_histories(df)
    extra=enrich(df,args.macro,args.geo)
    val,test=pd.Timestamp(args.validation),pd.Timestamp(args.test)
    annual=df.groupby(df.date.dt.year).agg(eligible=("row_id","size"),cancelled=("cancelled","count"),positive_history=("history_n",lambda x:int(x.gt(0).sum()))).reset_index()
    annual.to_csv(out/"annual.csv",index=False)
    print(f"Eligible {len(df):,}; tuning",flush=True)
    leaves=quarter_tune(df,val,out)
    print(f"CV selected {leaves} leaves; tuning LightGBM/XGBoost",flush=True)
    gbm_params=tune_gbm(df,val,extra,out)
    print(f"CV selected {gbm_params}; validation",flush=True)
    validation=fit_stage(df,asof_training(df,val),df.date.ge(val)&df.date.lt(test),leaves,extra,gbm_params,validation_out=out,test_start=test)
    val_selection=metrics_table(validation,test)
    best=min(val_selection,key=lambda r:r["mape_pct"])["model"]
    write_json(out/"selection.json", {"selected":best,"selected_tree_leaves":leaves,"gbm_params":gbm_params,"expanded_features":BASIC+HISTORY+extra,"rule":"lowest common-row MAPE in validation, only information available before test start", "candidate_metrics":val_selection,"fixed_test_start":args.test})
    print(f"Validation selected {best}; final evaluation",flush=True)
    holdout=fit_stage(df,asof_training(df,test),df.date.ge(test),leaves,extra,gbm_params,out,best)
    both=pd.concat([validation.assign(split="validation"),holdout.assign(split="test")])
    report_results(both,best,out)
    with args.input.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    write_json(out/"run.json",{"source_filename":args.input.name,"source_sha256":digest,"quality":quality,"stage": {"validation_training":int(asof_training(df,val).sum()),"final_training":int(asof_training(df,test).sum()),"validation_candidates_including_cancelled":len(validation),"test_candidates_including_cancelled":len(holdout)}, "period":{"start":args.start,"validation":args.validation,"test":args.test,"stop":args.stop}, "versions":{"sklearn":sklearn.__version__,"pandas":pd.__version__,"numpy":np.__version__,"scipy":scipy.__version__,"lightgbm":lgb.__version__,"xgboost":xgb.__version__}})
    print(pd.read_csv(out/"comparison.csv").to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
