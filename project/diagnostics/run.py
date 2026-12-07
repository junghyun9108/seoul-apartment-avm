"""Training-period hedonic diagnostics and robust monthly STL for Seoul apartment trades."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work" / "deps"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "mpl-cache"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats
from statsmodels.tsa.seasonal import STL

OUT = ROOT / "results"
TRAIN_END = pd.Timestamp("2024-12-31")


def hedonic(rows):
    xnum = rows[["area", "age", "floor"]].astype(float).copy()
    xnum.columns = ["area_per_10m2", "age_per_10yr", "floor_per_10"]
    xnum /= 10
    locations = pd.get_dummies(rows[["gu", "month"]], drop_first=True, dtype=np.float64)
    labels = ["intercept", *xnum.columns, *locations.columns]
    x = sparse.hstack([sparse.csr_matrix(a) for a in
                       (np.ones((len(rows), 1)), xnum.values, locations.values)], format="csr")
    y = np.log(rows["unit"].to_numpy())
    n, k = x.shape
    crossprod = (x.T @ x).toarray()
    inv = linalg.inv(crossprod)
    coef = linalg.solve(crossprod, x.T @ y, assume_a="pos")
    fitted = x @ coef
    residual = y - fitted
    codes, names = pd.factorize(rows["complex"])
    g = len(names)
    memberships = sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(g, n))
    summed_scores = (memberships @ x.multiply(residual[:, None])).toarray()
    robust_cov = inv @ (summed_scores.T @ summed_scores) @ inv
    robust_se = np.sqrt(np.diag(robust_cov) * (g / (g - 1)) * ((n - 1) / (n - k)))
    margin = stats.t.ppf(.975, df=g - 1) * robust_se
    p = 2 * stats.t.sf(np.abs(coef / robust_se), df=g - 1)
    table = pd.DataFrame({"variable":labels, "estimate_log":coef, "cluster_se":robust_se,
                          "ci95_lo":coef-margin, "ci95_hi":coef+margin, "p_cluster_t":p})
    table.to_csv(OUT / "hedonic_coefficients.csv", index=False, encoding="utf-8-sig")
    # VIF includes the fixed effects. An intercept is present in each auxiliary fit.
    vif = np.diag(inv)[1:4] * np.sum((xnum - xnum.mean()).to_numpy() ** 2, axis=0)
    bp_y = residual ** 2
    aux_coef = linalg.solve(crossprod, x.T @ bp_y, assume_a="pos")
    aux_residual = bp_y - x @ aux_coef
    aux_r2 = 1 - aux_residual @ aux_residual / np.sum((bp_y - bp_y.mean()) ** 2)
    lm = float(n * aux_r2)
    summary = {"n": n, "n_parameters": k, "n_clusters": g, "gu_reference": sorted(rows.gu.unique())[0],
               "month_reference": sorted(rows.month.unique())[0],
               "r_squared": 1 - np.sum(residual ** 2) / np.sum((y-y.mean())**2),
               "bp_koenker_nR2": lm, "bp_df": k-1, "bp_p": stats.chi2.sf(lm,k-1),
               "bp_reference": "Koenker studentized LM (asymptotic, ignores cluster dependence)",
               "vif": dict(zip(xnum.columns, vif)),
               "marginal_per_10_percent": dict(zip(xnum.columns, np.expm1(coef[1:4])*100)),
               "residual_quantile_01_50_99": np.quantile(residual,[.01,.5,.99]).tolist(),
               "rmse_log": np.sqrt(np.mean(residual**2))}
    return fitted, residual, summary


def monthly_data(rows):
    agg = rows.groupby(["gu","month"]).agg(n=("unit","size"), unit_median=("unit","median")).reset_index()
    city = rows.groupby("month").agg(n=("unit","size"), unit_median=("unit","median")).reset_index()
    city["gu"] = "서울 전체"
    together = pd.concat([city, agg], ignore_index=True).sort_values(["gu","month"])
    groups = []
    expected = list(pd.period_range("2020-01","2024-12",freq="M").astype(str))
    for gu, data in together.groupby("gu"):
        data = data.set_index("month").reindex(expected).rename_axis("month").reset_index()
        data["gu"] = gu
        data["n"] = data.n.fillna(0).astype(int)
        for column in ("unit_median", "n"):
            if data[column].isna().any():
                # A month with no sales has no observable median price.
                for component in ("trend", "seasonal", "remainder"):
                    data[column+"_"+component] = np.nan
                continue
            decomposition = STL(data[column].values, period=12, robust=True).fit()
            data[column+"_trend"] = decomposition.trend
            data[column+"_seasonal"] = decomposition.seasonal
            data[column+"_remainder"] = decomposition.resid
        groups.append(data)
    out = pd.concat(groups, ignore_index=True)
    out.to_csv(OUT / "monthly_stl.csv", index=False, encoding="utf-8-sig")
    return out


def draw(data, fitted, residual):
    if Path("C:/Windows/Fonts/malgun.ttf").exists():
        plt.rcParams["font.family"] = "Malgun Gothic"
    else:
        fonts = {x.name for x in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next((v for v in ("Noto Sans CJK KR","AppleGothic","NanumGothic") if v in fonts),"sans-serif")
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2,2,figsize=(13,8.4), layout="constrained")
    colors = {"강남구":"#974900","노원구":"#0b698a","송파구":"#364762"}
    for gu,color in colors.items():
        panel = data[data.gu==gu]
        ax[0,0].plot(pd.to_datetime(panel.month),panel.unit_median_trend, label=gu,color=color)
    ax[0,0].set(title="세 자치구의 월별 중위 ㎡당가 추세",ylabel="만원/㎡")
    ax[0,0].legend(frameon=False)
    panel = data[data.gu=="서울 전체"]
    dates = pd.to_datetime(panel.month)
    ax[0,1].bar(dates, panel.n, width=22, color="#a3c7d0",label="월 거래 수")
    ax[0,1].plot(dates,panel.n_trend,color="#294859", label="STL 추세")
    ax[0,1].set(title="서울 전체 월별 거래량", ylabel="건")
    ax[0,1].legend(frameon=False)
    bins=ax[1,0].hexbin(fitted,residual,gridsize=55,bins="log",mincnt=1,cmap="Blues")
    ax[1,0].axhline(0,color="#a74826",ls="--",lw=1)
    ax[1,0].set(title="헤도닉 회귀 적합값과 잔차", xlabel="예측 로그 ㎡당가", ylabel="로그 잔차")
    fig.colorbar(bins,ax=ax[1,0],label="거래 수")
    quantiles=np.linspace(.001,.999,333)
    xn=stats.norm.ppf(quantiles)
    yn=np.quantile((residual - residual.mean())/residual.std(ddof=1),quantiles)
    ax[1,1].plot(xn,yn,color="#156483",lw=2)
    ax[1,1].plot(xn,xn,color="#a74826",ls="--",lw=1)
    ax[1,1].set(title="표준화 잔차의 정규 Q–Q",xlabel="표준정규 분위수",ylabel="관측 잔차 분위수")
    for a in ax.flat:
        a.spines["right"].set_visible(False)
        a.spines["top"].set_visible(False)
        a.grid(axis="y",alpha=.13)
    fig.savefig(OUT/"diagnostics.png",dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    x=pd.read_csv(ROOT.parent/"trades"/"trades.csv.gz",dtype={"lot":str,"gu":str,"dong":str,"name":str},
                  parse_dates=["date","cancelled"])
    x=x[x.date<=TRAIN_END].copy()
    raw_n=len(x)
    # For a retrospective training-period description, use cancellations known by its end.
    cancelled=(x.cancelled.notna() & (x.cancelled<=TRAIN_END))
    cancelled_n=int(cancelled.sum())
    future_cancelled=int((x.cancelled>TRAIN_END).sum())
    x=x[~cancelled].copy()
    domain=(x.area>=20) & (x.amount>=5000)
    domain_n=int((~domain).sum())
    x=x[domain].copy()
    x["unit"]=x.amount/x.area
    x["age"]=x.date.dt.year-x.year
    x["month"]=x.date.dt.strftime("%Y-%m")
    x["complex"]=x[["gu","dong","lot","name"]].fillna("").agg("|".join,axis=1)
    monthly=monthly_data(x)
    for_fit=x.dropna(subset=["area","floor","age","unit","gu","month"])
    fitted,residual,stats_summary=hedonic(for_fit)
    draw(monthly,fitted,residual)
    city=monthly[monthly.gu=="서울 전체"]
    info={"period":"2020-01-01/2024-12-31","snapshot":"2026-12-08 KST",
          "raw_n":raw_n,"known_cancelled_excluded":cancelled_n,"cancelled_after_train_end_retained":future_cancelled,
          "domain_excluded_after_cancellations":domain_n,"monthly_total_n":len(x),
          "missing_regressors_excluded":len(x)-len(for_fit),
          "city_min_transaction_month":city.loc[city.n.idxmin(),["month","n"]].to_dict(),
          "city_max_transaction_month":city.loc[city.n.idxmax(),["month","n"]].to_dict(),
          "stl":{"period":12,"robust":True,"groups":26,"months_per_group":60,
                 "groups_without_price_stl":sorted(monthly.loc[monthly.unit_median_trend.isna(),"gu"].unique()),
                 "no_sale_months":monthly.loc[monthly.n==0,["gu","month"]].to_dict("records")},
          "hedonic":stats_summary}
    (OUT/"summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,default=lambda z:z.item()),"utf-8")
    print(json.dumps(info,ensure_ascii=False,indent=2,default=lambda z:z.item()))


if __name__=="__main__":
    main()
