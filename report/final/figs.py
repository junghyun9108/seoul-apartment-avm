"""Two report figures built from the repo's result CSVs (no numbers typed by hand)."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

repo = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
NAVY, RUST, GREY = "#2b4a5c", "#a84a2a", "#9aa5ab"

rows = {r["model"]: r for r in csv.DictReader(open(repo / "project/models/results/comparison.csv", encoding="utf-8-sig")) if r["split"] == "test"}
order = [("baseline", "6개월 평균"), ("hedonic", "헤도닉 회귀"), ("boost_basic", "기본 부스팅"), ("rf", "랜덤포레스트"),
         ("boost_expanded", "확장 부스팅"), ("lightgbm", "LightGBM"), ("xgboost", "XGBoost")]
n = int(rows["lightgbm"]["n"])
import json
strict = json.load(open(repo / "project/analysis/overvaluation_threshold.json", encoding="utf-8"))["baseline_fraction_recheck"]  # exact-fraction 10% boundary
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, (key, label) in enumerate(order):
    mape = float(rows[key]["mape_pct"]); over = strict if key == "baseline" else float(rows[key]["over10_pct"]) * n / 100
    c = RUST if key == "lightgbm" else (NAVY if key == "baseline" else GREY)
    ax[0].barh(k, mape, color=c); ax[0].text(mape + 0.3, k, f"{mape:.2f}", va="center", fontsize=9)
    ax[1].barh(k, over, color=c); ax[1].text(over + 80, k, f"{round(over):,}", va="center", fontsize=9)
for a in ax:
    a.set_yticks(range(len(order))); a.set_yticklabels([l for _, l in order]); a.invert_yaxis()
ax[0].axvline(8, color=NAVY, ls="--", lw=1); ax[0].text(8.3, -0.55, "목표 8%", fontsize=8, color=NAVY)
ax[0].set_title("평균 절대백분율오차(MAPE, %)", fontsize=11); ax[0].set_xlim(0, 29)
ax[1].set_title("실거래가보다 10% 넘게 높게 예측한 거래(건)", fontsize=11); ax[1].set_xlim(0, 8600)
ax[1].set_yticklabels([]); ax[1].xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
fig.tight_layout(); fig.savefig(out / "fig5_1_models.png", dpi=200); plt.close(fig)

cost = [r for r in csv.DictReader(open(repo / "project/models/results/cost_scenario.csv", encoding="utf-8-sig"))
        if r["split"] == "test" and r["pd"] == "0.01" and r["policy"].startswith("width_gt_") and float(r["width_threshold"]) >= 0.2]
cost.sort(key=lambda r: -float(r["width_threshold"]))
lab = [f"{round(float(r['width_threshold'])*100)}% 초과" for r in cost]
rev = [float(r["referral_pct"]) for r in cost]
cap = [100 * int(r["over10_referred"]) / int(r["over10_n"]) for r in cost]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
x = range(len(cost)); w = 0.38
ax.bar([i - w/2 for i in x], rev, w, color=GREY, label="전체 거래 중 검토 비율")
ax.bar([i + w/2 for i in x], cap, w, color=RUST, label="과대예측 거래 중 포착 비율")
for i in x:
    ax.text(i - w/2, rev[i] + 1.5, f"{rev[i]:.1f}", ha="center", fontsize=8.5)
    ax.text(i + w/2, cap[i] + 1.5, f"{cap[i]:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(list(x)); ax.set_xticklabels(lab); ax.set_ylim(0, 112); ax.set_ylabel("%")
ax.set_xlabel("예측구간 폭((상한 − 하한) ÷ 예측가) 기준")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(out / "fig6_1_review.png", dpi=200); plt.close(fig)
print("ok", lab, [round(v, 1) for v in rev], [round(v, 1) for v in cap])
