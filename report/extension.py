"""Build the offline results section from the published analysis and trade explanations."""
from base64 import b64encode
import csv
from datetime import date
import gzip
from html import escape
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
LABELS = {
    "area": "전용면적", "floor": "층", "age": "건축연수", "gu": "자치구",
    "dong_key": "법정동", "history_n": "같은 단지·면적대의 거래 수",
    "complex_n": "단지 거래 수", "log_baseline": "최근 비교 거래 가격",
    "log_dong": "법정동 평균 단가", "log_gu": "자치구 평균 단가",
    "month_index": "계약 시점", "cluster": "단지 군집",
    "policy_rate_lag1": "전월 기준금리", "station_m": "가까운 역까지 거리",
    "geo_known": "역거리 확인 여부",
}


def result_table(head, rows):
    headings = "".join(f'<th scope="col">{escape(v)}</th>' for v in head)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="tableWrap"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def result_sections():
    parts = []
    for section in json.loads((HERE / "extension_content.json").read_text(encoding="utf-8")):
        body = [f'<article class="panel"><h3>{escape(section["title"])}</h3><p>{escape(section["lead"])}</p>']
        for item in section["items"]:
            if item["kind"] == "table":
                body.append(result_table(item["head"], item["rows"]))
            else:
                body.append(f'<p class="note"><strong>{escape(item["title"])}</strong> {escape(item["text"])}</p>')
        parts.append("".join(body) + "</article>")
    return "\n".join(parts)


def market_explorer(project):
    with (project / "forecast/district_forecasts.csv").open(encoding="utf-8-sig", newline="") as f:
        forecast = {}
        for r in csv.DictReader(f):
            forecast.setdefault(r["month"], {})[r["gu"]] = [
                round(float(r[k]), 1) if r[k] else None for k in ("sarima_ppm", "naive_ppm", "actual_ppm")
            ] + [int(r["uncancelled_n"]), r["last_mature_month"], r["method"]]
    with (project / "news/monthly.csv").open(encoding="utf-8-sig", newline="") as f:
        news = {r["month"]: [r["source_month"], int(float(r["news_count_lag1"]))]
                for r in csv.DictReader(f) if r["news_count_lag1"]}
    data = json.dumps([forecast,news], ensure_ascii=False, separators=(",",":"),allow_nan=False)
    return (HERE / "market_explorer.html").read_text(encoding="utf-8").replace("@@DATA@@", data.replace("<","\\u003c"))


def trade_explorer(project):
    # A fixed-width record keeps the offline file small and avoids parsing 135k JSON objects.
    record = struct.Struct("<IHIHHIfff5B5ff")
    prefix_ids, places = {}, {}
    records = bytearray()
    first_test = None
    base_day = date(2025, 1, 1)
    labels = list(LABELS)
    with gzip.open(project / "explanations/trade_shap_top5.csv.gz", "rt", encoding="utf-8-sig", newline="") as explanations, \
         gzip.open(project / "models/results/predictions.csv.gz", "rt", encoding="utf-8-sig", newline="") as predictions:
        # Explanations may have a different order after parallel calculation.
        by_id = {int(r["row_id"]): r for r in csv.DictReader(explanations)}
        for pred in csv.DictReader(predictions):
            row_id = int(pred["row_id"])
            attr = by_id.pop(row_id)
            if pred["source_row_id"] != attr["source_row_id"] or pred["split"] != attr["split"]:
                raise ValueError(f"Trade ID mismatch at {row_id}")
            prefix, line = pred["source_row_id"].split(":")
            place = pred["gu"] + " " + (pred["name"] or pred["dong"])
            if first_test is None and pred["split"] == "test":
                first_test = row_id
            fields = [labels.index(attr[f"feature_{k}"]) for k in range(1, 6)]
            values = [float(attr[f"shap_{k}"]) for k in range(1, 6)]
            records.extend(record.pack(row_id, prefix_ids.setdefault(prefix, len(prefix_ids)), int(line),
                                       places.setdefault(place, len(places)), (date.fromisoformat(pred["date"][:10])-base_day).days,
                                       round(float(pred["amount"])), float(pred["pred_amount"]),
                                       float(attr["base_log_ppm"]), float(attr["pred_log_ppm"]),
                                       *fields, *values, float(attr["other_shap_sum"])))
    if by_id or first_test is None:
        raise ValueError("Unmatched explanation rows or empty test period")
    config = dict(count=len(records)//record.size, stride=record.size, sample=first_test,
                  prefixes=list(prefix_ids), places=list(places), labels=list(LABELS.values()))
    template = (HERE / "trade_explorer.html").read_text(encoding="utf-8")
    return (template.replace("@@CONFIG@@", json.dumps(config,ensure_ascii=False).replace("<","\\u003c"))
            .replace("@@RECORDS@@", b64encode(records).decode("ascii")).replace("@@SAMPLE@@",str(first_test)))
