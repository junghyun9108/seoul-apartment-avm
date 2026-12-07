"""Build one audited transaction table from the official district-year workbooks."""
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

from download import DISTRICTS, ROOT, RAW

try:
    import xlrd
except ImportError:
    sys.path.insert(0, str(ROOT / "work" / "deps"))
    import xlrd

HEADER = ["시군구", "번지", "본번", "부번", "건물명", "계약일", "거래금액(만원)",
          "건물전용면적(㎡)", "층", "동", "계약해제일", "건축년도", "거래유형", "중개사 소재지",
          "등기일자", "매도자", "매수자"]
FIELDS = ["date", "gu", "dong", "name", "lot", "area", "floor", "year", "amount",
          "cancelled", "deal_type", "sgg_code", "row_id"]


def cleaned(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def iso(raw):
    if not raw:
        return ""
    if len(raw) != 8 or not raw.isdigit():
        raise ValueError(f"Invalid date {raw}")
    return date(int(raw[:4]), int(raw[4:6]), int(raw[6:])).isoformat()


def number(raw):
    return Decimal(raw.replace(",", ""))


def main():
    manifest = json.loads((ROOT / "raw_manifest.json").read_text("utf-8"))
    expected = {f"{yr}_{code}.xls" for yr in range(2020, 2027) for code in DISTRICTS}
    if {entry["file"] for entry in manifest} != expected or len(manifest) != len(expected):
        raise ValueError("Incomplete set of unique district-year sources")
    by_year = {}
    by_gu = Counter()
    by_month = Counter()
    first_trade_type = None
    summaries = []
    data_path = ROOT / "trades.csv.gz"
    temp_path = data_path.with_suffix(".partial")
    first_day, last_day, last_cancel = "9999", "", ""
    with temp_path.open("wb") as binary, gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as txt:
            writer = csv.writer(txt, lineterminator="\n")
            writer.writerow(FIELDS)
            for entry in manifest:
                path = RAW / entry["file"]
                buf = path.read_bytes()
                if hashlib.sha256(buf).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Hash mismatch for {path}")
                sheet = xlrd.open_workbook(file_contents=buf).sheet_by_index(0)
                if sheet.row_values(0) != HEADER:
                    raise ValueError(f"Unexpected header: {path} {sheet.row_values(0)}")
                count = Counter()
                seen = set()
                for row_number in range(1, sheet.nrows):
                    values = tuple(cleaned(v) for v in sheet.row_values(row_number))
                    count["source_rows"] += 1
                    if values in seen:
                        count["repeated_full_row_excess_retained"] += 1
                    seen.add(values)
                    row = dict(zip(HEADER, values))
                    parts = row["시군구"].split()
                    if len(parts) < 2 or parts[0] != entry["gu"]:
                        raise ValueError(f"District inconsistency at {path}:{row_number+1}: {parts}")
                    gu, dong = parts[0], " ".join(parts[1:])
                    day = iso(row["계약일"])
                    if not iso(entry["start"]) <= day <= iso(entry["end"]):
                        raise ValueError(f"Date outside requested data at {path}:{row_number+1}: {day}")
                    cancellation = iso(row["계약해제일"])
                    if cancellation:
                        count["cancelled_rows"] += 1
                        last_cancel = max(cancellation, last_cancel)
                        count["cancel_before_contract"] += int(cancellation < day)
                    amt, area = number(row["거래금액(만원)"]), number(row["건물전용면적(㎡)"])
                    if amt <= 0 or area <= 0:
                        count["excluded_nonpositive_price_or_area"] += 1
                        continue
                    kind = row["거래유형"] or "미상"
                    if kind not in {"중개거래", "직거래", "미상"}:
                        raise ValueError(f"Unexpected transaction type {kind}")
                    if kind != "미상":
                        first_trade_type = min(first_trade_type or day, day)
                    count[f"type_{kind}"] += 1
                    count["missing_name"] += int(not row["건물명"])
                    count["missing_lot"] += int(not row["번지"])
                    count["missing_floor"] += int(not row["층"])
                    count["missing_build_year"] += int(not row["건축년도"])
                    count["kept"] += 1
                    first_day, last_day = min(first_day, day), max(last_day, day)
                    by_gu[gu] += 1
                    by_month[day[:7]] += 1
                    writer.writerow([day, gu, dong, row["건물명"], row["번지"], area, row["층"],
                                    row["건축년도"], amt, cancellation, kind, entry["sgg_code"],
                                    f"{path.stem}:{row_number+1}"])
                year_counts = by_year.setdefault(entry["start"][:4], Counter())
                year_counts.update(count)
                summaries.append({"file":path.name, **count})
    temp_path.replace(data_path)
    out = {"source": "서울부동산정보광장 국토교통부 연계 아파트 매매 거래정보 자료제공",
           "source_url": "https://land.seoul.go.kr/land/rtms/transactionInfo.do",
           "snapshot_retrieved_utc_min": min(e["retrieved_utc"] for e in manifest),
           "snapshot_retrieved_utc_max": max(e["retrieved_utc"] for e in manifest),
           "file_count": len(manifest), "district_count": len(by_gu),
           "n_months": len(by_month), "contract_date_min": first_day, "contract_date_max": last_day,
           "max_observed_cancellation_date": last_cancel, "first_nonmissing_deal_type": first_trade_type,
           "by_year": by_year, "by_gu": by_gu, "by_month": dict(sorted(by_month.items())),
           "cleaned_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(), "files": summaries}
    (ROOT / "quality.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in {"by_month","by_gu","files"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
