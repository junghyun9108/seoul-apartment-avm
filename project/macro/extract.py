"""Download the Bank of Korea change history and derive previous-month-end rates."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://www.bok.or.kr/portal/singl/baseRate/list.do?dataSeCd=01&menuNo=200643"


def main():
    source = ROOT / "base-rate.html"
    receipt = ROOT / "source.json"
    request_time = None
    if source.exists():
        raw = source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
        request_time = datetime.now(timezone.utc).isoformat()
    pattern = r'<td[^>]*>\s*(\d{4})\s*</td>\s*<td>\s*(\d+)월\s*(\d+)일\s*</td>\s*<td>\s*([\d.]+)\s*</td>'
    entries = re.findall(pattern, raw.decode("utf-8"), re.I)
    history = pd.Series({pd.Timestamp(int(y), int(m), int(d)): float(rate)
                         for y, m, d, rate in entries}).sort_index()
    if len(history) <= 30 or history.index.min() >= pd.Timestamp("2020-01-01"):
        raise ValueError("The official rate table was incomplete or changed format.")
    months = pd.date_range("2020-01-01", "2026-09-01", freq="MS")
    rates = history.reindex(months - pd.Timedelta(days=1), method="ffill")
    digest = hashlib.sha256(raw).hexdigest()
    previous = json.loads(receipt.read_text("utf-8")) if receipt.exists() else {}
    metadata = previous if previous.get("sha256") == digest else {}
    metadata.update(url=URL, sha256=digest, asof="previous month end",
                    currency="KRW", unit="percent per annum")
    if request_time:
        metadata["retrieved_utc"] = request_time
        source.write_bytes(raw)
    pd.DataFrame({"month": months.strftime("%Y-%m"), "policy_rate_lag1": rates.values}).to_csv(
        ROOT / "lagged.csv", index=False)
    receipt.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
