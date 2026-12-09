"""Download public RSS title metadata for fixed calendar-month queries. Raw news stays local."""
import argparse
import calendar
import email.utils
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
CACHE = HERE / "raw" / "rss"
KST = timezone(timedelta(hours=9))


def months(start, stop):
    current = date.fromisoformat(start+"-01")
    end = date.fromisoformat(stop+"-01")
    while current <= end:
        yield current
        current += timedelta(days=calendar.monthrange(current.year, current.month)[1])


def fetch(month):
    key = month.strftime("%Y-%m")
    path = CACHE / (key+".json")
    if path.exists():
        return
    end = month + timedelta(days=calendar.monthrange(month.year,month.month)[1])
    # Widen each search boundary one day; retain articles by their actual Korea date downstream.
    query = f"서울 아파트 after:{month-timedelta(days=1)} before:{end}"
    url = "https://news.google.com/rss/search?"+urlencode({"q":query,"hl":"ko","gl":"KR","ceid":"KR:ko"})
    request = Request(url, headers={"User-Agent":"Seoul-Apartment-Course-Research/1.0 (RSS client)"})
    for attempt in range(3):
        try:
            with urlopen(request,timeout=35) as res:
                payload = res.read()
            root = ET.fromstring(payload)
            if root.tag!="rss" or root.find("channel") is None:
                raise ValueError("Not an RSS channel")
            break
        except Exception:
            if attempt==2: raise
            time.sleep(1+attempt)
    items = []
    for item in root.findall("./channel/item"):
        title = item.findtext("title") or ""
        publisher = item.findtext("source") or ""
        if publisher and title.endswith(" - "+publisher):
            title = title[:-(len(publisher)+3)]
        published = email.utils.parsedate_to_datetime(item.findtext("pubDate")).astimezone(KST)
        items.append({"title":title,"publisher":publisher,"published":published.isoformat(),
                      "guid":item.findtext("guid") or item.findtext("link"),
                      "link":item.findtext("link")})
    result={"source_month":key,"query_url":url,"feed_sha256":hashlib.sha256(payload).hexdigest(),
            "retrieved_utc":email.utils.formatdate(usegmt=True),"items":items}
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
    temp.replace(path)
    print(key,len(items),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",default="2018-01")
    parser.add_argument("--end",default="2026-08")
    options=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,months(options.start,options.end)))
