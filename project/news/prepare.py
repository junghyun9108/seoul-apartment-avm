"""Build lagged monthly predictors from headline-only metadata and a pre-2020 LDA."""
import argparse
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from fetch import CACHE, HERE, months

sys.path.insert(0,str(HERE/"work"/"deps"))
from kiwipiepy import Kiwi

STOP=set("서울 아파트 아파트값 서울시 아파트가격 아파트단지 주간 지난 이번 이달 올해 작년 지난해 최근 전국 지난달 이달 전년 대비 기록 관련 한국 기자 사진 뉴스 공동 뉴스1 전반 본격 진행 기준 평가 곳곳 최초 이상 이하 이후 이전 최고 최저 조사 집계".split())
UP=("상승","오름","올랐","오른","급등","폭등","반등","상향","껑충","신고가","치솟","회복세")
DOWN=("하락","내림","내렸","내린","급락","폭락","하향","하락세","떨어","미끄","꺾","약세","침체","신저가")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_items():
    rows, audit = [], []
    for start in months("2018-01","2026-08"):
        key = start.strftime("%Y-%m")
        data=json.loads((CACHE/(key+".json")).read_text(encoding="utf-8"))
        counts=Counter()
        for item in data["items"]:
            title=unicodedata.normalize("NFKC",html.unescape(item["title"])).strip()
            if not item["published"].startswith(key):
                counts["outside_month"]+=1
                continue
            if "서울" not in title or "아파트" not in title:
                counts["missing_title_terms"]+=1
                continue
            counts["candidate"]+=1
            normal=re.sub(r"[^0-9a-z가-힣]","",title.lower())
            rows.append(dict(month=key, published=item["published"], title=title, publisher=item["publisher"],
                             article_id=digest(item["guid"]), title_hash=digest(normal), url=item["link"]))
        audit.append(dict(source_month=key,returned=len(data["items"]),**counts,query_url=data["query_url"],
                          feed_sha256=data["feed_sha256"],retrieved_utc=data["retrieved_utc"]))
    meta=pd.DataFrame(rows).sort_values(["published","article_id"],kind="stable")
    before=len(meta)
    meta=meta.drop_duplicates("article_id")
    unique_ids=len(meta)
    # Keep the earliest appearance and collapse exact normalized headlines in a 72-hour window.
    prev,keep={},[]
    for row in meta.itertuples():
        dt=pd.Timestamp(row.published)
        dup=row.title_hash in prev and dt-prev[row.title_hash]<=pd.Timedelta(hours=72)
        keep.append(not dup)
        if not dup:
            prev[row.title_hash]=dt
    meta=meta.loc[keep].reset_index(drop=True)
    return meta, pd.DataFrame(audit), {"duplicate_id":before-unique_ids,"duplicate_title_72h":unique_ids-len(meta)}


def prepare_news():
    frame, audit, duplicates = read_items()
    model_manifest=HERE/"llm_labels_200.csv"
    if model_manifest.exists():
        retained=pd.read_csv(HERE/"queries.csv").set_index("source_month").feed_sha256
        incoming=audit.set_index("source_month").feed_sha256
        if not retained.sort_index().equals(incoming.sort_index()):
            raise ValueError("News snapshot changed. Use a new output directory to preserve annotated IDs.")
    kiwi = Kiwi(num_workers=1)
    tokens=[]
    for seq in kiwi.tokenize(frame.title.tolist()):
        tokens.append(" ".join(t.form for t in seq if t.tag in {"NNG","NNP","XR"} and len(t.form)>=2 and t.form not in STOP))
    train=frame.month.lt("2019-12")
    vectorizer=CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,min_df=2,max_df=.90)
    train_x=vectorizer.fit_transform(np.asarray(tokens)[train])
    lda=LatentDirichletAllocation(n_components=4,learning_method="batch",max_iter=30,random_state=42,n_jobs=1)
    lda.fit(train_x)
    matrix=vectorizer.transform(tokens)
    val=lda.transform(matrix)
    supported=matrix.getnnz(axis=1)>0
    val[~supported,:]=np.nan
    columns=[f"topic_{i+1}" for i in range(4)]
    frame[columns]=val
    words=vectorizer.get_feature_names_out()
    topics={}
    for i,w in enumerate(lda.components_):
        top=np.argsort(-w)[:10]
        topics[columns[i]]={"words":list(words[top]),"weights":[round(float(w[j]/w.sum()),6) for j in top]}
    # Descriptive price-direction language. Title, issuer sentiment or any real price is not a manual label.
    frame["up"]=frame.title.apply(lambda x:any(y in x for y in UP))
    frame["down"]=frame.title.apply(lambda x:any(y in x for y in DOWN))
    frame["lex_score"]=frame.up.astype(int)-frame.down.astype(int)
    frame["directional"]=frame.up ^ frame.down
    group=frame.groupby("month")
    mm=group.agg(news_count_lag1=("article_id","size"),news_sent_lag1=("lex_score","mean"),
                 directional_count=("directional","sum"),publishers=("publisher","nunique"),
                 topic_scored=("topic_1","count"))
    for i,c in enumerate(columns,start=1):
        mm[f"news_topic_{i}_lag1"]=group[c].mean()
    mm.index.name="source_month"
    mm=mm.reset_index()
    mm["month"]=(pd.PeriodIndex(mm.source_month,freq="M")+1).astype(str)
    mm=mm.loc[mm.month.between("2020-01","2026-09")].copy()
    mm["news_missing_lag1"]=mm.news_count_lag1.eq(0).astype(int)
    assert len(mm)==81 and mm.source_month.nunique()==81
    assert np.allclose(mm[[f"news_topic_{i}_lag1" for i in range(1,5)]].sum(axis=1),1,atol=1e-7)
    use_cols=["month","source_month","news_count_lag1",*[f"news_topic_{i}_lag1" for i in range(1,5)],
              "news_sent_lag1","news_missing_lag1","directional_count","topic_scored","publishers"]
    mm[use_cols].to_csv(HERE/"monthly.csv",index=False,float_format="%.8f")
    audit=audit.merge(frame.groupby("month").size().rename("retained"),left_on="source_month",right_index=True,how="left").fillna(0)
    audit.to_csv(HERE/"queries.csv",index=False)
    frame["year"]=frame.month.str[:4]
    covered=frame.loc[frame.month.ge("2019-12")].copy()
    # Equal year proportions in the target sample, using largest remainders and a fixed seed.
    sizes=covered.groupby("year").size()
    quota=200*sizes/sizes.sum()
    allot=np.floor(quota).astype(int)
    leftover=200-int(allot.sum())
    for y in (quota-allot).sort_values(ascending=False,kind="stable").head(leftover).index:
        allot[y]+=1
    rng=np.random.default_rng(42)
    indices=[]
    for y,part in covered.groupby("year"):
        indices.extend(rng.choice(part.index,int(allot[y]),replace=False))
    pick=covered.loc[indices].sort_values(["published","article_id"])[["article_id","published","publisher","url"]].copy()
    llm_count=0
    if model_manifest.exists():
        lm=pd.read_csv(model_manifest)
        if len(lm)!=len(pick) or set(lm.article_id)!=set(pick.article_id):
            raise ValueError("Recreated sample does not match the model-annotated sample.")
        llm_count=int(lm.llm_label.notna().sum())
    for c in ("human_a","human_b","llm_label"):
        pick[c]=""
    pick.to_csv(HERE/"coding_200.csv",index=False,encoding="utf-8-sig")
    frame[["article_id","month","publisher","title_hash","lex_score","directional",*columns]].to_csv(
        HERE/"article_scores.csv",index=False,encoding="utf-8-sig",float_format="%.8f")
    result={"retrieved_kst":"2026-12-10","query_months":len(audit),"return_total":int(audit.returned.sum()),
            "at_100_months":int(audit.returned.ge(100).sum()),"before_dedup":int(audit.candidate.sum()),**duplicates,
            "unique_articles":len(frame),"predictor_articles":len(covered),"predictor_months":len(mm),
            "min_month_articles":int(mm.news_count_lag1.min()),"max_month_articles":int(mm.news_count_lag1.max()),
            "outlets":int(covered.publisher.nunique()),"pretrain_months":"2018-01 to 2019-11","pretrain_n":int(train.sum()),
            "vocabulary_size":len(words),"topics":topics,"zero_known_tokens_predictor":int(covered.topic_1.isna().sum()),
            "coding_sample":len(pick),"human_a_complete":0,"human_b_complete":0,"llm_complete":llm_count,
            "human_kappa":None,"llm_kappa":None,
            "positive_terms":UP,"negative_terms":DOWN}
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


def prepare_policy(path):
    s=pd.read_csv(path,encoding="cp949",encoding_errors="replace",usecols=["제목","등록일","링크"],dtype=str)
    s["title"]=s["제목"].fillna("").map(html.unescape)
    dates=pd.to_datetime(s["등록일"],errors="coerce")
    s["source_month"]=dates.dt.strftime("%Y-%m")
    selected=s.loc[s["source_month"].between("2019-12","2026-08") & s.title.str.contains("아파트|공동주택")].copy()
    selected=selected.drop_duplicates("링크")
    counts=selected.groupby("source_month").size().rename("seoul_release_count")
    df=pd.DataFrame({"source_month":pd.period_range("2019-12","2026-08",freq="M").astype(str)})
    df=df.merge(counts,left_on="source_month",right_index=True,how="left").fillna(0)
    df["seoul_release_count"]=df.seoul_release_count.astype(int)
    df.to_csv(HERE/"official_policy_counts.csv",index=False)
    report={"source":"서울특별시 보도자료 OA-22195","source_url":"https://data.seoul.go.kr/dataList/OA-22195/S/1/datasetView.do",
            "retrieved_kst":"2026-12-10","source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"rows":len(s),
            "source_min":str(dates.min().date()),"source_max":str(dates.max().date()),"matched_81_months":len(selected),
            "zero_months":int(df.seoul_release_count.eq(0).sum())}
    (HERE/"official_policy_provenance.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--policy-csv",type=Path)
    args=parser.parse_args()
    prepare_news()
    if args.policy_csv:
        prepare_policy(args.policy_csv)
