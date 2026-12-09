"""Verify the distributed monthly tables from the shareable article-level scores."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    article=pd.read_csv(HERE/"article_scores.csv")
    monthly=pd.read_csv(HERE/"monthly.csv")
    query=pd.read_csv(HERE/"queries.csv")
    sample=pd.read_csv(HERE/"coding_200.csv",keep_default_na=False)
    report=json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    assert len(article)==report["unique_articles"] and article.article_id.is_unique
    assert list(monthly.month)==list(pd.period_range("2020-01","2026-09",freq="M").astype(str))
    assert list(monthly.source_month)==list((pd.PeriodIndex(monthly.month,freq="M")-1).astype(str))
    assert len(query)==104 and query.source_month.is_unique
    assert np.array_equal(query.returned,query.outside_month+query.missing_title_terms+query.candidate)
    assert int(query.candidate.sum())-report["duplicate_id"]-report["duplicate_title_72h"]==len(article)
    assert np.array_equal(query.retained,query.source_month.map(article.groupby("month").size()))
    summary=article.groupby("month")
    for col,expected in (("news_count_lag1",summary.size()),("news_sent_lag1",summary.lex_score.mean()),
                         ("directional_count",summary.directional.sum()),("publishers",summary.publisher.nunique()),
                         ("topic_scored",summary.topic_1.count())):
        np.testing.assert_allclose(monthly[col],monthly.source_month.map(expected),atol=1e-7)
    for n in range(1,5):
        expected=summary[f"topic_{n}"].mean()
        np.testing.assert_allclose(monthly[f"news_topic_{n}_lag1"],monthly.source_month.map(expected),atol=1e-7)
    assert monthly.news_missing_lag1.eq(monthly.news_count_lag1.eq(0)).all()
    assert len(sample)==200 and sample.article_id.is_unique and set(sample.article_id)<=set(article.article_id)
    assert sample.url.str.startswith("https://news.google.com/").all()
    classification=pd.read_csv(HERE/"llm_labels_200.csv")
    llm_trace=json.loads((HERE/"llm_provenance.json").read_text(encoding="utf-8"))
    assert list(classification.columns)==["article_id","llm_label"] and classification.article_id.is_unique
    assert len(classification)==len(sample)==llm_trace["n"]==report["llm_complete"]
    assert set(classification.article_id)==set(sample.article_id)
    assert not sample[["human_a","human_b","llm_label"]].ne("").any().any()
    assert classification.llm_label.isin(["상승","하락","중립","혼합"]).all()
    assert classification.llm_label.value_counts().to_dict()==llm_trace["classes"]
    assert hashlib.sha256((HERE/"coding_200.csv").read_bytes()).hexdigest()==llm_trace["sample_sha256"]
    assert hashlib.sha256((HERE/"llm_labels_200.csv").read_bytes()).hexdigest()==llm_trace["label_file_sha256"]
    policy=pd.read_csv(HERE/"official_policy_counts.csv")
    audit=json.loads((HERE/"official_policy_provenance.json").read_text(encoding="utf-8"))
    assert list(policy.source_month)==list(monthly.source_month)
    assert policy.seoul_release_count.sum()==audit["matched_81_months"]
    print("Verified", len(query),"monthly queries,",len(article),"unique articles,",len(monthly),
          "lagged rows, 4 monthly topic averages and",len(sample),"coding sample IDs.")


if __name__=="__main__":
    main()
