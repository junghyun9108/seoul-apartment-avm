# HTML 보고서 수정과 재생성

발표와 팀 토론에는 [공개 보고서](https://junghyun9108.github.io/seoul-apartment-avm/)를 사용한다. 페이지 하단의 **HTML 저장**으로 내려받은 파일은 인터넷 없이 열 수 있다. 기본 차트와 수치는 HTML 본문에 들어 있으며, 스크립트 실행이 제한된 브라우저에서도 **전체 데이터 표**를 펼쳐 모든 기간·자치구·역세권 기준의 수치를 볼 수 있다.

## 보고서만 다시 만들기

저장소 최상위에서 다음 명령을 실행한다. Python 3.10 이상에서 표준 라이브러리만 사용한다. 저장소에 포함된 뉴스·시계열 집계와 거래별 SHAP·예측 CSV가 필요하다.

```sh
python report/extension_content.py
python report/build_report.py --output docs/index.html
```

- `template.html`에서 한국어 설명, 화면 배치와 필터 동작을 편집한다.
- `snapshot.json`에는 모델·기간·자치구·거리 기준별 집계와 10건 단위 고가 후보 집계가 들어 있다. 기간을 바꾸면 해당 기간의 표본 수와 지표가 함께 바뀐다.
- `docs/index.html`은 HTML·스타일·스크립트·집계를 모두 포함한다. 별도 서버나 패키지 설치 없이 파일을 열 수 있다.

## 분석을 다시 실행한 후 갱신하기

아래 명령은 `project`의 분석 결과에서 스냅샷과 보고서를 함께 생성한다. 새 원자료를 분석했다면 [분석 재현 순서](../README.md)에 따라 모형 평가와 10% 경계 검산을 먼저 마친다. 표본 기간이나 모델이 바뀌면 보고서의 해석 문장도 새 결과에 맞춰 검토한다.

```sh
python report/build_report.py --project project --output docs/index.html
```

GitHub Pages는 `main` 브랜치의 `docs/`를 게시한다. 수정한 원본과 생성된 HTML을 함께 커밋하면 공개 페이지에도 반영된다.

## 최종 서면 보고서

`docs/downloads/report.docx`와 `report.pdf`는 기획안 목차를 따른 최종 보고서다(LightGBM 기준). 3장 EDA는 신민서가 작성한 원고에 수집일(12월 8일)·역거리 상관(−0.18)·금리 인상 시기·LightGBM 선정 근거 문장을 바로잡아 넣었다. 12월 13일에는 위키백과 "Signs of AI writing" 기준으로 본문을 다시 읽고 굵은 글씨 남용과 근거 없는 해석 문장(…을 보여 준다, …신호다, …편이 현실적이다 등)을 사실 서술로 바꿨다. 본문 수치는 `project/`의 결과 파일에서 옮겼고 출처 파일은 보고서 부록에 있다.

```sh
cd report/final
npm install
python figs.py ../.. figs
node build.js ../.. ../../docs/downloads/report.docx
```

`build.js`가 만든 파일은 목차 필드가 비어 있다. Word에서 열어 목차를 갱신한 뒤 PDF로 저장한다.
