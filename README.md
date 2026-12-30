# 4-2 정보 추출과 감성 사전

한국어·영어 텍스트에서 형식 정보를 추출하고 영어 영화 리뷰의 감성을 사전 기반으로 분류합니다.

## 설치 및 실행

Python 3.10 이상을 사용합니다. 프로젝트 루트에서 실행합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
mkdir -p local_data
curl -fL https://raw.githubusercontent.com/jeffreybreen/twitter-sentiment-analysis-tutorial-201107/master/data/opinion-lexicon-English/positive-words.txt -o local_data/positive.txt
curl -fL https://raw.githubusercontent.com/jeffreybreen/twitter-sentiment-analysis-tutorial-201107/master/data/opinion-lexicon-English/negative-words.txt -o local_data/negative.txt
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip -o local_data/reviews.zip
unzip -q local_data/reviews.zip -d local_data
python -m src.main local_data --text "2024년 1월 15일에 1억 2천만원을 지급. It is not very good."
python -m src.main local_data --reviews local_data/movie_reviews
```

사용 감성 사전은 Hu & Liu Opinion Lexicon, 테스트 리뷰는 NLTK movie_reviews입니다.

## 실험 결과와 한계

60개 평가 문장에서 패턴별 정밀도는 1.00입니다. 금액 재현율은 13/14, 나머지 패턴은 10/11입니다. 달러 금액의 소수부는 두 자리 문자열로 보존합니다. 실패 5개는 각각 이메일의 인용된 로컬 파트, 전화번호의 국제 접두사, 영문 날짜, 금액의 영문 통화 코드, 스킴 없는 URL입니다. 긍정과 부정 각 100개 리뷰의 평가에서 규칙 사용 전 정확도 70.0%·macro-F1 0.6999, 사용 후 72.0%·0.7197이었습니다. 동점은 적용 전 5건, 적용 후 4건이며 부정으로 분류했습니다. 오분류 56건은 [결과 JSON](outputs/results.json)의 ID로 조회할 수 있습니다. [오차 유형 분석](ANALYSIS.md)

[학습 노트](doc/학습_가이드.md) · [교차 검증 기록](PROJECT_REVIEW.md)
