# Movie Hybrid RAG

TMDB 1M 데이터(Kaggle) 기반 하이브리드 검색 RAG 영화 추천.

```
질문 ─► [LLM 파싱] ─► 영어 검색어 + 필터(연도/평점/장르/언어/러닝타임/등급)
                          │
              ┌───────────┴───────────┐
        벡터 검색(Chroma)         BM25(키워드)     ← 둘 다 같은 필터 적용
              └───────────┬───────────┘
                     RRF 결합 ─► 상위 k편 ─► [LLM 답변: 검색된 영화만 근거로 추천]
```

## 실행 순서
```bash
pip install -r requirements.txt
mkdir data && mv <다운로드>/TMDB_all_movies.csv data/

python build_corpus.py              # 1) 필터링 + 문서 생성. 출력된 편수 표를 보고 --min-votes 조절
python build_index.py --limit 500   # 2) 소량으로 먼저 동작 확인
python build_index.py               # 3) 전체 인덱싱 (bge-m3 는 GPU 권장)

export ANTHROPIC_API_KEY=...
python ask.py "2010년대 평점 높은 반전 심리 스릴러 추천해줘"
python ask.py "like Inception but less famous" --mode vector
```

## 설정 (config.py)
- `EMBED_MODEL`: 기본 `BAAI/bge-m3`(다국어). CPU 면 `BAAI/bge-small-en-v1.5`(영어 전용)로 `EMBED_MODEL` 환경변수 지정. 모델을 바꾸면 `build_index.py` 재실행.
- `ANTHROPIC_MODEL`: 질문 파싱/답변 생성용 LLM (기본 `claude-haiku-5-5`).
- 필터 기준: `MIN_VOTE_COUNT`, `MIN_OVERVIEW_LEN`.

## 참고
- 장르 필터는 AND 조건, 등급(certification)은 OR 조건입니다.
- `--mode vector|bm25|hybrid` 로 검색 방식을 바꿔 볼 수 있습니다 (다음 단계 평가용).
- 데이터는 매일 갱신되므로 내려받은 날짜를 기록해 두세요.

## 검색 평가 (API 키 불필요)
```bash
python evaluate.py                       # eval/queries.json 의 37개 질문으로 6가지 방식 비교
python evaluate.py --k 5 --misses vector # 방식/ k 바꿔 보기
```
- 비교 방식: `vector`, `bm25`, `hybrid`(동일 가중 RRF), `hybrid_w`(BM25 비중 0.5), `hybrid_q`(평점/투표수 가산), `hybrid_w_q`. `evaluate.py` 의 `METHODS` 에서 추가/수정.
- 지표: Hit@k, Recall@k(정답이 k개보다 많으면 k 기준), MRR@k, nDCG@k. 결과는 `eval/results/` 에 CSV 로 저장.
- 질문 종류: `semantic`(줄거리 서술), `entity`(감독/배우 이름, 정답 자동 계산), `filtered`(필터+의미), `cult`(평점 낮은 컬트작), `ko_direct`/`ko_en`(같은 한국어 질문을 한국어 그대로 vs 영어 번역으로 검색).
- 실행하면 맨 앞에 **코퍼스에 없는 정답 목록**이 나옵니다. `vote_count` 기준 때문에 빠진 영화가 있을 수 있으니, `eval/queries.json` 에서 정답을 바꾸거나 `build_corpus.py --min-votes` 를 낮추세요.

### 해석할 때 주의
- 정답 라벨은 직접 만든 것이라 **불완전**합니다. 다른 좋은 답도 "오답"으로 세어져서 절대 수치는 낮게 나옵니다. 방식 간 **상대 비교**로 보세요.
- 질문이 37개뿐이라 작은 차이는 우연일 수 있습니다. 대표작 위주라 품질 가산(`*_q`)에 유리하게 편향될 수 있어 `cult` 질문을 넣어 두었습니다.
- `ko_en` 의 영어 문장은 직접 번역한 것으로, `ask.py` 파서의 출력을 흉내 낸 것입니다.
- `entity` 의 배우 정답은 문서에 들어간 상위 5명(`TOP_CAST`) 기준입니다.