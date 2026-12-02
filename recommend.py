"""질문 -> (LLM 파싱) -> 하이브리드 검색 -> (LLM 답변). CLI 와 앱이 함께 쓰는 핵심 로직.

LLM 이 안 될 때(무료 한도, 키 없음 등)에도 앱이 멈추지 않도록 단계별로 대체 동작을 합니다.
  - 파싱 실패 + 영어 질문  : 필터 없이 원문으로 검색
  - 파싱 실패 + 한국어 질문: 영어 전용 임베딩이라 검색이 의미 없으므로 안내만 반환
  - 답변 생성 실패         : 검색 결과(카드)만 반환
"""
import json
import re
from dataclasses import asdict, dataclass, field

import llm
import watch as watchlib
from ask import ANSWER_SYSTEM, format_context   # 답변 프롬프트/컨텍스트 포맷은 ask.py 와 공유
from search import Filters, parse_query
from dialogue import MAX_TURNS, Turn, parse_turn

WATCH_RULE = (
    "\nEach result may include a 'Where to watch' line. When it does, briefly tell the user where each "
    "recommended movie can be watched (prefer subscription streaming, otherwise rent/buy). "
    "Use ONLY the services listed there; if none are listed, say the availability is unknown. "
    "Never invent services."
)


def context_with_watch(results: list[dict], watch: dict) -> str:
    """ask.format_context 의 각 영화 블록 끝에 시청 정보 한 줄을 붙인다."""
    blocks = []
    for i, r in enumerate(results, 1):
        base = format_context([r]).replace("[1]", f"[{i}]", 1)
        blocks.append(base + "\n" + watchlib.summarize(watch.get(r["id"])))
    return "\n\n".join(blocks)

HANGUL = re.compile(r"[가-힣]")


@dataclass
class Recommendation:
    question: str
    query: str = ""                                   # 실제 검색에 쓴 영어 검색어
    filters: Filters = field(default_factory=Filters)
    results: list[dict] = field(default_factory=list)
    answer: str = ""
    notes: list[str] = field(default_factory=list)    # 사용자에게 보여줄 안내(대체 동작 등)
    watch: dict= field(default_factory=dict)      # TMDB id -> 시청 정보(조회 실패면 None)
    seed: dict | None = None                          # '비슷한 영화' 요청의 기준 영화 {'id','title','year'}


def _filters_text(f: Filters) -> str:
    d = {k: v for k, v in asdict(f).items() if v not in (None, [], "")}
    return json.dumps(d, ensure_ascii=False) if d else ""


def recommend(question: str, searcher, k: int = 5, quality: float = 0.3,
              answer: bool = True, generate_fn=None, watch: bool = True,
              history: list[dict] | None = None) -> Recommendation:
    """history: 이전 턴 목록(오래된 순). 항목 형식은 dialogue.py 참고.
    후속 질문("더 어두운 분위기로", "2번이랑 비슷한 걸로", "다른 건?")은 history 로 해석한다."""
    gen = generate_fn or llm.generate
    rec = Recommendation(question=question)
    history = (history or [])[-MAX_TURNS:]

    if history:
        turn = parse_turn(question, history, gen)
    else:
        q, f = parse_query(question, gen)
        turn = Turn(q, f)
    query, filters = turn.query, turn.filters

    # 해석 실패는 (원문, 빈 필터)로 돌아온다. 한국어 원문이 그대로면 번역 실패다.
    if HANGUL.search(question) and query == question:
        rec.notes.append(
            "한국어 질문을 영어로 바꾸지 못했어요 (LLM 연결 실패 또는 무료 한도 초과). "
            "지금은 영어로 질문해 주세요."
        )
        return rec

    shown = (history[-1].get("shown") or []) if history else []
    seed = shown[turn.similar_to - 1] if turn.similar_to else None
    if seed is None and turn.more and history and history[-1].get("seed"):
        seed = history[-1]["seed"]          # '비슷한 영화' 다음의 '다른 건?'은 같은 기준 영화로 더 찾는다
    # '다른 건?'은 최근 턴들에서 이미 보여준 영화를 모두 제외한다
    exclude = {m["id"] for h in history for m in (h.get("shown") or [])} if turn.more else set()

    rec.filters, rec.seed = filters, seed
    if seed:
        rec.query = f"similar to {seed['title']} ({seed['year']})"
        rec.results = searcher.search_similar(seed["id"], filters, k=k, quality=quality, exclude_ids=exclude)
    else:
        rec.query = query
        rec.results = searcher.search(query, filters, k=k, quality=quality, exclude_ids=exclude)
    if not rec.results:
        rec.notes.append("조건에 맞는 영화를 찾지 못했어요. 연도, 평점, 장르 조건을 줄여서 다시 물어봐 주세요.")
        return rec

    if watch and watchlib.enabled():
        rec.watch = watchlib.fetch_many([r["id"] for r in rec.results])

    if answer:
        try:
            ctx = context_with_watch(rec.results, rec.watch) if rec.watch else format_context(rec.results)
            ref = ""
            if seed:
                try:
                    ov = str(searcher.by_id.loc[seed["id"]]["overview"])[:300]
                    ref = f"Reference movie (the user wants movies similar to it): {seed['title']} ({seed['year']}) - {ov}\n"
                except Exception:  # noqa: BLE001
                    ref = f"Reference movie (the user wants movies similar to it): {seed['title']} ({seed['year']})\n"
            ft = _filters_text(filters)
            rec.answer = gen(
                ANSWER_SYSTEM + (WATCH_RULE if rec.watch else ""),
                f"Question: {question}\nInterpreted request (English): {rec.query}\n"
                + (f"Filters applied: {ft}\n" if ft else "")
                + ref
                + f"\nSearch results:\n{ctx}",
                2048,
            )
        except Exception:  # noqa: BLE001
            rec.notes.append("추천 설명을 만들지 못해 검색 결과만 보여드려요 (LLM 한도 또는 오류).")
    return rec
