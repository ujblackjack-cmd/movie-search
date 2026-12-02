"""멀티턴 대화: 후속 질문을 (영어 검색어 + 필터 + 참조 영화 + 더보기 여부) 로 해석한다.

history 항목 (오래된 순):
    {"question": str, "query": str, "filters": dict,
     "shown": [{"id": int, "title": str, "year": int}, ...]}      # 그 턴에 보여준 영화(번호 순)

LLM 호출은 한 번(질문 해석)뿐이라 단일 턴과 호출 횟수가 같습니다.
"""
import json
from dataclasses import dataclass, field

from search import TMDB_GENRES, Filters, parse_query

MAX_TURNS = 3   # 해석에 넘기는 이전 턴 수 (토큰 절약)

TURN_SYSTEM = f"""You help a movie-search chatbot understand the user's LATEST message in the context of the conversation.
You receive the previous turns. Each turn has the user's message, the English search query and filters that were used, and the numbered list of movies that were shown.

Output ONLY a JSON object:
{{"query_en": str,
  "filters": {{"year_min": int|null, "year_max": int|null, "min_rating": float|null, "genres": [str],
              "language": str|null, "min_runtime": int|null, "max_runtime": int|null, "certification": [str]}},
  "similar_to": int|null, "more": bool}}

Decide what the latest message does:
1. REFINES the previous request (changes or adds a condition such as mood, country, year, rating, length): keep the previous query_en and filters, then apply the change. Rewrite query_en so it includes the new mood/theme; replace only the filters that changed.
2. asks for MORE or DIFFERENT results for the same request ("others?", "show more"): same query_en and filters, "more": true.
3. asks for movies SIMILAR to one that was shown (by number like "#2" / "the second one", or by title): "similar_to" = its 1-based number in the MOST RECENT numbered list. Put only conditions stated in the latest message into filters; query_en may be empty.
4. is a NEW request unrelated to the earlier ones: ignore previous conditions and parse it on its own.

Field rules: genres only from {TMDB_GENRES}; language is the ISO 639-1 code of the film's ORIGINAL language and only if requested; min_rating is on a 0-10 scale and only if a quality bar is stated; decades expand to year_min/year_max; certification values are G, PG, PG-13, R, NC-17, NR. query_en is English, keeps person and film names in their original spelling, and never contains words about ratings, years or runtime (those belong in filters). Use null / [] / false when not applicable. Never invent constraints.

Examples:
Previous: user "Korean movies that satirize society", query "Korean films satirizing society", filters {{"language":"ko"}}, shown 1. Parasite (2019) 2. Memories of Murder (2003)
Latest: "더 어두운 분위기로"
-> {{"query_en":"dark, bleak Korean films satirizing society","filters":{{"language":"ko"}},"similar_to":null,"more":false}}
Latest: "2번이랑 비슷한데 평점 8 이상"
-> {{"query_en":"","filters":{{"min_rating":8}},"similar_to":2,"more":false}}
Latest: "다른 건 없어?"
-> {{"query_en":"Korean films satirizing society","filters":{{"language":"ko"}},"similar_to":null,"more":true}}
Latest: "2010년대 평점 높은 반전 스릴러"
-> {{"query_en":"thriller with a plot twist","filters":{{"year_min":2010,"year_max":2019,"min_rating":7.5,"genres":["Thriller"]}},"similar_to":null,"more":false}}"""


@dataclass
class Turn:
    query: str
    filters: Filters = field(default_factory=Filters)
    similar_to: int | None = None     # 직전 턴에 보여준 영화 번호(1부터)
    more: bool = False                # '다른 것도' 요청: 직전 턴에 보여준 영화는 제외


def format_history(history: list[dict]) -> str:
    blocks = []
    for n, h in enumerate(history, 1):
        f = {k: v for k, v in (h.get("filters") or {}).items() if v not in (None, [], "")}
        shown = " ".join(f"{i}. {m['title']} ({m['year']})" for i, m in enumerate(h.get("shown") or [], 1))
        blocks.append(
            f"[Turn {n}]\nUser: {h.get('question', '')}\nSearch query: {h.get('query') or ''}\n"
            f"Filters: {json.dumps(f, ensure_ascii=False)}\nMovies shown: {shown}"
        )
    return "\n\n".join(blocks)


def parse_turn(question: str, history: list[dict], generate_fn) -> Turn:
    """generate_fn(system, user, max_tokens) -> str.
    LLM 호출 자체가 실패하면 재시도 없이 (원문, 필터 없음)으로 돌아가고(한도 초과 때 대기 시간을 두 배로 만들지 않기 위해),
    응답은 왔는데 JSON 이 깨진 경우에만 단일 턴 해석으로 한 번 더 시도한다."""
    user = f"Previous turns:\n{format_history(history)}\n\nLatest message: {question}"
    try:
        text = generate_fn(TURN_SYSTEM, user, 1024)
    except Exception as e:  # noqa: BLE001
        print(f"[parse_turn LLM 실패: {e}]")
        return Turn(question)
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
        f = data.get("filters") or {}
        genres = [g for g in (f.get("genres") or []) if g in TMDB_GENRES]
        filters = Filters(
            year_min=f.get("year_min"), year_max=f.get("year_max"), min_rating=f.get("min_rating"),
            genres=genres, language=f.get("language"), min_runtime=f.get("min_runtime"),
            max_runtime=f.get("max_runtime"), certification=f.get("certification") or [],
        )
        n_shown = len(history[-1].get("shown") or [])
        sim = data.get("similar_to")
        sim = sim if isinstance(sim, int) and not isinstance(sim, bool) and 1 <= sim <= n_shown else None
        more = bool(data.get("more"))
        prev = history[-1]
        query = (data.get("query_en") or "").strip()
        if not query and sim is None:
            # 모델이 query_en 을 비워 두면 원문(한국어)으로 검색하지 않고 이전 턴의 검색어를 이어받는다
            prev_q = prev.get("query") or ""
            query = (prev_q if more else "") or " ".join(genres) or prev_q or question
        if more and filters.is_empty():
            keep = {k: v for k, v in (prev.get("filters") or {}).items() if k in Filters.__dataclass_fields__}
            filters = Filters(**keep)
        return Turn(query, filters, sim, more)
    except Exception as e:  # noqa: BLE001
        print(f"[parse_turn 폴백: {e}]")
        q, f = parse_query(question, generate_fn)
        return Turn(q, f)