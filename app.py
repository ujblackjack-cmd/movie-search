"""Streamlit 영화 추천 채팅 앱:  streamlit run app.py"""
import time

import streamlit as st

from recommend import recommend
from search import Filters, HybridSearcher

MAX_QUESTIONS = 30     # 세션당 질문 상한 (무료 LLM 한도 보호)
MIN_GAP_SEC = 3        # 연속 질문 최소 간격(초)
MAX_CHARS = 300        # 질문 최대 길이
POSTER = "https://image.tmdb.org/t/p/w342"
EXAMPLES = [
    "2010년대 평점 높은 반전 심리 스릴러",
    "꿈과 현실이 뒤섞이는 영화 추천해줘",
    "Christopher Nolan 영화",
    "봉준호 감독처럼 사회를 풍자하는 한국 영화",
]

st.set_page_config(page_title="Movie Chat", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="검색 엔진을 불러오는 중... (처음 한 번만 오래 걸려요)")
def get_searcher():
    return HybridSearcher()


ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("n_q", 0)
ss.setdefault("last_t", 0.0)
ss.setdefault("pending", None)


def set_pending(q: str):
    ss.pending = q


def filter_chips(f: Filters) -> list[str]:
    chips = []
    if f.year_min and f.year_max:
        chips.append(f"{f.year_min}–{f.year_max}")
    elif f.year_min:
        chips.append(f"{f.year_min}년 이후")
    elif f.year_max:
        chips.append(f"{f.year_max}년 이전")
    if f.min_rating:
        chips.append(f"평점 ≥ {f.min_rating:g}")
    chips += list(f.genres)
    if f.language:
        chips.append(f"원어 {f.language}")
    if f.min_runtime:
        chips.append(f"{f.min_runtime}분 이상")
    if f.max_runtime:
        chips.append(f"{f.max_runtime}분 이하")
    if f.certification:
        chips.append("등급 " + "/".join(f.certification))
    return chips


def poster_url(r: dict):
    p = r.get("poster_path")
    return POSTER + p if isinstance(p, str) and p.startswith("/") else None


def render_cards(results: list[dict]):
    for start in range(0, len(results), 5):
        cols = st.columns(5)
        for col, r in zip(cols, results[start:start + 5]):
            with col:
                url = poster_url(r)
                if url:
                    st.image(url)
                st.markdown(f"**{r['title']}** ({r['year']})")
                rating = f"⭐ {r['rating']:.1f}" if r.get("rating") else ""
                st.caption(" · ".join(x for x in (rating, str(r.get("genres") or "")) if x))
                with st.expander("줄거리"):
                    st.write(r.get("overview") or "")
                    if r.get("director"):
                        st.caption(f"감독: {r['director']}")
                    if r.get("imdb_id"):
                        st.markdown(f"[IMDb](https://www.imdb.com/title/{r['imdb_id']}/)")


def render_assistant(m: dict):
    for n in m.get("notes", []):
        st.warning(n)
    if m.get("query"):
        chips = m.get("chips") or ["조건 없음"]
        st.caption("🔎 " + " · ".join(chips) + f"  |  검색어: {m['query']}")
    if m.get("answer"):
        st.markdown(m["answer"])
    if m.get("results"):
        render_cards(m["results"])


def check_limits(q: str):
    if len(q) > MAX_CHARS:
        return f"질문은 {MAX_CHARS}자 이내로 써 주세요."
    if ss.n_q >= MAX_QUESTIONS:
        return f"이 세션의 질문 한도({MAX_QUESTIONS}개)에 도달했어요."
    if time.time() - ss.last_t < MIN_GAP_SEC:
        return "잠시 후에 다시 질문해 주세요."
    return None


# ------------------------------------------------------------------ 사이드바
with st.sidebar:
    st.header("🎬 Movie Chat")
    quality = st.slider(
        "평점·인지도 반영", 0.0, 0.5, 0.3, 0.05,
        help="0이면 끄고 줄거리 유사도와 키워드만 봅니다. 숨은 영화나 B급을 찾을 땐 0으로.",
    )
    k = st.slider("추천 개수", 3, 10, 5)
    use_answer = st.toggle("AI 추천 설명 생성", value=True,
                           help="끄면 LLM 호출이 질문 해석 1번으로 줄고, 영화 카드만 보여줘요.")
    if st.button("대화 지우기"):
        ss.messages = []
        st.rerun()
    st.divider()
    st.caption("질문은 Google Gemini API로 전송됩니다. 무료 티어 요청은 Google 제품 개선에 "
               "쓰일 수 있으니 개인정보는 입력하지 마세요.")
    st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")

# ------------------------------------------------------------------ 본문
st.title("🎬 영화 추천 챗봇")
st.caption("줄거리·분위기·감독·연도·평점 조건으로 물어보세요. 한국어와 영어 모두 됩니다.")

with st.spinner("검색 엔진을 준비하는 중..."):
    searcher = get_searcher()

if not ss.messages:
    st.write("이런 질문으로 시작해 보세요:")
    for ex in EXAMPLES:
        st.button(ex, on_click=set_pending, args=(ex,))

for m in ss.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.write(m["content"])
        else:
            render_assistant(m)

prompt = st.chat_input("영화 취향을 말해 주세요 (예: 2010년대 평점 높은 반전 스릴러)")
if ss.pending:
    prompt, ss.pending = ss.pending, None

if prompt:
    prompt = prompt.strip()
    with st.chat_message("user"):
        st.write(prompt)
    err = check_limits(prompt)
    if err:
        with st.chat_message("assistant"):
            st.warning(err)
    else:
        ss.n_q += 1
        ss.last_t = time.time()
        ss.messages.append({"role": "user", "content": prompt})
        with st.chat_message("assistant"):
            with st.spinner("영화를 찾는 중..."):
                rec = recommend(prompt, searcher, k=k, quality=quality, answer=use_answer)
            msg = {"role": "assistant", "notes": rec.notes, "query": rec.query,
                   "chips": filter_chips(rec.filters), "answer": rec.answer,
                   "results": rec.results}
            render_assistant(msg)
        ss.messages.append(msg)