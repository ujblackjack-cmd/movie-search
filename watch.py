"""한국(KR) 시청 가능 정보: TMDB Watch Providers API (데이터 제공: JustWatch).

    환경변수 TMDB_API_KEY   v3 API 키, 또는 v4 'API Read Access Token'(eyJ... 로 시작)
    환경변수 WATCH_REGION   기본 KR

주의: JustWatch 출처 표기가 필수입니다(앱 화면에 표시). 가용 정보는 실제와 다를 수 있습니다.
조회 결과는 TTL_SEC 동안 메모리에 캐시합니다 (같은 영화를 반복 조회하지 않도록).
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import config  # noqa: F401  (.env 를 읽어 환경변수로 등록하기 위해 필요)

API = "https://api.themoviedb.org/3"
REGION = os.getenv("WATCH_REGION", "KR")
TTL_SEC = 12 * 3600
KINDS = ("flatrate", "free", "ads", "rent", "buy")
_LABEL = {"flatrate": "subscription streaming", "free": "free", "ads": "free with ads",
          "rent": "rent", "buy": "buy"}

_cache: dict[tuple[int, str], tuple[float, dict]] = {}
_lock = threading.Lock()


def _key() -> str:
    return os.getenv("TMDB_API_KEY", "").strip()


def enabled() -> bool:
    return bool(_key())


def _auth() -> tuple[dict, dict]:
    key = _key()
    if key.startswith("eyJ"):                      # v4 Read Access Token (JWT)
        return {"Authorization": f"Bearer {key}"}, {}
    return {}, {"api_key": key}                    # v3 API key


def fetch_one(tmdb_id: int, region: str = REGION, timeout: float = 4.0) -> dict | None:
    """성공하면 {'link', 'flatrate', 'free', 'ads', 'rent', 'buy'} (각각 서비스 이름 목록),
    조회 실패(키 오류, 네트워크 등)면 None. 해당 국가 정보가 없으면 목록이 모두 빈 dict."""
    ck = (int(tmdb_id), region)
    now = time.time()
    with _lock:
        hit = _cache.get(ck)
        if hit and now - hit[0] < TTL_SEC:
            return hit[1]
    headers, params = _auth()
    try:
        r = requests.get(f"{API}/movie/{int(tmdb_id)}/watch/providers",
                         headers=headers, params=params, timeout=timeout)
        r.raise_for_status()
        reg = (r.json().get("results") or {}).get(region) or {}
    except Exception:  # noqa: BLE001  (실패는 캐시하지 않아 다음에 다시 시도)
        return None
    info: dict = {"link": reg.get("link")}
    for kind in KINDS:
        seen, names = set(), []
        for p in sorted(reg.get(kind) or [], key=lambda p: p.get("display_priority", 999)):
            name = p.get("provider_name")
            if name and name not in seen:
                seen.add(name)
                names.append(name)
        info[kind] = _drop_ad_tiers(names)
    with _lock:
        _cache[ck] = (now, info)
    return info

def _drop_ad_tiers(names: list[str]) -> list[str]:
    """'Netflix Standard with Ads' 처럼 같은 서비스의 광고형 요금제 항목은 기본 서비스가 있으면 합친다."""
    return [n for n in names
            if not (n.endswith(" with Ads") and any(o != n and n.startswith(o) for o in names))]

def fetch_many(ids: list[int], region: str = REGION) -> dict[int, dict | None]:
    with ThreadPoolExecutor(max_workers=5) as ex:
        return dict(zip(ids, ex.map(lambda i: fetch_one(i, region), ids)))


def summarize(info: dict | None, region: str = REGION) -> str:
    """LLM 컨텍스트용 한 줄 요약 (영어)."""
    if info is None:
        return f"Where to watch ({region}): unknown (lookup failed)"
    parts = [f"{_LABEL[k]}: {', '.join(info[k])}" for k in KINDS if info.get(k)]
    return f"Where to watch ({region}): " + ("; ".join(parts) if parts else "no services listed")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                