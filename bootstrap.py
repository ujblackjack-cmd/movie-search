"""배포 환경용: 인덱스 파일이 없으면 Hugging Face 비공개 데이터셋에서 내려받는다.

로컬에서는 build_corpus.py / build_index.py 가 만든 artifacts/ 가 이미 있으므로 아무것도 하지 않습니다.

필요한 환경변수(배포 시 Streamlit secrets):
    INDEX_REPO   예) 사용자명/movie-rag-index   (upload_index.py 로 올린 데이터셋)
    HF_TOKEN     그 데이터셋을 읽을 수 있는 토큰
"""
import os

import config as C


def required_files() -> list:
    return [C.CORPUS_PATH, C.BM25_PATH, C.CHROMA_DIR / "chroma.sqlite3"]


def ensure_index() -> None:
    if all(p.exists() for p in required_files()):
        return
    repo = os.getenv("INDEX_REPO")
    if not repo:
        raise FileNotFoundError(
            "검색 인덱스(artifacts/)가 없고 INDEX_REPO 도 설정되지 않았어요. "
            "로컬이라면 build_corpus.py 와 build_index.py 를 먼저 실행하고, "
            "배포 환경이라면 secrets 에 INDEX_REPO 와 HF_TOKEN 을 넣어 주세요."
        )
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(C.OUT_DIR),
        token=os.getenv("HF_TOKEN"),
        # 현재 임베딩 모델의 인덱스와 코퍼스만 받는다 (다른 모델 인덱스는 받지 않음)
        allow_patterns=["corpus.parquet", f"{C.INDEX_DIR.name}/**"],
    )
    missing = [str(p) for p in required_files() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{repo} 에서 받았지만 필요한 파일이 없어요: {missing}. "
            f"upload_index.py 를 같은 EMBED_MODEL({C.EMBED_MODEL}) 설정으로 실행했는지 확인하세요."
        )