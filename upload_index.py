"""로컬 인덱스를 Hugging Face 비공개 데이터셋으로 올린다 (배포 준비용, 처음 한 번만).

    1) huggingface.co 계정에서 '쓰기' 권한 토큰을 발급
    2) $env:HF_TOKEN="쓰기_토큰"
    3) python upload_index.py 사용자명/movie-rag-index

올라가는 것: artifacts/corpus.parquet 과 현재 EMBED_MODEL 의 인덱스 폴더(artifacts/<모델명>/) 뿐입니다.
(다른 모델 인덱스, data/, .env 는 올라가지 않습니다.) 저장소는 비공개로 만들어집니다.
"""
import os
import sys

import config as C
from bootstrap import required_files


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("사용법: python upload_index.py 사용자명/저장소이름")
    repo = sys.argv[1]
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN 환경변수(쓰기 권한 토큰)가 필요해요.")
    missing = [str(p) for p in required_files() if not p.exists()]
    if missing:
        sys.exit(f"올릴 파일이 없어요: {missing}\nbuild_corpus.py / build_index.py 를 먼저 실행하세요.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(C.OUT_DIR),
        allow_patterns=["corpus.parquet", f"{C.INDEX_DIR.name}/**"],
        commit_message=f"index: {C.EMBED_MODEL}",
    )
    print(f"완료: {repo} (비공개 데이터셋)  / 모델 {C.EMBED_MODEL}")
    print("배포 secrets 에 INDEX_REPO 로 이 이름을, HF_TOKEN 으로 '읽기' 토큰을 넣으세요.")


if __name__ == "__main__":
    main()