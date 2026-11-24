"""평가 결과 폴더를 같은 기준으로 비교 (API 키/모델 로딩 불필요, CSV 만 읽음).

    python compare_runs.py eval/results eval/results_bge-small-en eval/results_bge-small-en-prefix
    python compare_runs.py eval/results eval/results_bge-base-en --method hybrid

첫 번째 폴더가 기준선입니다. 기본으로 ko_direct 는 뺍니다. 운영(ask.py/앱)에서는 한국어 질문을
영어로 번역해서 검색하므로 ko_en 이 실제 경로이고, 영어 전용 모델은 ko_direct 에서 구조적으로 0점이라
비교를 왜곡하기 때문입니다.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="evaluate.py --out 폴더들 (첫 번째가 기준선)")
    ap.add_argument("--method", default="hybrid_q", help="카테고리별/질문별 비교에 쓸 방식")
    ap.add_argument("--exclude", default="ko_direct", help="뺄 카테고리(쉼표 구분). 없으면 ''")
    args = ap.parse_args()

    exclude = [c for c in args.exclude.split(",") if c]
    runs = {}
    for d in args.dirs:
        df = pd.read_csv(Path(d) / "per_query.csv")
        runs[Path(d).name] = df[~df["category"].isin(exclude)]
    names = list(runs)

    n_q = {k: v[v["method"] == args.method]["id"].nunique() for k, v in runs.items()}
    print(f"제외 카테고리: {exclude or '없음'} | 기준선: {names[0]} | 질문 수: {n_q}\n")

    for metric in ("hit", "mrr", "ndcg"):
        tbl = pd.DataFrame({k: v.groupby("method")[metric].mean() for k, v in runs.items()})
        print(f"=== {metric.upper()}@10  (방식 x 실험) ===")
        print(tbl.round(3).to_string(), "\n")

    for metric in ("mrr", "hit"):
        tbl = pd.DataFrame({
            k: v[v["method"] == args.method].groupby("category")[metric].mean()
            for k, v in runs.items()
        })
        print(f"=== 카테고리별 {metric.upper()}  ({args.method}) ===")
        print(tbl.round(3).to_string(), "\n")

    base = runs[names[0]]
    b = base[base["method"] == args.method].set_index(["id", "category"])
    for k in names[1:]:
        o = runs[k]
        o = o[o["method"] == args.method].set_index(["id", "category"])
        j = b[["hit", "query"]].join(o["hit"].rename("hit_other"), how="inner")
        lost = j[(j["hit"] == 1) & (j["hit_other"] == 0)]
        gained = j[(j["hit"] == 0) & (j["hit_other"] == 1)]
        print(f"=== {names[0]} 대비 {k} ({args.method}): 못 찾게 된 질문 {len(lost)}건, "
              f"새로 찾은 질문 {len(gained)}건 (비교 {len(j)}건) ===")
        for (qid, cat), r in lost.iterrows():
            print(f"  - 잃음 [{qid}/{cat}] {r['query'][:70]}")
        for (qid, cat), r in gained.iterrows():
            print(f"  + 얻음 [{qid}/{cat}] {r['query'][:70]}")
        print()


if __name__ == "__main__":
    main()