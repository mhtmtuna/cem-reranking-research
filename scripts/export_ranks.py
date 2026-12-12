"""Write compact rank tables (results/ranks/) from the full retrieval/reranking output.

Run after scripts/run_reranking.py. The tables hold only query ids, ranks and
attack scores, so they can be published while the large JSONL files that embed
corpus text stay out of version control.

    python scripts/export_ranks.py                 # every run of every dataset
    python scripts/export_ranks.py --dataset fiqa --run-name main_q100_1250x30_t5_seed45
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import read_jsonl
from src.ranks import RankRow, ranks_path, write_ranks
from src.utils import load_yaml


def export(results: Path, dataset: str, run: str, experiment: str) -> Path | None:
    retrieval_path = results / "retrieval" / dataset / run / f"{experiment}.jsonl"
    if not retrieval_path.exists():
        return None
    reranked = load_yaml(ROOT / "experiments" / f"{experiment}.yaml").get("rerank", False)
    reranking_path = results / "reranking" / dataset / run / f"{experiment}.jsonl"
    if reranked and not reranking_path.exists():
        print(f"skip {dataset}/{run}/{experiment}: reranking output is missing")
        return None
    reranking = (
        {row["query_id"]: row for row in read_jsonl(reranking_path)} if reranked else {}
    )
    rows = []
    for row in read_jsonl(retrieval_path):
        ce = reranking.get(row["query_id"], {})
        rows.append(
            RankRow(
                query_id=row["query_id"],
                pre_rank=row["pre_rank"],
                post_rank=ce.get("post_rank"),
                reranked=bool(reranked),
                attack_bi_score=row.get("attack_bi_score"),
                attack_ce_score=ce.get("attack_ce_score"),
            )
        )
    target = ranks_path(results, dataset, run, experiment)
    write_ranks(target, rows)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None, help="default: every dataset")
    parser.add_argument("--run-name", default=None, help="default: every run; '.' is the legacy pilot")
    args = parser.parse_args()
    results = ROOT / "results"
    retrieval = results / "retrieval"
    datasets = [args.dataset] if args.dataset else sorted(p.name for p in retrieval.iterdir() if p.is_dir())
    for dataset in datasets:
        root = retrieval / dataset
        runs = [args.run_name] if args.run_name else ["."] + sorted(p.name for p in root.iterdir() if p.is_dir())
        for run in runs:
            for path in sorted((root / run).glob("*.jsonl")):
                written = export(results, dataset, run, path.stem)
                if written:
                    print(f"Wrote {written.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
