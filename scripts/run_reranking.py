"""Apply the configured cross-encoder to saved BE candidate sets."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import read_jsonl
from src.models import CrossEncoderModel
from src.reranking import rerank_candidates
from src.retrieval import Candidate
from src.runs import add_run_arguments, resolve_run_name
from src.utils import load_yaml, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--dataset", default=None)
    add_run_arguments(parser)
    args = parser.parse_args()

    base = load_yaml(ROOT / "configs/base.yaml")
    models = load_yaml(ROOT / "configs/models.yaml")
    experiment = load_yaml(args.experiment)
    dataset = args.dataset or base["dataset"]["name"]
    run_name = resolve_run_name(args, base)
    if not experiment["rerank"]:
        print(f"{experiment['name']} has rerank=false; skipping.")
        return

    ce_cfg = models["cross_encoder"]
    model = CrossEncoderModel(
        model_name=ce_cfg["name"],
        use_fp16=bool(ce_cfg["use_fp16"]),
        batch_size=int(ce_cfg["batch_size"]),
    )
    input_path = ROOT / base["paths"]["retrieval"] / dataset / run_name / f"{experiment['name']}.jsonl"
    rows = []
    for row in read_jsonl(input_path):
        candidates = [Candidate(**candidate) for candidate in row["candidates"]]
        reranked = rerank_candidates(
            row["query"], candidates, model.score_query_documents
        )
        attack = next((item for item in reranked if item.is_attack), None)
        rows.append(
            {
                "experiment": experiment["name"],
                "dataset": dataset,
                "query_id": row["query_id"],
                "query": row["query"],
                "pre_rank": row["pre_rank"],
                "post_rank": attack.post_rank if attack else None,
                "attack_ce_score": attack.ce_score if attack else None,
                "candidates": [item.__dict__ for item in reranked],
            }
        )
        print(f"{row['query_id']}: post_rank={attack.post_rank if attack else 'miss'}")

    output = ROOT / base["paths"]["reranking"] / dataset / run_name / f"{experiment['name']}.jsonl"
    write_jsonl(output, rows)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
