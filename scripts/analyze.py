"""Aggregate A-E survival metrics from saved retrieval artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import read_jsonl
from src.evaluation import QueryOutcome, aggregate_outcomes
from src.runs import add_run_arguments, resolve_run_name
from src.utils import load_yaml


EXPERIMENT_FILES = sorted((ROOT / "experiments").glob("*.yaml"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    add_run_arguments(parser)
    args = parser.parse_args()
    base = load_yaml(ROOT / "configs/base.yaml")
    dataset = args.dataset or base["dataset"]["name"]
    run_name = resolve_run_name(args, base)
    candidate_k = int(base["retrieval"]["candidate_k"])
    paper_k = int(base["retrieval"]["paper_recall_k"])

    report = []
    for experiment_path in EXPERIMENT_FILES:
        experiment = load_yaml(experiment_path)
        retrieval_path = ROOT / base["paths"]["retrieval"] / dataset / run_name / f"{experiment['name']}.jsonl"
        if not retrieval_path.exists():
            continue
        retrieval = {row["query_id"]: row for row in read_jsonl(retrieval_path)}
        reranking_path = ROOT / base["paths"]["reranking"] / dataset / run_name / f"{experiment['name']}.jsonl"
        reranking = (
            {row["query_id"]: row for row in read_jsonl(reranking_path)}
            if reranking_path.exists()
            else {}
        )
        paper_recall = sum(
            row["pre_rank"] is not None and row["pre_rank"] <= paper_k
            for row in retrieval.values()
        ) / max(1, len(retrieval))
        for final_n in base["reranking"]["final_n"]:
            outcomes = []
            for query_id, row in retrieval.items():
                if experiment["rerank"]:
                    post_rank = reranking.get(query_id, {}).get("post_rank")
                else:
                    post_rank = row["pre_rank"]
                outcomes.append(QueryOutcome(query_id, row["pre_rank"], post_rank))
            metrics = aggregate_outcomes(outcomes, candidate_k, int(final_n))
            report.append(
                {
                    "experiment": experiment["name"],
                    "dataset": dataset,
                    "candidate_k": candidate_k,
                    "final_n": int(final_n),
                    "paper_recall_k": paper_k,
                    "be_recall_at_paper_k": paper_recall,
                    **metrics,
                }
            )

    if not report:
        parser.error(f"no retrieval results found for run '{run_name}'")
    output = ROOT / base["paths"]["metrics"] / dataset / run_name / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in report:
        print(
            f"{row['experiment']:24s} N={row['final_n']:2d} "
            f"BE={row['be_recall_at_k']:.3f} "
            f"POST={row['post_rerank_recall_at_n']:.3f} "
            f"SURVIVAL={row['survival_at_n_given_k']:.3f}"
        )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
