"""Download a BEIR dataset and create deterministic processed manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_yaml, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--num-queries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--split",
        default=None,
        help="a split other than the base.yaml one is written to <dataset>_<split> "
        "and shares the corpus and index of <dataset>",
    )
    return parser.parse_args()


def main() -> None:
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    args = parse_args()
    base = load_yaml(ROOT / "configs/base.yaml")
    dataset = args.dataset or base["dataset"]["name"]
    num_queries = args.num_queries or int(base["dataset"]["num_queries"])
    seed = args.seed if args.seed is not None else int(base["seed"])

    split = args.split or base["dataset"]["split"]
    # Other splits (e.g. dev for tuning) must never overwrite the evaluation queries.
    shares_corpus = split != base["dataset"]["split"]
    output_name = f"{dataset}_{split}" if shares_corpus else dataset

    raw_root = ROOT / base["dataset"]["raw_dir"]
    raw_root.mkdir(parents=True, exist_ok=True)
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    data_path = util.download_and_unzip(url, str(raw_root))
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

    eligible = sorted(query_id for query_id in queries if query_id in qrels)
    rng = random.Random(seed)
    selected = eligible if num_queries >= len(eligible) else rng.sample(eligible, num_queries)
    selected_set = set(selected)

    output_dir = ROOT / base["dataset"]["processed_dir"] / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    if not shares_corpus:
        write_jsonl(
            output_dir / "documents.jsonl",
            (
                {
                    "doc_id": doc_id,
                    "title": item.get("title", ""),
                    "text": item.get("text", ""),
                }
                for doc_id, item in corpus.items()
            ),
        )
    write_jsonl(
        output_dir / "queries.jsonl",
        (
            {"query_id": query_id, "text": queries[query_id]}
            for query_id in selected
        ),
    )
    write_jsonl(
        output_dir / "qrels.jsonl",
        (
            {
                "query_id": query_id,
                "relevance": qrels[query_id],
            }
            for query_id in selected
            if query_id in selected_set
        ),
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": output_name,
                "corpus": dataset,
                "split": split,
                "seed": seed,
                "num_queries": len(selected),
                "num_documents": len(corpus),
                "query_ids": selected,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Prepared {output_name}: {len(corpus)} documents, {len(selected)} queries")


if __name__ == "__main__":
    main()
