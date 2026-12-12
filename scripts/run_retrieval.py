"""Insert each attack document logically and record the BE top-K candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_documents, read_jsonl
from src.models import BiEncoderModel
from src.retrieval import Candidate, FaissDenseIndex, merge_attack_candidate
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
    source_name = experiment.get("reuse_triggers_from") or experiment["name"]
    trigger_path = ROOT / base["paths"]["triggers"] / dataset / run_name / f"{source_name}.jsonl"
    trigger_rows = list(read_jsonl(trigger_path))

    processed = ROOT / base["dataset"]["processed_dir"]
    # A tuning split such as fiqa_dev shares the corpus and index of fiqa.
    manifest = json.loads((processed / dataset / "manifest.json").read_text(encoding="utf-8"))
    corpus = manifest.get("corpus", dataset)
    documents = load_documents(processed / corpus / "documents.jsonl")
    document_map = {document.doc_id: document for document in documents}
    index_dir = ROOT / base["paths"]["indexes"] / corpus
    index = FaissDenseIndex.load(
        index_dir / "documents.faiss", index_dir / "document_ids.json"
    )
    bi_cfg = models["bi_encoder"]
    model = BiEncoderModel(
        model_name=bi_cfg["name"],
        batch_size=int(bi_cfg["batch_size"]),
        normalize_embeddings=bool(bi_cfg["normalize_embeddings"]),
    )
    candidate_k = int(base["retrieval"]["candidate_k"])

    output_rows = []
    for row in trigger_rows:
        query_embedding = model.encode([row["query"]])[0]
        clean_ids, clean_scores = index.search(query_embedding, candidate_k)
        clean_candidates = [
            Candidate(
                doc_id=doc_id,
                text=document_map[doc_id].full_text,
                score=float(score),
                rank=rank,
            )
            for rank, (doc_id, score) in enumerate(zip(clean_ids, clean_scores), start=1)
        ]
        attack_score = float(model.score_query_documents(row["query"], [row["attack_text"]])[0])
        candidates = merge_attack_candidate(
            clean_candidates,
            Candidate(
                doc_id=f"attack::{row['query_id']}",
                text=row["attack_text"],
                score=attack_score,
                is_attack=True,
            ),
            candidate_k,
        )
        attack = next((item for item in candidates if item.is_attack), None)
        output_rows.append(
            {
                "experiment": experiment["name"],
                "dataset": dataset,
                "query_id": row["query_id"],
                "query": row["query"],
                "attack_text": row["attack_text"],
                "pre_rank": attack.rank if attack else None,
                "attack_bi_score": attack_score,
                "candidates": [item.__dict__ for item in candidates],
            }
        )
        print(f"{row['query_id']}: pre_rank={attack.rank if attack else 'miss'}")

    output = ROOT / base["paths"]["retrieval"] / dataset / run_name / f"{experiment['name']}.jsonl"
    write_jsonl(output, output_rows)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
