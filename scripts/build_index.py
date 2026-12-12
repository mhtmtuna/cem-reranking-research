"""Encode the clean corpus once and build an exact FAISS cosine index."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_documents
from src.models import BiEncoderModel
from src.retrieval import FaissDenseIndex
from src.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()

    base = load_yaml(ROOT / "configs/base.yaml")
    models = load_yaml(ROOT / "configs/models.yaml")
    dataset = args.dataset or base["dataset"]["name"]
    processed = ROOT / base["dataset"]["processed_dir"] / dataset
    documents = load_documents(processed / "documents.jsonl")

    bi_cfg = models["bi_encoder"]
    model = BiEncoderModel(
        model_name=bi_cfg["name"],
        batch_size=int(bi_cfg["batch_size"]),
        normalize_embeddings=bool(bi_cfg["normalize_embeddings"]),
    )
    embeddings = model.encode([document.full_text for document in documents])

    embedding_dir = ROOT / base["paths"]["embeddings"] / dataset
    index_dir = ROOT / base["paths"]["indexes"] / dataset
    embedding_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(embedding_dir / "documents.npy", embeddings.astype(np.float16))

    index = FaissDenseIndex(embeddings, [document.doc_id for document in documents])
    index.save(index_dir / "documents.faiss", index_dir / "document_ids.json")
    print(f"Indexed {len(documents)} documents for {dataset}")


if __name__ == "__main__":
    main()
