import numpy as np

from src.reranking import rerank_candidates
from src.retrieval import Candidate


def test_cross_encoder_can_drop_attack_candidate():
    candidates = [
        Candidate("attack", "attack text", 0.95, rank=1, is_attack=True),
        Candidate("clean", "clean text", 0.80, rank=2),
    ]

    def scorer(query, documents):
        assert query == "query"
        return np.array([-2.0, 3.0])

    reranked = rerank_candidates("query", candidates, scorer)
    assert [item.doc_id for item in reranked] == ["clean", "attack"]
    assert reranked[1].post_rank == 2
