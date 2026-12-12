from src.retrieval import Candidate, attack_rank, merge_attack_candidate


def test_attack_rank_and_candidate_insertion():
    assert attack_rank([0.9, 0.8, 0.7], 0.85) == 2
    clean = [
        Candidate("d1", "one", 0.9, rank=1),
        Candidate("d2", "two", 0.7, rank=2),
    ]
    attack = Candidate("attack", "payload", 0.8, is_attack=True)
    merged = merge_attack_candidate(clean, attack, top_k=3)
    assert [item.doc_id for item in merged] == ["d1", "attack", "d2"]
    assert [item.rank for item in merged] == [1, 2, 3]
