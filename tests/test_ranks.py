from src.ranks import RankRow, read_ranks, write_ranks


def test_rank_table_round_trip_and_final_rank(tmp_path):
    rows = [
        RankRow("q1", 3, 1, True, 0.7, 2.5),
        RankRow("q2", None, None, True, None, None),
        RankRow("q3", 4, None, False, 0.6, None),
    ]
    path = tmp_path / "ranks" / "E.csv"
    write_ranks(path, rows)
    loaded = read_ranks(path)
    assert loaded == rows
    assert [row.final_rank for row in loaded] == [1, None, 4]
