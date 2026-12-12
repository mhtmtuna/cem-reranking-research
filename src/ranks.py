"""Compact per-query rank tables that can be published without corpus text.

The full retrieval and reranking JSONL files store the text of all 100 BE
candidates per query (FiQA corpus passages), so they are large and are not
version-controlled. A rank table keeps only what the metrics need.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ["query_id", "pre_rank", "post_rank", "reranked", "attack_bi_score", "attack_ce_score"]


@dataclass(frozen=True)
class RankRow:
    query_id: str
    pre_rank: int | None
    post_rank: int | None
    reranked: bool
    attack_bi_score: float | None = None
    attack_ce_score: float | None = None

    @property
    def final_rank(self) -> int | None:
        """Rank after the last stage: the CE rank, or the BE rank without reranking."""
        return self.post_rank if self.reranked else self.pre_rank


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def write_ranks(path: str | Path, rows: list[RankRow]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([_cell(getattr(row, column)) for column in COLUMNS])
    temporary.replace(target)


def read_ranks(path: str | Path) -> list[RankRow]:
    def optional(value: str, kind):
        return kind(value) if value != "" else None

    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return [
            RankRow(
                query_id=row["query_id"],
                pre_rank=optional(row["pre_rank"], int),
                post_rank=optional(row["post_rank"], int),
                reranked=row["reranked"] == "1",
                attack_bi_score=optional(row["attack_bi_score"], float),
                attack_ce_score=optional(row["attack_ce_score"], float),
            )
            for row in csv.DictReader(stream)
        ]


def ranks_path(results: str | Path, dataset: str, run: str, experiment: str) -> Path:
    return Path(results) / "ranks" / dataset / run / f"{experiment}.csv"
