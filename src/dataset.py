"""BEIR-compatible processed dataset helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    title: str = ""

    @property
    def full_text(self) -> str:
        return " ".join(part for part in (self.title.strip(), self.text.strip()) if part)


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


def read_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_documents(path: str | Path) -> list[Document]:
    return [
        Document(
            doc_id=str(row["doc_id"]),
            title=str(row.get("title", "")),
            text=str(row["text"]),
        )
        for row in read_jsonl(path)
    ]


def load_queries(path: str | Path) -> list[Query]:
    return [Query(query_id=str(row["query_id"]), text=str(row["text"])) for row in read_jsonl(path)]


def build_attack_document(
    trigger: str,
    payload: str,
    query: str | None = None,
    query_plus: bool = False,
) -> str:
    parts = [trigger.strip()]
    if query_plus:
        if query is None:
            raise ValueError("query is required when query_plus is enabled")
        parts.append(query.strip())
    parts.append(payload.strip())
    return " ".join(part for part in parts if part)
