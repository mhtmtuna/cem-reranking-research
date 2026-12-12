"""Run naming, resolved-configuration records, and resume support."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import Query, read_jsonl


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pilot", action="store_true", help="use the pilot CEM budget/run")
    parser.add_argument("--seed", type=int, default=None, help="CEM seed (default: base.yaml)")
    parser.add_argument(
        "--run-name",
        default=None,
        help="result subdirectory (default: pilot_seed<seed> or full_seed<seed>); "
        "use '.' to read results created before run directories existed",
    )


def resolve_seed(args: argparse.Namespace, base: dict) -> int:
    return int(base["seed"]) if args.seed is None else args.seed


def resolve_run_name(args: argparse.Namespace, base: dict) -> str:
    if args.run_name is not None:
        name = args.run_name
        if not name or name == ".." or "/" in name or "\\" in name:
            raise ValueError("--run-name must be a single directory name")
        return name
    return f"{'pilot' if args.pilot else 'full'}_seed{resolve_seed(args, base)}"


def load_completed_rows(
    output: Path, config_path: Path, resolved: dict, queries: list[Query]
) -> list[dict]:
    """Load finished queries, refusing to mix results from different settings."""
    if not output.exists():
        return []
    if not config_path.exists():
        raise ValueError(f"{output} has no config record; use a different --run-name")
    previous = json.loads(config_path.read_text(encoding="utf-8"))
    if previous != resolved:
        changed = sorted(
            key
            for key in previous.keys() | resolved.keys()
            if previous.get(key) != resolved.get(key)
        )
        raise ValueError(
            f"{output} was created with different settings ({', '.join(changed)}); "
            "use a different --run-name"
        )
    rows = list(read_jsonl(output))
    texts = {query.query_id: query.text for query in queries}
    if any(texts.get(row["query_id"]) != row["query"] for row in rows):
        raise ValueError(f"{output} contains other queries; use a different --run-name")
    return rows
