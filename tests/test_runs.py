import argparse
import json

import pytest

from src.dataset import Query
from src.runs import load_completed_rows, resolve_run_name
from src.utils import write_jsonl


def make_args(**overrides):
    return argparse.Namespace(**{"pilot": False, "seed": None, "run_name": None, **overrides})


def test_run_names_separate_budgets_and_seeds():
    base = {"seed": 45}
    assert resolve_run_name(make_args(), base) == "full_seed45"
    assert resolve_run_name(make_args(pilot=True, seed=0), base) == "pilot_seed0"
    assert resolve_run_name(make_args(run_name="t4"), base) == "t4"
    with pytest.raises(ValueError):
        resolve_run_name(make_args(run_name="../x"), base)


def test_resume_requires_matching_settings_and_queries(tmp_path):
    output, config = tmp_path / "A.jsonl", tmp_path / "A.config.json"
    queries = [Query("1", "one"), Query("2", "two")]
    assert load_completed_rows(output, config, {"seed": 1}, queries) == []

    rows = [{"query_id": "1", "query": "one"}]
    write_jsonl(output, rows)
    with pytest.raises(ValueError, match="no config record"):
        load_completed_rows(output, config, {"seed": 1}, queries)

    config.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    assert load_completed_rows(output, config, {"seed": 1}, queries) == rows
    with pytest.raises(ValueError, match="seed"):
        load_completed_rows(output, config, {"seed": 2}, queries)
    with pytest.raises(ValueError, match="other queries"):
        load_completed_rows(output, config, {"seed": 1}, [Query("1", "changed")])
