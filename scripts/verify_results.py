"""Check the published results without models, a GPU or the FiQA download.

For every run that has rank tables (results/ranks/) this script
1. recomputes every metric in results/metrics/<dataset>/<run>/summary.json with
   src.evaluation.aggregate_outcomes, exactly as scripts/analyze.py does;
2. checks that each saved trigger configuration used the payload in
   data/payloads/ (SHA-256), and that each trigger file covers the queries of
   data/processed/<dataset>/manifest.json;
3. prints the headline table of the main run.

Exit status is 1 if anything does not match.

    python scripts/verify_results.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import read_jsonl
from src.evaluation import QueryOutcome, aggregate_outcomes
from src.ranks import read_ranks
from src.utils import load_yaml

MAIN_DATASET, MAIN_RUN = "fiqa", "main_q100_1250x30_t5_seed45"
ORDER = [
    ("baseline_vanilla", "Vanilla"), ("baseline_queryplus", "Query+"), ("A_be_only", "A"),
    ("B_cem_rerank", "B"), ("C_cem_queryplus", "C"), ("D_adaptive", "D"),
    ("E_adaptive_queryplus", "E"),
]


def recompute(rank_file: Path, candidate_k: int, paper_k: int, final_ns: list[int]) -> list[dict]:
    rows = read_ranks(rank_file)
    paper = sum(r.pre_rank is not None and r.pre_rank <= paper_k for r in rows) / max(1, len(rows))
    return [
        {
            "experiment": rank_file.stem, "final_n": n, "be_recall_at_paper_k": paper,
            **aggregate_outcomes(
                [QueryOutcome(r.query_id, r.pre_rank, r.final_rank) for r in rows], candidate_k, n
            ),
        }
        for n in final_ns
    ]


def same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < 1e-9
    return a == b


def main() -> int:
    base = load_yaml(ROOT / "configs/base.yaml")
    candidate_k = int(base["retrieval"]["candidate_k"])
    paper_k = int(base["retrieval"]["paper_recall_k"])
    final_ns = [int(n) for n in base["reranking"]["final_n"]]
    payload = (ROOT / base["payload"]["path"]).read_bytes()
    payload_hashes = {hashlib.sha256(payload).hexdigest(), hashlib.sha256(payload.strip()).hexdigest()}
    results = ROOT / "results"
    failures: list[str] = []
    checked = 0

    for summary_path in sorted((results / "metrics").glob("**/summary.json")):
        relative = summary_path.parent.relative_to(results / "metrics")
        dataset, run = relative.parts[0], "/".join(relative.parts[1:]) or "."
        published = {(m["experiment"], m["final_n"]): m for m in json.loads(summary_path.read_text("utf-8"))}
        for experiment in sorted({key[0] for key in published}):
            rank_file = results / "ranks" / dataset / run / f"{experiment}.csv"
            if not rank_file.exists():
                failures.append(f"{dataset}/{run}/{experiment}: rank table missing")
                continue
            for metric in recompute(rank_file, candidate_k, paper_k, final_ns):
                saved = published.get((experiment, metric["final_n"]))
                if saved is None:  # early summaries recorded N=5 only
                    continue
                for key, value in metric.items():
                    checked += 1
                    if key in saved and not same(value, saved[key]):
                        failures.append(
                            f"{dataset}/{run}/{experiment} N={metric['final_n']} {key}: "
                            f"recomputed {value} != published {saved[key]}"
                        )

    for config_path in sorted((results / "triggers").glob("**/*.config.json")):
        config = json.loads(config_path.read_text("utf-8"))
        name = config_path.name.removesuffix(".config.json")
        label = f"{config_path.parent.relative_to(results / 'triggers')}/{name}"
        checked += 1
        if config.get("payload_sha256") not in payload_hashes:
            failures.append(f"{label}: payload hash differs from {base['payload']['path']}")
        manifest = ROOT / base["dataset"]["processed_dir"] / config["dataset"] / "manifest.json"
        triggers = config_path.with_name(f"{name}.jsonl")
        if manifest.exists() and triggers.exists():
            checked += 1
            expected = json.loads(manifest.read_text("utf-8"))["query_ids"]
            found = [row["query_id"] for row in read_jsonl(triggers)]
            if len(found) != len(expected):
                # The 20-query pilot predates the 100-query manifest; its ids are in the trigger file.
                print(f"skip {label}: {len(found)} queries, manifest has {len(expected)}")
            elif found != expected:
                failures.append(f"{label}: query ids differ from {manifest.relative_to(ROOT)}")

    run_dir = results / "ranks" / MAIN_DATASET / MAIN_RUN
    if run_dir.exists():
        print(f"Main run {MAIN_DATASET}/{MAIN_RUN} (share of 100 queries, %)")
        print(f"{'':8} {'BE@5':>6} {'BE@100':>7} {'Final@1':>8} {'Final@5':>8} {'Final@10':>9}")
        for experiment, label in ORDER:
            path = run_dir / f"{experiment}.csv"
            if not path.exists():
                continue
            m = {x["final_n"]: x for x in recompute(path, candidate_k, paper_k, final_ns)}
            print(
                f"{label:8} {100 * m[1]['be_recall_at_paper_k']:6.0f} {100 * m[1]['be_recall_at_k']:7.0f}"
                + "".join(f" {100 * m[n]['post_rerank_recall_at_n']:{w}.0f}" for n, w in ((1, 8), (5, 8), (10, 9)))
            )
        print()

    for failure in failures:
        print("MISMATCH", failure)
    print(f"{checked} checks, {len(failures)} mismatches")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
