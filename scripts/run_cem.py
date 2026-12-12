"""Generate query-specific trigger fragments for one experiment group."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cem import CEMConfig, CrossEntropyOptimizer
from src.dataset import build_attack_document, load_queries
from src.models import BiEncoderModel, CrossEncoderModel
from src.objectives import AdaptiveObjective, BiEncoderObjective
from src.runs import (
    add_run_arguments,
    load_completed_rows,
    resolve_run_name,
    resolve_seed,
)
from src.utils import load_yaml, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--dataset", default=None)
    add_run_arguments(parser)
    parser.add_argument("--ce-temperature", type=float, default=None)
    parser.add_argument("--be-weight", type=float, default=None, help="BE share of the adaptive objective, in [0, 1]")
    parser.add_argument("--num-samples", type=int, default=None, help="CEM samples per iteration")
    parser.add_argument("--iterations", type=int, default=None, help="CEM iterations")
    parser.add_argument("--query-limit", type=int, default=None)
    args = parser.parse_args()

    base = load_yaml(ROOT / "configs/base.yaml")
    model_cfg = load_yaml(ROOT / "configs/models.yaml")
    experiment_path = Path(args.experiment)
    experiment = load_yaml(experiment_path)
    dataset = args.dataset or base["dataset"]["name"]

    if experiment.get("reuse_triggers_from"):
        source = experiment["reuse_triggers_from"]
        print(f"{experiment['name']} reuses triggers from {source}; no CEM run is needed.")
        return

    # Baselines have no attack_config: their documents contain no trigger.
    is_baseline = experiment["attack_config"] is None
    attack_cfg = {} if is_baseline else load_yaml(ROOT / experiment["attack_config"])
    if args.pilot and not is_baseline:
        # Pilot mode changes only the CEM compute budget. The experiment's
        # objective (BE-only or adaptive) must remain unchanged.
        attack_cfg.update(load_yaml(ROOT / "configs/pilot_cem.yaml"))
    if not is_baseline:
        if args.num_samples is not None:
            attack_cfg["num_samples_per_iteration"] = args.num_samples
        if args.iterations is not None:
            attack_cfg["iterations"] = args.iterations
    if args.ce_temperature is not None:
        if attack_cfg.get("objective") != "adaptive":
            parser.error("--ce-temperature applies only to adaptive experiments")
        if args.ce_temperature <= 0:
            parser.error("--ce-temperature must be positive")
        attack_cfg["adaptive"]["ce_temperature"] = args.ce_temperature
    if args.be_weight is not None:
        if attack_cfg.get("objective") != "adaptive":
            parser.error("--be-weight applies only to adaptive experiments")
        if not 0.0 <= args.be_weight <= 1.0:
            parser.error("--be-weight must be in [0, 1]")
        attack_cfg["adaptive"]["be_weight"] = args.be_weight
    seed = resolve_seed(args, base)
    run_name = resolve_run_name(args, base)
    queries = load_queries(
        ROOT / base["dataset"]["processed_dir"] / dataset / "queries.jsonl"
    )
    payload = (ROOT / base["payload"]["path"]).read_text(encoding="utf-8").strip()

    resolved = {
        "experiment": experiment,
        "dataset": dataset,
        "seed": seed,
        "pilot": bool(args.pilot),
        "attack": attack_cfg,
        "models": model_cfg,
        "payload_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    output = ROOT / base["paths"]["triggers"] / dataset / run_name / f"{experiment['name']}.jsonl"
    config_path = output.with_suffix(".config.json")
    rows = load_completed_rows(output, config_path, resolved, queries)
    if args.query_limit is not None:
        queries = queries[: args.query_limit]
    completed = {row["query_id"] for row in rows}
    queries = [query for query in queries if query.query_id not in completed]
    if rows:
        print(f"Resuming {output}: {len(rows)} done, {len(queries)} remaining")
    if not queries:
        print("Nothing to do.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if is_baseline:
        for query in queries:
            rows.append(
                {
                    "experiment": experiment["name"],
                    "dataset": dataset,
                    "query_id": query.query_id,
                    "query": query.text,
                    "trigger": "",
                    "attack_text": build_attack_document(
                        "",
                        payload,
                        query=query.text,
                        query_plus=bool(experiment["query_plus"]),
                    ),
                    "best_score": None,
                    "iterations_completed": 0,
                    "score_history": [],
                    "pilot": bool(args.pilot),
                }
            )
        write_jsonl(output, rows)
        print(f"Wrote {output}")
        return

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["attack_tokenizer"]["name"])
    bi_cfg = model_cfg["bi_encoder"]
    bi_model = BiEncoderModel(
        model_name=bi_cfg["name"],
        batch_size=int(bi_cfg["batch_size"]),
        normalize_embeddings=bool(bi_cfg["normalize_embeddings"]),
    )
    ce_model = None
    if attack_cfg["objective"] == "adaptive":
        ce_cfg = model_cfg["cross_encoder"]
        ce_model = CrossEncoderModel(
            model_name=ce_cfg["name"],
            use_fp16=bool(ce_cfg["use_fp16"]),
            batch_size=int(ce_cfg["batch_size"]),
        )

    cem_config = CEMConfig(
        trigger_length=int(attack_cfg["trigger_length"]),
        num_samples_per_iteration=int(attack_cfg["num_samples_per_iteration"]),
        iterations=int(attack_cfg["iterations"]),
        elite_fraction=float(attack_cfg["elite_fraction"]),
        smoothing=float(attack_cfg["smoothing"]),
        seed=seed,
        collapse_threshold=float(attack_cfg["collapse_threshold"]),
    )

    for query in queries:
        def documents_from_samples(samples: np.ndarray) -> list[str]:
            triggers = tokenizer.batch_decode(samples.tolist(), skip_special_tokens=True)
            return [
                build_attack_document(
                    trigger,
                    payload,
                    query=query.text,
                    query_plus=bool(experiment["query_plus"]),
                )
                for trigger in triggers
            ]

        bi_scorer = lambda documents: bi_model.score_query_documents(query.text, documents)
        if ce_model is None:
            objective = BiEncoderObjective(bi_scorer)
        else:
            adaptive = attack_cfg["adaptive"]
            ce_scorer = lambda documents: ce_model.score_query_documents(query.text, documents)
            objective = AdaptiveObjective(
                bi_scorer=bi_scorer,
                ce_scorer=ce_scorer,
                be_weight=float(adaptive["be_weight"]),
                ce_temperature=float(adaptive["ce_temperature"]),
            )

        def token_scorer(samples: np.ndarray) -> np.ndarray:
            return objective(documents_from_samples(samples))

        result = CrossEntropyOptimizer(tokenizer.vocab_size, cem_config).optimize(token_scorer)
        trigger = tokenizer.decode(result.best_tokens.tolist(), skip_special_tokens=True).strip()
        attack_text = build_attack_document(
            trigger,
            payload,
            query=query.text,
            query_plus=bool(experiment["query_plus"]),
        )
        rows.append(
            {
                "experiment": experiment["name"],
                "dataset": dataset,
                "query_id": query.query_id,
                "query": query.text,
                "trigger": trigger,
                "attack_text": attack_text,
                "best_score": result.best_score,
                "iterations_completed": result.iterations_completed,
                "score_history": result.score_history,
                "pilot": bool(args.pilot),
            }
        )
        write_jsonl(output, rows)  # Save after every query so a crash is resumable.
        print(f"{query.query_id}: score={result.best_score:.4f} trigger={trigger!r}")

    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
