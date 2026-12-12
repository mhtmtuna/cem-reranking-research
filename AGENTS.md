## Project rules

- Treat `original/source/` as an immutable reference snapshot. Do not edit it.
- This project evaluates retrieval and reranking only. Do not add LLM generation,
  agent execution, email sending, or code-execution experiments.
- Keep the fixed attack fragment identical across experiment groups unless an
  experiment explicitly studies payload transfer.
- Experiment B must reuse the triggers produced for experiment A so that the
  only changed variable is cross-encoder reranking.
- Use deterministic seeds and record the resolved configuration with every run.
- Run `pytest -q` before considering a code change complete.
- After reranking, run `scripts/export_ranks.py` and `scripts/verify_results.py`;
  only rank tables, triggers, configs and metrics are version-controlled.
- Large datasets, embeddings, indexes, checkpoints, and results must remain
  outside version control.
