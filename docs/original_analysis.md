# Original artifact analysis

The archive is preserved as `original/original.zip` and extracted without
modification under `original/source/`.

## Reused ideas

- A factorized categorical distribution over trigger-token positions.
- Uniform initialization, sample/evaluate/select/update CEM iterations.
- Original defaults: trigger length 10, 5,000 samples, 30 iterations, elite
  fraction 0.2, and smoothing 0.55.
- Query-specific attack documents and a fixed payload.

`src/cem.py` is a restructured reimplementation based on the original
`attack.py`: the algorithm and defaults are the same and a few expressions (such
as the elite-count calculation) are nearly identical. It does not import
the original `Attacker` class.

## Issues preventing direct reuse

- The source uses `config_path="configs"`, while the archive contains
  `config/default.yaml`.
- The BEIR download URL is replaced by `XXXX`.
- `main.py` requires `cfg.suffix`, which is absent from the included default
  configuration.
- Several agent files require another root-level config and modules not present
  in the archive, such as `vector_database`.
- The source mixes retrieval generation, attack construction, evaluation, and
  persistence in one script, making controlled A/B comparisons difficult.
- A broad `except` can silently discard failed queries.

## Out-of-scope components

The LLM RAG evaluator, email agent, MCP servers, and code executor are not used.
The present study stops after CE reranking and records retrieval survival.

## License and permission

- The local `original.zip` is byte-identical (MD5) to the public Zenodo record
  https://doi.org/10.5281/zenodo.17968523, which is licensed under CC BY 4.0.
- The README inside the archive separately restricts use to peer review unless
  the authors give permission.
- The project owner reports having confirmed use with the authors by email. Keep
  that email with the project records; its exact terms are not recorded here.
- `original/` is excluded from version control. Cite the paper and the Zenodo
  record in any publication (see the README).
