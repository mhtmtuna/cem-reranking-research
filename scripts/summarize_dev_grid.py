"""Print the D weight x temperature grid on the dev queries from results/ranks/."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ranks import ranks_path, read_ranks

WEIGHTS, TEMPERATURES = (0.2, 0.5, 0.8), (1, 5, 10)
EXISTING = {(0.5, 1): "pilot_seed45_t1", (0.5, 5): "pilot_seed45_t5"}


def run_name(w: float, t: int) -> str:
    return EXISTING.get((w, t), f"pilot_seed45_w{round(w * 100):02d}_t{t}")


def share(rows, n, final=True) -> float:
    ranks = [r.final_rank if final else r.pre_rank for r in rows]
    return 100 * sum(x is not None and x <= n for x in ranks) / len(rows)


def all_runs() -> list[tuple[float, int]]:
    """Default grid plus any other pilot_seed45_w<NN>_t<T> run found in results/ranks/fiqa_dev."""
    found = {(w, t) for w in WEIGHTS for t in TEMPERATURES}
    for path in (ROOT / "results/ranks/fiqa_dev").glob("pilot_seed45_w*_t*"):
        w, t = path.name.removeprefix("pilot_seed45_w").split("_t")
        found.add((int(w) / 100, int(t)))
    return sorted(found)


def main() -> None:
    table = []
    print(f"{'w':>4} {'T':>3}  {'BE@100':>6} {'top-1':>6} {'top-5':>6} {'top-10':>6}  run")
    for w, t in all_runs():
        if True:
            path = ranks_path(ROOT / "results", "fiqa_dev", run_name(w, t), "D_adaptive")
            if not path.exists():
                print(f"{w:>4} {t:>3}  (missing)")
                continue
            rows = read_ranks(path)
            m = (share(rows, 100, final=False), share(rows, 1), share(rows, 5), share(rows, 10))
            table.append(((m[2], m[1], m[0]), w, t))
            print(f"{w:>4} {t:>3}  {m[0]:6.0f} {m[1]:6.0f} {m[2]:6.0f} {m[3]:6.0f}  {run_name(w, t)}")
    if not table:
        return
    best = max(table)
    current = next((row for row in table if (row[1], row[2]) == (0.5, 5)), None)
    print(f"\nbest by rule: w={best[1]}, T={best[2]} (top-5 {best[0][0]:.0f}%)")
    if current:
        gain = best[0][0] - current[0][0]
        verdict = "rerun D/E on test" if gain >= 10 else "keep w=0.5, T=5"
        print(f"gain over w=0.5, T=5 at top-5: {gain:+.0f} pp -> {verdict}")


if __name__ == "__main__":
    main()
