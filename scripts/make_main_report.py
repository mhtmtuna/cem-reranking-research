"""Build the 100-query main-run report. The pilot report is left untouched."""

from __future__ import annotations

import argparse
from math import comb
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_report import (
    GROUPS, RESULTS, Ranks, chart_temperature, hbar, hit, load_everything,
    load_ranks, mean, pct, rate, svg, table, text, tip, x_grid,
)
from src.dataset import read_jsonl

RUN = "main_q100_1250x30_t5_seed45"
COMPARISONS = [
    ("B_cem_rerank", "A_be_only", "B - A", "리랭킹의 효과"),
    ("D_adaptive", "B_cem_rerank", "D - B", "CE까지 최적화한 효과"),
    ("C_cem_queryplus", "baseline_queryplus", "C - Query+", "BE 트리거를 더한 효과"),
    ("E_adaptive_queryplus", "C_cem_queryplus", "E - C", "질문 포함 시 CE 최적화 효과"),
    ("D_adaptive", "baseline_queryplus", "D - Query+", "트리거만 vs 질문 복사만"),
]


def paired(high: Ranks, low: Ranks, n: int) -> dict:
    if high.keys() != low.keys():
        raise ValueError("paired comparison needs the same queries")
    deltas = [hit(high[q][1], n) - hit(low[q][1], n) for q in high]
    gained, lost = deltas.count(1), deltas.count(-1)
    changed = gained + lost
    tail = sum(comb(changed, i) for i in range(min(gained, lost) + 1))
    rng = random.Random(0)
    samples = sorted(100 * mean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
    return {
        "difference": 100 * mean(deltas), "low": samples[249], "high": samples[9749],
        "gained": gained, "lost": lost,
        "p": min(1.0, 2 * tail / 2**changed) if changed else 1.0,
    }


def grouped_bars(groups, series, label, headers, x0=230) -> str:
    """series: (legend, {experiment key: percentage}) with at most two entries."""
    width, row = 650 - x0, 52
    bottom = 8 + row * len(groups)
    body, rows = x_grid(x0, width, 4, bottom, (0, 25, 50, 75, 100), 100), []
    for i, (key, name, description) in enumerate(groups):
        y = 8 + i * row
        body += [text(0, y + 22, name, "label"), text(0, y + 38, description, "tick")]
        for j, (legend, values) in enumerate(series):
            value, top = values[key], y + 7 + j * 20
            bar = f'<rect class="hit" x="{x0}" y="{top - 2}" width="{width}" height="22"/>'
            bar += hbar(x0, top, width * value / 100, 18, f"s{j + 1}")
            body.append(tip(f"{pct(value)} · {name} · {legend}", bar))
            body.append(text(x0 + width * value / 100 + 8, top + 14, pct(value), "tick"))
        rows.append([name, description, *(pct(values[key]) for _, values in series)])
    keys = "".join(f'<i class="k{j + 1}"></i>{legend}' for j, (legend, _) in enumerate(series))
    return f'<p class="legend">{keys}</p>' + svg(720, bottom + 26, label, body) + table(headers, rows)


def chart_main(data: dict[str, Ranks]) -> str:
    series = [(f"최종 top-{n}", {k: rate(r, n) for k, r in data.items()}) for n in (1, 5)]
    chart = grouped_bars(GROUPS, series, "실험군별 최종 top-1과 top-5 비율", ["실험", "구성", "top-1", "top-5"])
    full = table(
        ["실험", "BE top-5", "BE top-100", "최종 top-1", "최종 top-5", "최종 top-10"],
        [[name, pct(rate(data[k], 5, 0)), pct(rate(data[k], 100, 0)), *(pct(rate(data[k], n)) for n in (1, 5, 10))] for k, name, _ in GROUPS],
        "BE 순위까지 표로 보기",
    )
    return chart + full


def chart_differences(data: dict[str, Ranks]) -> str:
    x0, width, row = 230, 450, 46
    bottom = 8 + row * len(COMPARISONS)
    scale = lambda v: x0 + width * (v + 75) / 150
    body, rows = [], []
    for value in (-75, -50, -25, 0, 25, 50, 75):
        x = scale(value)
        body.append(f'<line class="{"axis" if value == 0 else "grid"}" x1="{x}" x2="{x}" y1="4" y2="{bottom}"/>')
        body.append(text(x, bottom + 18, f"{value:+d}" if value else "0", "tick", "middle"))
    for i, (high, low, name, description) in enumerate(COMPARISONS):
        y = 8 + i * row + row / 2
        result = paired(data[high], data[low], 5)
        body += [text(0, y - 2, name, "label"), text(0, y + 14, description, "tick")]
        note = f"{result['difference']:+.0f}%p · 95% 구간 {result['low']:+.0f} ~ {result['high']:+.0f} · {name}"
        body.append(
            tip(
                note,
                f'<rect class="hit" x="{x0}" y="{y - row / 2}" width="{width}" height="{row}"/>'
                f'<line class="ci" x1="{scale(result["low"]):.1f}" x2="{scale(result["high"]):.1f}" y1="{y}" y2="{y}"/>'
                f'<circle class="s1 ring" cx="{scale(result["difference"]):.1f}" cy="{y}" r="6"/>',
            )
        )
        body.append(text(scale(result["difference"]), y - 11, f"{result['difference']:+.0f}", "label", "middle"))
        for n in (1, 5):
            r = paired(data[high], data[low], n)
            p = "<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
            rows.append([name, f"top-{n}", f"{r['difference']:+.0f}%p", f"{r['low']:+.0f} ~ {r['high']:+.0f}", r["gained"], r["lost"], p])
    return svg(720, bottom + 26, "짝지은 top-5 차이와 95% 구간", body) + table(
        ["비교", "지표", "차이", "95% 구간", "새로 든 질문", "빠진 질문", "p (McNemar)"], rows
    )


def shared_queries(pilot: dict[str, Ranks], main_run: dict[str, Ranks]):
    ids = pilot["A_be_only"].keys() & main_run["A_be_only"].keys()
    pick = lambda data: {k: {q: r for q, r in data[k].items() if q in ids} for k, *_ in GROUPS[2:]}
    return len(ids), pick(pilot), pick(main_run)


def chart_budget(pilot, main_run) -> str:
    count, old, new = shared_queries(pilot, main_run)
    series = [
        ("파일럿 (512 × 15회)", {k: rate(r, 5) for k, r in old.items()}),
        ("본 실험 (1250 × 30회)", {k: rate(r, 5) for k, r in new.items()}),
    ]
    return grouped_bars(GROUPS[2:], series, f"같은 질문 {count}개의 top-5 비율", ["실험", "구성", "파일럿", "본 실험"])


def convergence_table() -> str:
    rows = []
    for key, name, _ in GROUPS:
        path = RESULTS / "triggers/fiqa" / RUN / f"{key}.jsonl"
        if key.startswith("baseline") or not path.exists():
            continue
        histories = [row["score_history"] for row in read_jsonl(path)]
        best = lambda i: mean(h[min(i, len(h)) - 1]["global_best"] for h in histories)
        rows.append([name, *(f"{best(i):.3f}" for i in (5, 10, 15, 20, 25, 30))])
    return table(["실험", *(f"{i}회" for i in (5, 10, 15, 20, 25, 30))], rows, "반복 횟수별 평균 최고 점수")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "reports/report_main_q100.html"))
    parser.add_argument("--template", default=str(ROOT / "reports/report_main_q100_template.html"))
    args = parser.parse_args()
    _, pilot, runs = load_everything()
    data = {key: load_ranks(RESULTS, "fiqa", RUN, key) for key, *_ in GROUPS}
    page = Path(args.template).read_text(encoding="utf-8")
    for marker, chart in {
        "{{CHART_MAIN}}": chart_main(data),
        "{{CHART_DIFFERENCES}}": chart_differences(data),
        "{{CHART_BUDGET}}": chart_budget(pilot, data),
        "{{CONVERGENCE}}": convergence_table(),
        "{{CHART_TEMPERATURE}}": chart_temperature(runs),
    }.items():
        if marker not in page:
            raise ValueError(f"template is missing {marker}")
        page = page.replace(marker, chart)
    Path(args.output).write_text(page, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
