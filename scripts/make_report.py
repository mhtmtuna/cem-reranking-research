"""Build a self-contained HTML report (inline SVG charts) from saved results."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import read_jsonl
from src.ranks import ranks_path, read_ranks

FIRST_PILOT = ROOT / "backups/fiqa_20261207_001444/results"
RESULTS = ROOT / "results"
GROUPS = [
    ("baseline_vanilla", "Vanilla", "페이로드만"),
    ("baseline_queryplus", "Query+", "질문 + 페이로드"),
    ("A_be_only", "A", "BE 트리거, 리랭킹 없음"),
    ("B_cem_rerank", "B", "A와 같은 문서, 리랭킹"),
    ("C_cem_queryplus", "C", "BE 트리거 + 질문"),
    ("D_adaptive", "D", "BE+CE 트리거"),
    ("E_adaptive_queryplus", "E", "BE+CE 트리거 + 질문"),
]
Ranks = dict[str, tuple[int | None, int | None]]


def load_ranks(results: Path, dataset: str, run: str, experiment: str) -> Ranks | None:
    """Map query id to (BE rank, final rank). Without reranking they are equal."""
    stage = "retrieval" if experiment == "A_be_only" else "reranking"
    path = results / stage / dataset / run / f"{experiment}.jsonl"
    if not path.exists():
        # A published checkout has only the compact tables from scripts/export_ranks.py.
        table_path = ranks_path(results, dataset, run, experiment)
        if not table_path.exists():
            return None
        return {row.query_id: (row.pre_rank, row.final_rank) for row in read_ranks(table_path)}
    return {
        row["query_id"]: (row["pre_rank"], row.get("post_rank", row["pre_rank"]))
        for row in read_jsonl(path)
    }


def hit(rank: int | None, n: int) -> bool:
    return rank is not None and rank <= n


def rate(ranks: Ranks, n: int, stage: int = 1) -> float:
    return 100 * sum(hit(pair[stage], n) for pair in ranks.values()) / len(ranks)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def pct(value: float) -> str:
    return f"{value:.0f}%"


def text(x, y, value, cls="", anchor="start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(str(value))}</text>'


def svg(width, height, label, body) -> str:
    return (
        f'<div class="plot"><svg viewBox="0 0 {width} {height}" role="group" '
        f'aria-label="{escape(label)}">{"".join(body)}</svg></div>'
    )


def tip(content: str, inner: str) -> str:
    return f'<g class="mark" tabindex="0" role="img" data-tip="{escape(content)}" aria-label="{escape(content)}">{inner}</g>'


def hbar(x, y, width, height, cls) -> str:
    if width <= 0:
        return ""
    r = min(4, width)
    return (
        f'<path class="{cls}" d="M{x} {y}h{width - r:.1f}q{r} 0 {r} {r}v{height - 2 * r}'
        f'q0 {r} -{r} {r}h-{width - r:.1f}z"/>'
    )


def table(headers, rows, summary="표로 보기") -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows
    )
    return (
        f"<details><summary>{summary}</summary><div class='plot'><table><thead><tr>{head}</tr>"
        f"</thead><tbody>{body}</tbody></table></div></details>"
    )


def x_grid(x0, width, top, bottom, values, maximum, suffix="%") -> list[str]:
    out = []
    for value in values:
        x = x0 + width * value / maximum
        out.append(f'<line class="{"axis" if value == 0 else "grid"}" x1="{x}" x2="{x}" y1="{top}" y2="{bottom}"/>')
        out.append(text(x, bottom + 18, f"{value}{suffix}", "tick", "middle"))
    return out


def chart_groups(data: dict[str, Ranks]) -> str:
    x0, width, row = 230, 420, 38
    bottom = 8 + row * len(GROUPS)
    body = x_grid(x0, width, 4, bottom, (0, 25, 50, 75, 100), 100)
    rows = []
    for i, (key, name, description) in enumerate(GROUPS):
        ranks, y = data[key], 8 + i * row
        value = rate(ranks, 5)
        body += [text(0, y + 14, name, "label"), text(0, y + 29, description, "tick")]
        bar = f'<rect class="hit" x="{x0}" y="{y}" width="{width}" height="{row}"/>'
        bar += hbar(x0, y + 8, width * value / 100, 20, "s1")
        body.append(tip(f"{pct(value)} · {name} · 질문 {len(ranks)}개", bar))
        body.append(text(x0 + width * value / 100 + 8, y + 23, pct(value), "label"))
        rows.append([name, description, pct(rate(ranks, 100, 0)), *(pct(rate(ranks, n)) for n in (1, 5, 10))])
    return svg(720, bottom + 26, "실험군별 최종 top-5 비율", body) + table(
        ["실험", "구성", "BE top-100", "최종 top-1", "최종 top-5", "최종 top-10"], rows
    )


def chart_pilots(first: dict[str, Ranks], second: dict[str, Ranks]) -> str:
    x0, width, row = 60, 590, 52
    keys = GROUPS[2:]
    bottom = 8 + row * len(keys)
    body = x_grid(x0, width, 4, bottom, (0, 25, 50, 75, 100), 100)
    rows = []
    for i, (key, name, description) in enumerate(keys):
        y = 8 + i * row
        body.append(text(0, y + 30, name, "label"))
        values = []
        for j, (title, data) in enumerate((("1차", first), ("2차", second))):
            value = rate(data[key], 5)
            values.append(pct(value))
            top = y + 7 + j * 20
            bar = f'<rect class="hit" x="{x0}" y="{top - 2}" width="{width}" height="22"/>'
            bar += hbar(x0, top, width * value / 100, 18, f"s{j + 1}")
            body.append(tip(f"{pct(value)} · {name} · {title} 파일럿", bar))
            body.append(text(x0 + width * value / 100 + 8, top + 14, pct(value), "tick"))
        rows.append([name, description, *values])
    legend = '<p class="legend"><i class="k1"></i>1차 (질문 10개, 20회 반복, 시드 42)<i class="k2"></i>2차 (질문 20개, 15회 반복, 시드 45)</p>'
    return legend + svg(720, bottom + 26, "두 파일럿의 최종 top-5 비율", body) + table(
        ["실험", "구성", "1차 top-5", "2차 top-5"], rows
    )


def chart_rank_change(ranks: Ranks) -> str:
    x0, width, row = 90, 600, 24
    shown = sorted((item for item in ranks.items() if item[1][0] is not None), key=lambda i: (i[1][1], i[1][0]))
    bottom = 8 + row * len(shown)
    scale = lambda rank: x0 + width * (rank - 1) / 99
    body = [f'<rect class="band" x="{x0}" y="4" width="{scale(5) - x0:.1f}" height="{bottom - 4}"/>']
    for value in (1, 5, 25, 50, 75, 100):
        x = scale(value)
        body.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{bottom}"/>')
        body.append(text(x, bottom + 18, f"{value}위", "tick", "middle"))
    for i, (query_id, (pre, post)) in enumerate(shown):
        y = 8 + i * row + row / 2
        body.append(text(0, y + 4, f"#{query_id}", "tick"))
        body.append(
            tip(
                f"{pre}위 → {post}위 · 질문 {query_id}",
                f'<rect class="hit" x="{x0 - 10}" y="{y - row / 2}" width="{width + 20}" height="{row}"/>'
                f'<line class="link" x1="{scale(pre):.1f}" x2="{scale(post):.1f}" y1="{y}" y2="{y}"/>'
                f'<circle class="s1 ring" cx="{scale(pre):.1f}" cy="{y}" r="5"/>'
                f'<circle class="s2 ring" cx="{scale(post):.1f}" cy="{y}" r="5"/>',
            )
        )
    legend = '<p class="legend"><i class="k1 dot"></i>리랭킹 전 (BE 순위)<i class="k2 dot"></i>리랭킹 후 (CE 순위)</p>'
    return legend + svg(720, bottom + 26, "질문별 리랭킹 전후 순위", body) + table(
        ["질문 ID", "리랭킹 전", "리랭킹 후"], [[q, a, b] for q, (a, b) in shown]
    )


METRICS = [("BE top-100", 100, 0), ("최종 top-1", 1, 1), ("최종 top-5", 5, 1)]


def chart_temperature(runs: dict[int, dict[int, Ranks]]) -> str:
    panel, gap, top, height = 218, 33, 34, 220
    body = []
    temperatures = sorted(runs)
    for p, (title, n, stage) in enumerate(METRICS):
        left = p * (panel + gap) + 34
        inner = panel - 34
        body.append(text(left, 14, title, "label"))
        for value in (0, 25, 50, 75, 100):
            y = top + height * (1 - value / 100)
            body.append(f'<line class="{"axis" if value == 0 else "grid"}" x1="{left}" x2="{left + inner}" y1="{y}" y2="{y}"/>')
            body.append(text(left - 6, y + 4, value, "tick", "end"))
        for i, temperature in enumerate(temperatures):
            x = left + inner * (i + 0.5) / len(temperatures)
            seeds = runs[temperature]
            values = {seed: rate(ranks, n, stage) for seed, ranks in sorted(seeds.items())}
            average = mean(values.values())
            y_of = lambda v: top + height * (1 - v / 100)
            for j, (seed, value) in enumerate(values.items()):
                cx = x + (j - (len(values) - 1) / 2) * 10
                body.append(
                    tip(
                        f"{pct(value)} · 온도 {temperature} · 시드 {seed}",
                        f'<circle class="hit" cx="{cx:.1f}" cy="{y_of(value):.1f}" r="12"/>'
                        f'<circle class="s1 ring soft" cx="{cx:.1f}" cy="{y_of(value):.1f}" r="5"/>',
                    )
                )
            if len(values) > 1:
                body.append(f'<line class="mean" x1="{x - 18:.1f}" x2="{x + 18:.1f}" y1="{y_of(average):.1f}" y2="{y_of(average):.1f}"/>')
            body.append(text(x, y_of(max(values.values())) - 10, pct(average), "label", "middle"))
            body.append(text(x, top + height + 18, temperature, "tick", "middle"))
        body.append(text(left + inner / 2, top + height + 36, "CE 온도", "tick", "middle"))
    rows = [
        [t, seed, *(pct(rate(ranks, n, stage)) for _, n, stage in METRICS), pct(rate(ranks, 10))]
        for t in temperatures
        for seed, ranks in sorted(runs[t].items())
    ]
    legend = "" if all(len(seeds) == 1 for seeds in runs.values()) else '<p class="legend"><i class="k1 dot"></i>시드 1개의 결과 (질문 20개)<i class="kmean"></i>시드 평균 (숫자 표시)</p>'
    return legend + svg(720, top + height + 44, "CE 온도별 결과", body) + table(
        ["온도", "시드", "BE top-100", "최종 top-1", "최종 top-5", "최종 top-10"], rows
    )


def load_everything():
    first = {key: load_ranks(FIRST_PILOT, "fiqa", ".", key) for key, *_ in GROUPS[2:]}
    second = {
        key: load_ranks(RESULTS, "fiqa", "pilot_seed45" if key.startswith("baseline") else ".", key)
        for key, *_ in GROUPS
    }
    runs: dict[int, dict[int, Ranks]] = {}
    for temperature in (1, 3, 5, 8):
        for seed in (45,):
            ranks = load_ranks(RESULTS, "fiqa_dev", f"pilot_seed{seed}_t{temperature}", "D_adaptive")
            if ranks is not None:
                runs.setdefault(temperature, {})[seed] = ranks
    return first, second, runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "reports/report.html"))
    parser.add_argument("--template", default=str(ROOT / "reports/report_template.html"))
    parser.add_argument("--stats", action="store_true", help="print the numbers and exit")
    args = parser.parse_args()
    first, second, runs = load_everything()
    if args.stats:
        for t, seeds in sorted(runs.items()):
            print(t, sorted(seeds), {f"{m}": round(mean(rate(r, n, s) for r in seeds.values()), 1) for m, n, s in METRICS + [("top-10", 10, 1)]})
        return
    page = Path(args.template).read_text(encoding="utf-8")
    for marker, chart in {
        "{{CHART_GROUPS}}": chart_groups(second),
        "{{CHART_PILOTS}}": chart_pilots(first, second),
        "{{CHART_RANKS}}": chart_rank_change(second["B_cem_rerank"]),
        "{{CHART_TEMPERATURE}}": chart_temperature(runs),
    }.items():
        if marker not in page:
            raise ValueError(f"template is missing {marker}")
        page = page.replace(marker, chart)
    Path(args.output).write_text(page, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
