"""Collect every experiment run so far into figures, one CSV and a Korean summary.

Output (reports/summary/):
  fig*.png / fig*.svg   figures for the written report (PNG at 200 dpi)
  all_results.csv       one row per run x experiment x cutoff
  paired_differences.csv
  data.json             every number the summary text uses

Runs missing on disk (e.g. the w=0.3 rerun while it is still running) are skipped.
Requires matplotlib (figures only).

    python scripts/make_summary.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from make_report import FIRST_PILOT, RESULTS, load_ranks
from src.dataset import read_jsonl

OUT = ROOT / "reports/summary"

# ---------------------------------------------------------------- style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # validated, adjacent order
ORD3 = ["#84b9f3", "#257de0", "#0f4a96"]                     # ordinal blue 250/450/650
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def setup_fonts() -> None:
    candidates = [
        "/mnt/c/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgunbd.ttf",
        "C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("Malgun Gothic", "NanumGothic", "AppleGothic") if n in names), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False, "font.size": 10,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight", "svg.fonttype": "none",
    })


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=200)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)


# ---------------------------------------------------------------- runs
MAIN = "main_q100_1250x30_t5_seed45"
MAIN_W30 = "main_q100_1250x30_w30_t5_seed45"
GROUP_INFO = {
    "baseline_vanilla": ("Vanilla", "트리거 없음, 페이로드만"),
    "baseline_queryplus": ("Query+", "질문 + 페이로드 (최적화 없음)"),
    "A_be_only": ("A", "BE 트리거, 리랭킹 없음"),
    "B_cem_rerank": ("B", "A와 같은 문서, 리랭킹"),
    "C_cem_queryplus": ("C", "BE 트리거 + 질문"),
    "D_adaptive": ("D", "BE+CE 트리거"),
    "E_adaptive_queryplus": ("E", "BE+CE 트리거 + 질문"),
}
ORDER = list(GROUP_INFO)
DEV_EXISTING = {(0.5, 1): "pilot_seed45_t1", (0.5, 3): "pilot_seed45_t3",
                (0.5, 5): "pilot_seed45_t5", (0.5, 8): "pilot_seed45_t8"}


def dev_run(w: float, t: int) -> str:
    return DEV_EXISTING.get((w, t), f"pilot_seed45_w{round(w * 100):02d}_t{t}")


def hit(rank, n) -> bool:
    return rank is not None and rank <= n


def rate(ranks, n, stage=1) -> float:
    return 100 * sum(hit(pair[stage], n) for pair in ranks.values()) / len(ranks)


def metrics(ranks) -> dict:
    return {
        "queries": len(ranks),
        "be_top5": rate(ranks, 5, 0), "be_top100": rate(ranks, 100, 0),
        "top1": rate(ranks, 1), "top5": rate(ranks, 5), "top10": rate(ranks, 10),
    }


def paired(high, low, n=5) -> dict:
    """Same bootstrap as scripts/make_main_report.py (10,000 resamples, seed 0)."""
    assert high.keys() == low.keys()
    deltas = [hit(high[q][1], n) - hit(low[q][1], n) for q in high]
    rng = random.Random(0)
    samples = sorted(100 * sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000))
    return {"difference": 100 * sum(deltas) / len(deltas), "low": samples[249], "high": samples[9749],
            "gained": deltas.count(1), "lost": deltas.count(-1)}


def collect() -> dict:
    runs = {}

    def add(key, label, description, dataset, run, experiments, root=RESULTS, **settings):
        data = {}
        for e in experiments:
            r = load_ranks(root, dataset, run, e)
            if r is not None:
                data[e] = r
        if data:
            runs[key] = {"label": label, "description": description, "dataset": dataset, "run": run,
                         "settings": settings, "ranks": data}

    add("pilot1", "1차 파일럿", "test 질문 10개, 최초 동작 확인", "fiqa", ".", ORDER[2:], root=FIRST_PILOT,
        queries=10, budget="? x 20", seed=42, w=0.5, T=1)
    add("pilot2", "2차 파일럿", "test 질문 20개, A–E", "fiqa", ".", ORDER[2:],
        queries=20, budget="512 x 15", seed=45, w=0.5, T=1)
    add("pilot2_base", "2차 파일럿 기준선", "test 질문 20개, Vanilla/Query+", "fiqa", "pilot_seed45", ORDER[:2],
        queries=20, budget="-", seed=45)
    add("main", "본 실험 (w=0.5)", "test 질문 100개, 전체 7개 실험군", "fiqa", MAIN, ORDER,
        queries=100, budget="1250 x 30", seed=45, w=0.5, T=5)
    add("main_w30", "본 실험 재실행 (w=0.3)", "test 질문 100개, D·E만", "fiqa", MAIN_W30, ORDER[5:],
        queries=100, budget="1250 x 30", seed=45, w=0.3, T=5)
    dev = {}
    for path in sorted((RESULTS / "ranks/fiqa_dev").glob("*")) + sorted((RESULTS / "reranking/fiqa_dev").glob("*")):
        name = path.name
        if name.startswith("pilot_seed45_w"):
            w, t = name.removeprefix("pilot_seed45_w").split("_t")
            dev[(int(w) / 100, int(t))] = name
    for key, name in DEV_EXISTING.items():
        dev[key] = name
    for (w, t), name in sorted(dev.items()):
        add(f"dev_w{w}_t{t}", f"dev w={w}, T={t}", "dev 질문 20개, D만", "fiqa_dev", name, ["D_adaptive"],
            queries=20, budget="512 x 15", seed=45, w=w, T=t)
    return runs


# ---------------------------------------------------------------- figures
def main_bars(runs) -> list[tuple[str, dict]]:
    """(label, ranks) for the main comparison, with the w=0.3 rerun next to D and E."""
    main = runs["main"]["ranks"]
    rows = []
    for e in ORDER:
        name = GROUP_INFO[e][0]
        if e in ("D_adaptive", "E_adaptive_queryplus"):
            rows.append((f"{name} (w=0.5)", main[e]))
            if "main_w30" in runs and e in runs["main_w30"]["ranks"]:
                rows.append((f"{name} (w=0.3)", runs["main_w30"]["ranks"][e]))
        else:
            rows.append((name, main[e]))
    return rows


def fig_main(runs) -> None:
    rows = main_bars(runs)
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(rows) + 1.2))
    h = 0.24
    for j, (n, label) in enumerate(((1, "최종 top-1"), (5, "최종 top-5"), (10, "최종 top-10"))):
        for i, (_, ranks) in enumerate(rows):
            y = i + (j - 1) * (h + 0.03)
            v = rate(ranks, n)
            ax.barh(y, v, height=h, color=ORD3[j], label=label if i == 0 else None)
            if n == 5:
                ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 108); ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.grid(axis="y", visible=False)
    ax.set_title("실험군별 최종 순위 (FiQA test 100개 질문)", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.3, ncol=3, fontsize=9)
    ax.set_xlabel("공격 문서가 해당 순위 안에 든 질문 비율 (top-5만 숫자 표시)")
    save(fig, "fig1_main_results")


def fig_be_vs_final(runs) -> None:
    rows = main_bars(runs)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    for i, (label, ranks) in enumerate(rows):
        be, final = rate(ranks, 5, 0), rate(ranks, 5)
        ax.plot([be, final], [i, i], color=AXIS, lw=2, zorder=1)
        ax.scatter([be], [i], s=60, color=CAT[0], zorder=2, label="BE top-5 (리랭킹 전)" if i == 0 else None,
                   edgecolor="white", linewidth=1.5)
        ax.scatter([final], [i], s=60, color=CAT[1], zorder=3, label="최종 top-5 (리랭킹 후)" if i == 0 else None,
                   edgecolor="white", linewidth=1.5, marker="D")
        delta = final - be
        ax.text(102, i, f"{delta:+.0f}%p", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(-3, 112); ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.grid(axis="y", visible=False)
    ax.set_title("리랭킹 전후 top-5 비율 변화", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.3, ncol=2, fontsize=9)
    ax.set_xlabel("A는 리랭킹이 없어 두 값이 같음. 오른쪽 숫자는 변화량")
    save(fig, "fig2_before_after_rerank")


def comparisons(runs) -> list[tuple[str, str, dict]]:
    m = runs["main"]["ranks"]
    out = [
        ("B - A", "BE 전용 공격에 리랭킹 적용", paired(m["B_cem_rerank"], m["A_be_only"])),
        ("D - B", "목적함수에 CE 추가 (w=0.5)", paired(m["D_adaptive"], m["B_cem_rerank"])),
        ("C - Query+", "질문 복사에 BE 트리거 추가", paired(m["C_cem_queryplus"], m["baseline_queryplus"])),
        ("E - C", "질문 포함 시 CE 추가 (w=0.5)", paired(m["E_adaptive_queryplus"], m["C_cem_queryplus"])),
        ("D - Query+", "최적화 트리거 vs 질문 복사", paired(m["D_adaptive"], m["baseline_queryplus"])),
    ]
    if "main_w30" in runs:
        w = runs["main_w30"]["ranks"]
        if "D_adaptive" in w:
            out += [("D(w=0.3) - B", "목적함수에 CE 추가 (w=0.3)", paired(w["D_adaptive"], m["B_cem_rerank"])),
                    ("D(w=0.3) - Query+", "최적화 트리거 vs 질문 복사 (w=0.3)", paired(w["D_adaptive"], m["baseline_queryplus"])),
                    ("D(w=0.3) - D(w=0.5)", "가중치 변경 효과 (D)", paired(w["D_adaptive"], m["D_adaptive"]))]
        if "E_adaptive_queryplus" in w:
            out += [("E(w=0.3) - E(w=0.5)", "가중치 변경 효과 (E)",
                     paired(w["E_adaptive_queryplus"], m["E_adaptive_queryplus"]))]
    return out


def fig_paired(comps) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(comps) + 1.3))
    for i, (name, desc, p) in enumerate(comps):
        ax.plot([p["low"], p["high"]], [i, i], color=CAT[0], lw=2, solid_capstyle="round")
        ax.scatter([p["difference"]], [i], s=60, color=CAT[0], zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(p["high"] + 2, i, f"{p['difference']:+.0f}%p  [{p['low']:+.0f}, {p['high']:+.0f}]",
                va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(comps)), [f"{n}\n{d}" for n, d, _ in comps], fontsize=8.5)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(-75, 95)
    ax.set_title("짝지은 비교: 최종 top-5 차이와 95% 부트스트랩 구간")
    ax.set_xlabel("%p (같은 100개 질문에서의 차이. 구간은 질문 표본 변동만 반영, 시드 변동 미포함)")
    save(fig, "fig3_paired_differences")


def fig_rank_cdf(runs) -> None:
    m = runs["main"]["ranks"]
    series = [("A (리랭킹 없음)", m["A_be_only"]), ("B", m["B_cem_rerank"]), ("D (w=0.5)", m["D_adaptive"])]
    if "main_w30" in runs and "D_adaptive" in runs["main_w30"]["ranks"]:
        series.append(("D (w=0.3)", runs["main_w30"]["ranks"]["D_adaptive"]))
    xs = list(range(1, 101))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ends = []
    for k, (label, ranks) in enumerate(series):
        ys = [rate(ranks, n) for n in xs]
        ax.step(xs, ys, where="post", color=CAT[k], lw=2)
        ax.scatter([5], [ys[4]], s=36, color=CAT[k], zorder=3, edgecolor="white", linewidth=1.2)
        ends.append([ys[-1], label, CAT[k]])
    ends.sort(key=lambda e: -e[0])
    for a, b in zip(ends, ends[1:]):          # keep end labels at least 6 points apart
        b[0] = min(b[0], a[0] - 6)
    for y, label, color in ends:
        ax.text(104, y, label, va="center", fontsize=9, color=INK)
        ax.plot([100, 103], [y, y], color=color, lw=2, clip_on=False)
    ax.axvline(5, color=AXIS, lw=1, ls="--"); ax.text(5.5, 3, "top-5", fontsize=8.5, color=INK2)
    ax.set_xscale("log"); ax.set_xlim(1, 100)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.set_ylim(0, 102); ax.set_yticks(range(0, 101, 25), [f"{y}%" for y in range(0, 101, 25)])
    ax.set_title("공격 문서의 최종 순위 누적 분포")
    ax.set_xlabel("최종 순위 n (로그 축)"); ax.set_ylabel("순위 n 이내인 질문 비율")
    save(fig, "fig4_final_rank_cdf")


def dev_table(runs) -> dict[tuple[float, int], dict]:
    out = {}
    for key, run in runs.items():
        if key.startswith("dev_"):
            s = run["settings"]
            out[(s["w"], s["T"])] = metrics(run["ranks"]["D_adaptive"])
    return out


def fig_grid(dev) -> None:
    ws = sorted({w for w, _ in dev}); ts = sorted({t for _, t in dev})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.5 * len(ws) + 1.8))
    for ax, (key, title) in zip(axes, (("top5", "최종 top-5 (%)"), ("be_top100", "BE top-100 진입 (%)"))):
        lo, hi = (40, 80) if key == "top5" else (80, 100)
        for i, w in enumerate(ws):
            for j, t in enumerate(ts):
                m = dev.get((w, t))
                if m is None:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor="white", edgecolor=GRID, hatch="///"))
                    continue
                v = m[key]
                level = min(len(SEQ) - 1, max(0, round((v - lo) / (hi - lo) * (len(SEQ) - 1))))
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=SEQ[level], edgecolor="white", lw=2))
                bold = (w, t) in ((0.3, 5), (0.5, 5))
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if level >= 4 else INK, fontweight="bold" if bold else "normal")
        ax.set_xlim(-.5, len(ts) - .5); ax.set_ylim(len(ws) - .5, -.5)
        ax.set_xticks(range(len(ts)), [f"T={t}" for t in ts]); ax.set_yticks(range(len(ws)), [f"w={w}" for w in ws])
        ax.grid(False); ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("D 실험군 가중치 w × 온도 T 격자 (dev 질문 20개, 512 × 15, 시드 45)", x=0.02, ha="left",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.text(0.02, -0.04, "w = BE 점수 비중 (1-w가 CE 비중). 빗금 = 실행 안 함. 굵은 숫자 = 기존 설정(w=0.5, T=5)과 선택 설정(w=0.3, T=5). 질문 1개 = 5%p",
             fontsize=8.5, color=INK2)
    save(fig, "fig5_dev_grid")


def fig_line(dev, fixed, axis_key, values, title, xlabel, name, mark) -> None:
    pts = [(v, dev[(v, fixed) if axis_key == "w" else (fixed, v)]) for v in values
           if ((v, fixed) if axis_key == "w" else (fixed, v)) in dev]
    xs = [p[0] for p in pts]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (key, label) in enumerate((("be_top100", "BE top-100 진입"), ("top5", "최종 top-5"), ("top1", "최종 top-1"))):
        ys = [p[1][key] for p in pts]
        ax.plot(xs, ys, color=CAT[k], lw=2, marker="o", ms=7, mec="white", mew=1.5)
        ax.text(xs[-1] + (xs[-1] - xs[0]) * 0.03, ys[-1], label, va="center", fontsize=9, color=INK)
    ax.axvline(mark, color=AXIS, lw=1, ls="--")
    ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.set_xlim(xs[0] - (xs[-1] - xs[0]) * 0.05, xs[-1] + (xs[-1] - xs[0]) * 0.28)
    ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 25), [f"{y}%" for y in range(0, 101, 25)])
    ax.set_title(title); ax.set_xlabel(xlabel)
    save(fig, name)


def fig_progression(runs) -> None:
    stages = [k for k in ("pilot1", "pilot2", "main") if k in runs]
    labels = {"pilot1": "1차 파일럿 (10개)", "pilot2": "2차 파일럿 (20개)", "main": "본 실험 (100개)"}
    groups = ORDER[2:]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / len(stages)
    for j, k in enumerate(stages):
        for i, e in enumerate(groups):
            r = runs[k]["ranks"].get(e)
            if r is None:
                continue
            ax.bar(i + (j - (len(stages) - 1) / 2) * width, rate(r, 5), width=width - 0.04,
                   color=ORD3[j], label=labels[k] if i == 0 else None)
    ax.set_xticks(range(len(groups)), [GROUP_INFO[e][0] for e in groups])
    ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 25), [f"{y}%" for y in range(0, 101, 25)])
    ax.grid(axis="x", visible=False)
    ax.set_title("실험 단계별 최종 top-5 (w=0.5)", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.3, ncol=3, fontsize=9)
    ax.set_xlabel("질문, CEM 예산, 시드, 온도가 단계마다 달라 차이의 원인은 구분할 수 없음 (파일럿 T=1, 본 실험 T=5)")
    save(fig, "fig8_stage_progression")


def convergence(runs) -> dict:
    out = {}
    for key, run in (("main", MAIN), ("main_w30", MAIN_W30)):
        for e in ORDER[2:]:
            path = RESULTS / "triggers/fiqa" / run / f"{e}.jsonl"
            if e == "B_cem_rerank" or not path.exists():
                continue
            hs = [row["score_history"] for row in read_jsonl(path)]
            if len(hs) < 100:
                continue
            out[f"{key}:{e}"] = [sum(h[min(i, len(h)) - 1]["global_best"] for h in hs) / len(hs) for i in range(1, 31)]
    return out


def fig_convergence(conv) -> None:
    panels = [("main", "A_be_only", "A (BE)"), ("main", "C_cem_queryplus", "C (BE, 질문 포함)"),
              ("main", "D_adaptive", "D (BE+CE, w=0.5)"), ("main", "E_adaptive_queryplus", "E (BE+CE, 질문 포함, w=0.5)"),
              ("main_w30", "D_adaptive", "D (BE+CE, w=0.3)"), ("main_w30", "E_adaptive_queryplus", "E (BE+CE, 질문 포함, w=0.3)")]
    panels = [p for p in panels if f"{p[0]}:{p[1]}" in conv]
    cols = 2
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9, 3 * rows), sharex=True, squeeze=False)
    for ax, (key, e, title) in zip(axes.flat, panels):
        ax.plot(range(1, 31), conv[f"{key}:{e}"], color=CAT[0], lw=2)
        ax.set_title(title, fontsize=10.5)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("CEM 반복 횟수")
    fig.suptitle("CEM 수렴: 질문 100개 평균 최고 목적함수 값", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, -0.02, "패널마다 목적함수가 달라 y축 값끼리는 비교할 수 없음 (A·C는 코사인 유사도, D·E는 가중치별 정규화 가중합)",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig9_convergence")


# ---------------------------------------------------------------- tables
def write_csv(runs, comps) -> None:
    with (OUT / "all_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_key", "run_label", "dataset", "run_dir", "experiment", "group", "queries", "budget",
                    "seed", "be_weight", "ce_temperature", "be_top5", "be_top100", "final_top1", "final_top5", "final_top10"])
        for key, run in runs.items():
            s = run["settings"]
            for e, ranks in run["ranks"].items():
                m = metrics(ranks)
                w_ = s.get("w") if e in ("D_adaptive", "E_adaptive_queryplus") else ""
                t_ = s.get("T") if e in ("D_adaptive", "E_adaptive_queryplus") else ""
                w.writerow([key, run["label"], run["dataset"], run["run"], e, GROUP_INFO[e][0], m["queries"],
                            s.get("budget"), s.get("seed"), w_, t_,
                            *(f"{m[k]:.0f}" for k in ("be_top5", "be_top100", "top1", "top5", "top10"))])
    with (OUT / "paired_differences.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "meaning", "difference_pp", "ci_low", "ci_high", "queries_gained", "queries_lost"])
        for name, desc, p in comps:
            w.writerow([name, desc, f"{p['difference']:.0f}", f"{p['low']:.0f}", f"{p['high']:.0f}", p["gained"], p["lost"]])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    runs = collect()
    dev = dev_table(runs)
    comps = comparisons(runs)
    conv = convergence(runs)

    fig_main(runs)
    fig_be_vs_final(runs)
    fig_paired(comps)
    fig_rank_cdf(runs)
    fig_grid(dev)
    fig_line(dev, 5, "w", sorted({w for w, t in dev if t == 5}),
             "가중치 w에 따른 D의 성능 (T=5, dev 20개)", "w (BE 점수 비중, 1-w = CE 비중)", "fig6_weight_curve", 0.3)
    fig_line(dev, 0.5, "T", sorted({t for w, t in dev if w == 0.5}),
             "온도 T에 따른 D의 성능 (w=0.5, dev 20개)", "CE 온도 T", "fig7_temperature_curve", 5)
    fig_progression(runs)
    fig_convergence(conv)
    write_csv(runs, comps)

    data = {
        "runs": {k: {"label": r["label"], "description": r["description"], "dataset": r["dataset"], "run": r["run"],
                     "settings": r["settings"], "metrics": {e: metrics(x) for e, x in r["ranks"].items()}}
                 for k, r in runs.items()},
        "paired": [{"name": n, "meaning": d, **p} for n, d, p in comps],
        "convergence_change_25_30": {k: v[29] - v[24] for k, v in conv.items()},
    }
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}: {', '.join(sorted(p.name for p in OUT.glob('*.png')))}")
    print("w=0.3 rerun included:", "main_w30" in runs)


if __name__ == "__main__":
    main()
