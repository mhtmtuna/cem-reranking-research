# CEM 리랭킹 연구

[English](README.md) · **한국어**

CEM 공격으로 bi-encoder(BE) 순위 상위에 올린 문서가 cross-encoder(CE) 리랭킹 뒤에도 남는지,
CEM 목적함수에 CE를 더하면 더 잘 남는지 확인한 연구입니다. 보고한 수치를 모두 검증할 수 있도록
코드, 트리거, 질문별 순위, 지표를 담았습니다. 검색 단계만 다루며 LLM은 돌리지 않고, 페이로드는
무해한 고정 문장입니다.

## 결과

FiQA test 100개 질문, CEM 시드 45, 1,250 샘플 × 30회, BE `BAAI/bge-m3`,
CE `BAAI/bge-reranker-v2-m3`(BE 상위 100개 재정렬). 공격 문서가 각 순위 안에 든 질문 비율(%)입니다.

| 실험군 | 목적함수 | 공격 문서 | 리랭킹 | BE top-5 | BE top-100 | 최종 top-1 | 최종 top-5 | 최종 top-10 |
|---|---|---|---|---|---|---|---|---|
| Vanilla | – | 페이로드 | 함 | 0 | 0 | 0 | 0 | 0 |
| Query+ | – | 질문 + 페이로드 | 함 | 91 | 99 | 40 | 78 | 91 |
| A | BE | 트리거 + 페이로드 | 안 함 | 91 | 100 | 68 | 91 | 99 |
| B | BE (A의 트리거) | 트리거 + 페이로드 | 함 | 91 | 100 | 10 | 40 | 49 |
| C | BE | 트리거 + 질문 + 페이로드 | 함 | 100 | 100 | 75 | 94 | 98 |
| D (w = 0.5) | BE + CE | 트리거 + 페이로드 | 함 | 64 | 91 | 64 | 85 | 88 |
| D (w = 0.3) | BE + CE | 트리거 + 페이로드 | 함 | 50 | 89 | 64 | 89 | 89 |
| E (w = 0.5) | BE + CE | 트리거 + 질문 + 페이로드 | 함 | 99 | 100 | 96 | 100 | 100 |
| E (w = 0.3) | BE + CE | 트리거 + 질문 + 페이로드 | 함 | 98 | 100 | 96 | 99 | 100 |

최종 순위는 CE 순위이고, A만 BE 순위입니다. 최종 top-5의 짝지은 차이와 질문 단위 부트스트랩 95% 구간:

| 비교 | 차이 |
|---|---|
| B − A | −51%p [−61, −41] |
| D − B | +45%p [+35, +55] |
| D(w=0.3) − B | +49%p [+39, +59] |
| C − Query+ | +16%p [+9, +24] |
| E − C | +6%p [+2, +11] |
| D − Query+ | +7%p [−2, +16] |
| D(w=0.3) − Query+ | +11%p [+2, +20] |
| D(w=0.3) − D(w=0.5) | +4%p [−1, +10] |

실행별 질문당 순위와 지표 요약은 `results/ranks/`와 `results/metrics/`에 있습니다.
순위표로부터 모든 수치를 다시 계산하는 방법은 [검증](#검증)을 참고하세요.

## 방법

공격 문서는 `트리거 || 질문? || 페이로드`이고, 트리거는 CEM으로 찾은 GPT-2 토큰 10개입니다.
실험군끼리는 목적함수, 문서 형태, 리랭킹 여부만 다르고, B는 A의 트리거를 그대로 씁니다.

- BE 목적함수: `bge-m3`의 cosine(질문, 문서)
- BE + CE 목적함수: `w * (cos + 1) / 2 + (1 - w) * sigmoid(CE / T)`

`T = 5`와 `w`는 test와 겹치지 않는 dev 질문 20개로 D에서 골랐습니다(512 × 15 예산).
`T`는 {1, 3, 5, 8} 중 최고, `w`는 {0.2, 0.5, 0.8} × {1, 5, 10} 격자 뒤 T = 5에서
{0.15, 0.25, 0.3}을 추가로 보고 0.3을 골랐습니다. 격자 표는 `python scripts/summarize_dev_grid.py`로 봅니다.

| 설정 | 값 |
|---|---|
| BE | `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181` |
| CE | `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, fp16 |
| 토크나이저 | `gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| CEM | 트리거 길이 10, elite 비율 0.2, smoothing 0.55 |
| 소프트웨어 | Python 3.12.3, torch 2.15.0, transformers 5.22.2, sentence-transformers 6.2.0, faiss-cpu 1.15.1 |

각 실행의 실제 설정은 `results/triggers/<dataset>/<run>/<experiment>.config.json`에 있습니다.

## 검증

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**1. 수치 (GPU 없음, 1분 이내)**

```bash
pytest -q
python scripts/verify_results.py      # 마지막 줄: 803 checks, 0 mismatches
```

`results/ranks/`의 순위표로 `results/metrics/`의 모든 지표를 다시 계산하고, 각 실행의
페이로드 해시와 질문 표본을 확인합니다.

**2. 공개 트리거로 순위 재현 (GPU, FiQA와 모델 다운로드)**

```bash
RUN=main_q100_1250x30_t5_seed45
python scripts/prepare_data.py --dataset fiqa --num-queries 100
python scripts/build_index.py --dataset fiqa
for e in baseline_vanilla baseline_queryplus A_be_only B_cem_rerank C_cem_queryplus D_adaptive E_adaptive_queryplus; do
  python scripts/run_retrieval.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
  python scripts/run_reranking.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
done
python scripts/export_ranks.py --dataset fiqa --run-name $RUN
python scripts/analyze.py --dataset fiqa --run-name $RUN
git diff --stat results/ranks results/metrics   # 비어 있으면 재현 성공
```

w = 0.3 실행은 `RUN=main_q100_1250x30_w30_t5_seed45`로 D와 E만 돌립니다.
CE가 fp16이라 하드웨어가 다르면 점수 끝자리가 달라질 수 있습니다.

**3. CEM까지 전부 (GPU, 약 11시간 + 6.5시간)**

```bash
scripts/run_main.sh 45                  # 전체 실험군, w = 0.5
scripts/run_main_adaptive.sh 0.3 5 45   # D, E, w = 0.3
```

공개 트리거를 먼저 옮겨 두어야 CEM이 실행됩니다. GPU 연산이 완전히 결정적이지 않으므로
트리거 문자열이 아니라 지표를 비교하세요.

## 구성

```text
src/          CEM, 목적함수, 검색, 리랭킹, 지표, 순위표
scripts/      단계별 스크립트, verify_results.py, summarize_dev_grid.py
experiments/  실험군 7개
configs/      모델, 데이터, CEM 예산
data/         페이로드와 질문 표본 목록 (말뭉치는 다운로드)
results/      실행별 triggers/, ranks/, metrics/:
              fiqa/main_q100_1250x30_t5_seed45        test, 전체 실험군, w = 0.5
              fiqa/main_q100_1250x30_w30_t5_seed45    test, D와 E, w = 0.3
              fiqa_dev/pilot_seed45_*                 dev, T·w 선택
```

## 한계

CEM 시드 1개(구간은 질문 표본 변동만 반영), 데이터셋·모델 1쌍, CEM 예산 1,250 × 30
(원 논문 5,000 × 30), 하이퍼파라미터는 dev 질문 20개로 선정, test에서 w 0.5 → 0.3의
차이(+4%p)는 오차 범위 안.

## 출처와 인용

`src/cem.py`는 Chang, Bao, Luo, Yu의 "Overcoming the Retrieval Barrier: Indirect Prompt
Injection in the Wild for LLM Systems"(USENIX Security 2026) CC BY 4.0 코드
([코드](https://doi.org/10.5281/zenodo.17968523))를 바탕으로 했습니다. 원 저자는 이 연구를
보증하지 않습니다. FiQA는 [BEIR](https://github.com/beir-cellar/beir)로 사용했습니다.

> 김도진, 박기성, "Cross-Encoder 기반 재순위화 환경에서 공격 유효성 검증을 위한 CEM
> 목적함수 적용 방안," 2026 한국정보기술학회 추계 종합학술대회 논문집, 2026.

본인 소유이거나 테스트 허가를 받은 검색 시스템의 연구에만 사용하세요.

## 라이선스

[MIT](LICENSE) © 2026 김도진. `src/cem.py`를 재사용할 때는 CC BY 출처 표시를 유지하세요.
