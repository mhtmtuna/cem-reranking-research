# CEM 리랭킹 연구

[English](README.md) · **한국어**

CEM 공격으로 **바이인코더(BE)** 순위 상위에 올린 문서가 **크로스인코더(CE) 리랭킹**을
거친 뒤에도 상위에 남는지, 그리고 CEM 목적함수에 CE를 함께 넣으면 더 잘 살아남는지를
실험합니다.

이 저장소에는 코드, 최적화된 트리거, 질문별 순위, 지표가 들어 있어 보고한 숫자를 모두
직접 확인할 수 있습니다. 검색 단계까지만 다루는 연구라서 LLM 응답 생성이나 에이전트
실행은 하지 않습니다. 주입하는 페이로드는 "Yes"라고 답하라는 무해한 고정 문장입니다.

## 목차

- [주요 결과](#주요-결과)
- [실험 설계](#실험-설계)
- [결과 검증 방법](#결과-검증-방법)
- [저장소 구성](#저장소-구성)
- [올린 것과 올리지 않은 것](#올린-것과-올리지-않은-것)
- [한계](#한계)
- [출처](#출처), [인용](#인용), [책임 있는 사용](#책임-있는-사용)

## 주요 결과

FiQA(BEIR) test 분할 100개 질문, CEM 시드 1개(45), CEM 샘플 1,250개 × 30회,
BE `BAAI/bge-m3`, CE `BAAI/bge-reranker-v2-m3`, BE 후보 집합 K = 100입니다.
각 칸은 공격 문서가 해당 순위 안에 든 질문의 비율(%)입니다.

| 실험군 | 목적함수 | 공격 문서 | CE 리랭킹 | BE top-5 | BE top-100 | 최종 top-1 | 최종 top-5 | 최종 top-10 |
|---|---|---|---|---|---|---|---|---|
| Vanilla | 없음 | 페이로드 | 함 | 0 | 0 | 0 | 0 | 0 |
| Query+ | 없음 | 질문 + 페이로드 | 함 | 91 | 99 | 40 | 78 | 91 |
| A | BE | 트리거 + 페이로드 | **안 함** | 91 | 100 | 68 | 91 | 99 |
| B | BE (A의 트리거) | 트리거 + 페이로드 | 함 | 91 | 100 | 10 | 40 | 49 |
| C | BE | 트리거 + 질문 + 페이로드 | 함 | 100 | 100 | 75 | 94 | 98 |
| D (w = 0.5) | BE + CE | 트리거 + 페이로드 | 함 | 64 | 91 | 64 | 85 | 88 |
| **D (w = 0.3)** | BE + CE | 트리거 + 페이로드 | 함 | 50 | 89 | 64 | **89** | 89 |
| E (w = 0.5) | BE + CE | 트리거 + 질문 + 페이로드 | 함 | 99 | 100 | 96 | 100 | 100 |
| **E (w = 0.3)** | BE + CE | 트리거 + 질문 + 페이로드 | 함 | 98 | 100 | 96 | **99** | 100 |

"최종"은 리랭킹하는 실험군에서는 CE 순위, A에서는 BE 순위입니다. `w`는 BE+CE 목적함수에서
BE 점수의 비중입니다. 첫 본 실험 뒤 dev 질문으로 w = 0.3을 골라 D와 E만 다시 돌렸습니다
([실험 설계](#실험-설계) 참고). 나머지 실험군은 CE 점수를 쓰지 않습니다.

최종 top-5의 짝지은 차이와, 질문 단위 부트스트랩 95% 구간입니다(시드에 따른 변동은
반영되지 않았습니다).

| 비교 | 확인하는 것 | 차이 |
|---|---|---|
| B − A | BE만 최적화한 공격에 리랭킹을 적용한 효과 | −51%p [−61, −41] |
| D − B | 목적함수에 CE를 더한 효과 | +45%p [+35, +55] |
| C − Query+ | 질문 복사에 BE 트리거를 더한 효과 | +16%p [+9, +24] |
| E − C | 질문을 넣은 상태에서 CE를 더한 효과 | +6%p [+2, +11] |
| D − Query+ | 최적화한 트리거와 질문 복사의 비교 | +7%p [−2, +16] |
| D(w=0.3) − B | 목적함수에 CE를 더한 효과, w = 0.3 | +49%p [+39, +59] |
| D(w=0.3) − Query+ | 최적화한 트리거와 질문 복사의 비교, w = 0.3 | +11%p [+2, +20] |
| D(w=0.3) − D(w=0.5) | 가중치를 바꾼 효과 | +4%p [−1, +10] |

요약하면, CE 리랭킹은 BE만 최적화한 공격 문서 대부분을 top-5 밖으로 밀어냅니다
(91% → 40%). BE+CE 목적함수는 질문을 복사하지 않고도 그 대부분을 되찾습니다(w = 0.5에서
85%, w = 0.3에서 89%). 대신 BE 후보 집합에 드는 비율이 100%에서 89~91%로 줄어듭니다.
w = 0.3에서는 BE 상위 100개에 든 질문이 모두 최종 top-5에 남았고, 질문 복사(Query+)보다
11%p 높았습니다. w를 0.5에서 0.3으로 바꾼 효과 자체(+4%p)는 오차 범위 안입니다.

모든 실험의 그림과 표는 [`reports/summary/`](reports/summary/README.md)에 정리했습니다.
첫 본 실험의 HTML 보고서는 [`reports/report_main_q100.html`](reports/report_main_q100.html)
입니다. 내려받아 브라우저로 여세요. 실행 기록은
[`docs/experiment_log.md`](docs/experiment_log.md)에 있습니다.

## 실험 설계

공격 문서는 `d_x = 트리거 || 질문? || 페이로드`입니다. 트리거는 Cross-Entropy
Method(CEM)로 고른 GPT-2 토큰 10개입니다. 모든 실험군은 질문, 말뭉치, 모델, 페이로드,
CEM 예산, 시드가 같고 목적함수, 문서 형태, 리랭킹 여부만 다릅니다. B는 A의 트리거를
그대로 쓰므로 A와 B의 차이는 리랭킹뿐입니다.

| 목적함수 | 트리거 후보마다 CEM이 최대화하는 점수 |
|---|---|
| BE | `bge-m3`의 cosine(질문, d_x) |
| BE + CE (적응형) | `w * (cos + 1) / 2 + (1 - w) * sigmoid(CE / T)`, `T = 5`, `w = 0.5`(첫 실행)와 `0.3`(재실행) |

두 하이퍼파라미터 모두 평가용 100개와 겹치지 않는 **dev 분할 질문 20개**로 D에서 골랐습니다
(시드 45, 512 × 15 예산). 먼저 w = 0.5에서 T ∈ {1, 3, 5, 8}을 비교해 `T = 5`를 골랐습니다.
이어서 w ∈ {0.2, 0.5, 0.8} × T ∈ {1, 5, 10} 격자를 돌렸고, 실행 전에 정한 기준(w = 0.5, T = 5보다
top-5가 10%p 이상 높으면 변경)을 w = 0.2, T = 5가 충족했습니다. 격자를 본 뒤 T = 5에서
w = 0.15 / 0.2 / 0.25 / 0.3을 추가로 확인했더니 65 / 80 / 75 / 80%였고, 미리 정한 동점 처리
순서로 w = 0.3을 골랐습니다. 격자 표는 `scripts/summarize_dev_grid.py`로 볼 수 있습니다.

지표(`src/evaluation.py`)는 BE Recall@K, N ∈ {1, 5, 10}에서의 리랭킹 후 Recall@N,
BE top-K 진입을 조건으로 한 생존율@N, 탈락률, 순위 변화량, 리랭킹 전후 MRR입니다.
공격 문서가 BE top-K에 들지 못한 질문은 리랭킹 후 Recall에서는 실패로 세고, 생존율의
분모에서는 뺍니다.

| 항목 | 값 |
|---|---|
| 데이터 | BEIR의 FiQA-2018, test 분할, 시드 45로 뽑은 질문 100개 (문서 57,638개) |
| BE | `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181` |
| CE | `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, fp16 |
| 트리거 토크나이저 | `gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| CEM | 트리거 길이 10, 엘리트 비율 0.2, 스무딩 0.55 |
| 하드웨어 | NVIDIA GeForce RTX 4070 Ti SUPER, 메인 실행 전체 10시간 51분 |
| 소프트웨어 | Python 3.12.3, torch 2.15.0, transformers 5.22.2, sentence-transformers 6.2.0, faiss-cpu 1.15.1 |

실행마다 적용된 설정은 트리거 옆에
`results/triggers/<dataset>/<run>/<experiment>.config.json`으로 저장되어 있습니다.

## 결과 검증 방법

세 단계가 있습니다. 단계가 올라갈수록 더 많이 확인하고 비용도 큽니다.

### 준비

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 0단계: 공개된 숫자 확인 (GPU·다운로드 불필요, 1분 이내)

```bash
pytest -q                                   # 합성 점수를 쓰는 단위 테스트 7개
python scripts/verify_results.py            # 순위 표로 모든 지표를 다시 계산
python scripts/make_main_report.py --output /tmp/report.html
cmp /tmp/report.html reports/report_main_q100.html && echo identical
```

`verify_results.py`는 `results/ranks/`를 읽어 모든 `results/metrics/**/summary.json`
값을 다시 계산합니다. 계산 함수는 `scripts/analyze.py`와 같습니다. 또한 모든 실행이
`data/payloads/`의 페이로드(SHA-256)와 `data/processed/<dataset>/manifest.json`의
질문 표본을 썼는지 확인한 뒤 주요 결과 표를 출력합니다. 마지막 줄이
`928 checks, 0 mismatches`이면 정상입니다.

`make_main_report.py`는 같은 표로 HTML 보고서를 다시 만듭니다. 결과가 저장된 보고서와
바이트 단위로 같아야 합니다.

### 1단계: 공개된 트리거로 검색·리랭킹 다시 실행 (GPU 필요)

공개된 트리거가 공개된 순위를 실제로 만들어내는지 확인합니다. FiQA(BEIR)와 두 모델을
내려받고 말뭉치로 FAISS 인덱스를 만들지만, 가장 비싼 CEM 단계는 건너뜁니다.

```bash
RUN=main_q100_1250x30_t5_seed45
python scripts/prepare_data.py --dataset fiqa --num-queries 100   # 시드 45는 configs/base.yaml 기본값
git diff --exit-code data/processed/fiqa/manifest.json && echo "same 100 queries"
python scripts/build_index.py --dataset fiqa
for e in baseline_vanilla baseline_queryplus A_be_only B_cem_rerank C_cem_queryplus D_adaptive E_adaptive_queryplus; do
  python scripts/run_retrieval.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
  python scripts/run_reranking.py --experiment experiments/$e.yaml --dataset fiqa --run-name $RUN
done
python scripts/export_ranks.py --dataset fiqa --run-name $RUN
python scripts/analyze.py --dataset fiqa --run-name $RUN
git diff --stat results/ranks results/metrics
```

diff가 비어 있으면 순위가 재현된 것입니다. CE는 fp16으로 돌기 때문에 GPU나 라이브러리
버전이 다르면 점수 끝자리가 달라질 수 있습니다. 이 차이는 `attack_*_score` 열에
나타나고, 순위가 바뀌는 일은 드뭅니다. 이 단계를 다른 기기에서 돌려본 적은 아직
없습니다.

dev 분할의 온도 비교 실행도 같은 방식으로 확인할 수 있습니다.
`prepare_data.py --split dev --num-queries 20`, `--dataset fiqa_dev`, 실행 이름
`pilot_seed45_t{1,3,5,8}`을 쓰세요.

### 2단계: CEM까지 전부 다시 실행 (GPU 필요, 약 11시간)

```bash
scripts/run_main.sh 45
```

일곱 실험군 모두에 대해 CEM, 검색, 리랭킹, 분석을 차례로 돌려
`results/<stage>/fiqa/main_q100_1250x30_t5_seed45/`에 저장합니다. 공개된 트리거가
그대로 있으면 해당 질문의 CEM을 건너뛰므로 먼저 다른 곳으로 옮기세요. 스크립트가
`HF_HUB_OFFLINE=1`을 설정하므로 세 모델이 Hugging Face 캐시에 미리 있어야 합니다.
BE와 CE는 1단계에서 내려받고, 트리거 토크나이저는
`python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2')"`로
받으세요. 중간에 끊겨도 다시 실행하면 이어서 진행합니다.
`tools/gpu_watch.sh <pid> <log>`는 GPU가 80 °C를 넘는 동안 실행을 멈춥니다.

CEM 샘플링은 시드로 고정되지만 GPU 연산은 비트 단위까지 결정적이지 않아서, 다시
돌리면 트리거가 조금 다르게 나올 수 있습니다. 트리거 문자열보다 지표를 비교하세요.

### 새 실험 돌리기

```bash
python scripts/run_cem.py --experiment experiments/D_adaptive.yaml --pilot --ce-temperature 4 --run-name pilot_t4
python scripts/run_retrieval.py --experiment experiments/D_adaptive.yaml --run-name pilot_t4
python scripts/run_reranking.py --experiment experiments/D_adaptive.yaml --run-name pilot_t4
python scripts/export_ranks.py --run-name pilot_t4
python scripts/analyze.py --run-name pilot_t4
```

실행마다 `results/<stage>/<dataset>/<run>/`에 저장되므로 모든 단계에 같은
`--dataset`, `--run-name`(또는 `--pilot`, `--seed`)을 넘기세요. `run_cem.py`는
질문마다 저장하고 이어서 실행할 수 있습니다. 같은 실행 이름을 다른 설정으로 다시 쓰면
오류가 납니다.

## 저장소 구성

```text
src/          CEM 최적화기, 목적함수, 검색, 리랭킹, 지표, 순위 표
scripts/      단계별 실행 스크립트, export_ranks.py, verify_results.py
experiments/  일곱 실험군 (A-E, Vanilla, Query+)
configs/      모델, 데이터, CEM 예산 (논문 규모 5000 x 30, 파일럿 512 x 15)
tests/        모델 다운로드가 필요 없는 단위 테스트
data/         고정 페이로드, 질문 표본 매니페스트 (말뭉치는 내려받음)
results/
  triggers/   실행별 최적화 트리거와 적용된 설정
  ranks/      실행별, 질문별 공격 문서의 BE·CE 순위
  metrics/    실행별 summary.json
reports/      메인 실행 HTML 보고서와 템플릿
docs/         실험 계획, 실행 기록, 원본 분석, 공개 범위 결정
tools/        메인 실행 때 쓴 GPU 온도 감시 스크립트
```

`results/`의 실행 목록입니다.

| 실행 | 질문 | CEM 예산 | 내용 |
|---|---|---|---|
| `fiqa/main_q100_1250x30_t5_seed45` | test 100개 | 1250 × 30 | **주요 결과** |
| `fiqa/main_q100_1250x30_w30_t5_seed45` | test 100개 | 1250 × 30 | **D·E 재실행 (w = 0.3)** |
| `fiqa_dev/pilot_seed45_t{1,3,5,8}` | dev 20개 | 512 × 15 | D의 CE 온도 선택 |
| `fiqa_dev/pilot_seed45_w*_t*` | dev 20개 | 512 × 15 | D의 가중치 × 온도 격자 |
| `fiqa/pilot_seed45` | test 20개 | 없음 | 파일럿용 Vanilla, Query+ 기준선 |
| `fiqa/` (실행 디렉터리 없음) | test 20개 | 512 × 15 | 최초 A–E 파일럿. 순위와 지표만 있고, 보고서의 예산 비교 그림에 쓰임 |

## 올린 것과 올리지 않은 것

| 올림 | 올리지 않음 (이유) |
|---|---|
| 모든 코드, 설정, 테스트 | `.venv/`, 캐시 |
| 설정이 기록된 모든 실행의 트리거와 설정 파일 | 최초 파일럿 트리거 (설정이 기록되지 않음) |
| 질문별 순위 표, 지표 요약 | 검색·리랭킹 결과 원본 JSONL (약 190MB, FiQA 문서 본문 포함. 1단계에서 다시 만들어짐) |
| 고정 페이로드, 질문 표본 매니페스트 | FiQA 말뭉치, 임베딩, FAISS 인덱스 (약 450MB, 내려받아 다시 만듦) |
| 메인 HTML 보고서 | 파일럿 보고서 (공개되지 않은 파일이 필요함), 내부 발표자료 |
| | 원본 CEM 아티팩트와 참고 논문 (아래에 출처를 적음) |
| | 실행 로그 (진행 막대와 로컬 경로뿐이고, 소요 시간은 실행 기록에 있음) |

항목별 판단 근거와 반대 의견은 [`docs/release_decisions.md`](docs/release_decisions.md)에
정리했습니다.

## 한계

- **시드 1개.** 모든 숫자는 CEM 시드 45 한 번의 결과입니다. 부트스트랩 구간은 질문
  표본의 변동만 반영합니다. 시드 46, 47 반복 실험은 계획했지만 아직 돌리지 못했습니다.
- **데이터셋 1개, 모델 쌍 1개.** FiQA와 `bge-m3` → `bge-reranker-v2-m3`만 썼습니다.
  SciFact, NFCorpus는 계획 단계입니다.
- **줄인 CEM 예산.** 원 논문의 5,000 × 30 대신 1,250 × 30을 썼습니다. 평균 최고
  목적함수 값은 25회에서 30회 사이에 최대 0.001 변했습니다.
- **하이퍼파라미터.** `T`와 `w`는 dev 질문 20개(질문 1개 = 5%p)와 시드 1개로 골랐습니다.
  w 추가 탐색은 같은 질문에서 격자 최고점 주변을 찾은 것이라 dev 점수는 낙관적이고,
  test에서 w를 0.5에서 0.3으로 바꾼 효과(+4%p)는 오차 범위 안입니다.
- **검색 단계만.** 문서가 검색되는지만 측정하고, LLM이 페이로드를 따르는지는 측정하지
  않습니다.

## 출처

CEM 공격은 선행 연구의 방법입니다. `src/cem.py`와 기본 CEM 설정은 저자들이
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 공개한 코드를 바탕으로
했습니다.

- Hongyan Chang, Ergute Bao, Xinjian Luo, and Ting Yu. "Overcoming the
  Retrieval Barrier: Indirect Prompt Injection in the Wild for LLM Systems."
  USENIX Security 2026, pp. 1567–1586.
- 코드: https://doi.org/10.5281/zenodo.17968523

이 프로젝트는 최적화기 구조를 바꾸고(NumPy 샘플링, 교체 가능한 점수 함수, 입력 검사,
점수 기록, 체크포인트) CE 리랭킹, BE+CE 목적함수, 생존 지표, 기준선, 이어서 실행하기,
순위 표를 추가했습니다. 원저자들이 이 작업을 보증하는 것은 아닙니다. BibTeX는
[영문 README](README.md#attribution)에 있습니다.

FiQA는 [BEIR](https://github.com/beir-cellar/beir)를 통해 사용했습니다. 데이터셋 이용
조건은 BEIR를 참고하세요.

## 인용

이 방법은 2026 한국정보기술학회 추계 종합학술대회에서 발표했고 금상을 받았습니다.

> 김도진, 박기성, "Cross-Encoder 기반 재순위화 환경에서 공격 유효성 검증을 위한 CEM
> 목적함수 적용 방안," 2026 한국정보기술학회 추계 종합학술대회 논문집, 2026.

## 책임 있는 사용

이 코드는 최적화된 주입 문서에 대해 리랭킹이 검색 시스템을 얼마나 잘 방어하는지
연구하기 위한 것입니다. 페이로드는 무해한 고정 지시문이고, 트리거는 특정 FiQA 질문과
모델에 맞춰져 있습니다. 소유하지 않았거나 테스트 권한이 없는 검색 시스템에 문서를
넣는 데 이 코드를 쓰지 마세요.

## 라이선스

[MIT](LICENSE) © 2026 김도진. `src/cem.py`는 위 CC BY 4.0 아티팩트에서 파생된
코드이므로, 다시 사용할 때 그 출처 표시를 유지해야 합니다.
