# 프로 플레이스타일 모방 강화학습 AI (TETR.IO 시즌 2 1대1 대전)

세계 챔피언 **5han**의 리플레이를 기반으로, **고유한 인간 플레이스타일을 보존하면서도 실전 1대1 승률과 안정성까지 끌어올리는 강화학습(BC + RL) 파이프라인**과 **인간 데이터 0% 순수 탐색 강화학습 대조군(RL Only · Rust 6-Ply CEM)**을 구현·비교한 프로젝트입니다.

> **인터랙티브 HTML 보고서 (18슬라이드 · 애니메이션 GIF 포함)**: [`docs/5han_report/5han_style_report.html`](docs/5han_report/5han_style_report.html)

<p align="center">
  <img src="docs/5han_report/slide_assets/s12_h2h_tetrio_ui.gif" alt="1대1 실전 대전: BC + RL vs RL Only" width="49%">
  <img src="docs/5han_report/slide_assets/s17_four_boards_56.gif" alt="동일 7-Bag 4개 보드 비교 (실제 5han / BC / BC + RL / RL Only)" width="49%">
</p>

---

## 1. 프로젝트 개요 및 3대 학습 패러다임

모던 테트리스 최상위권(TETR.IO 시즌 2)에서는 극소수 최상위권(1-3위권)을 제외하면 상위 랭커 간에도 실력·템포 격차가 매우 큽니다. 기존 테트리스 봇이나 순수 강화학습(**RL Only**)은 매우 강하지만 낮은 보드에서 비직관적인 소형 스핀을 연발해 인간 프로와 대전하는 감각을 주지 못합니다. 본 프로젝트는 야구 **Trajekt Arc**처럼 특정 프로(세계 챔피언 **5han**)의 스타일을 재현하는 1대1 스파링 AI를 목표로 다음 3가지 패러다임을 동일 환경·동일 지표로 비교합니다.

1. **`BC` (Supervised Imitation)**: X+ 137명(1,082경기 · 약 307만 수) 사전학습 백본 위에 5han 학습 85경기(113,180수)를 파인튜닝한 **`SpatialAfterstateV5`** (Tri-Branch Afterstate + Hold-Aware Set-Transformer).
2. **`BC + RL` (Danger-Gated KL-PPO + GAIL)**: 안전 구간에서는 강한 KL 제약($\beta_{\text{safe}}=0.45$)으로 5han 스타일을 잠그고, 고층·대기 가비지 위기 구간에서만 제약을 열어($\beta_{\text{danger}}=0.015$) 치명적 자폭 확률을 제거하며, 8수 시퀀스 **GAIL** 판별기로 5han의 다수(multi-step) 전술 리듬을 보강.
3. **`RL Only` (Zero-Human Rust 6-Ply CEM)**: 인간 기보 0%, 자체 구현 **Rust Level-2 비트보드 엔진**(`12스레드 Rayon`, `6-Ply Beam Search`)으로 32개 보드 피처 가중치를 **CEM(Cross-Entropy Method)** 170세대 자기대전 진화한 대조군.

---

## 2. 핵심 실험 결과 (192경기 X+ 대전 · 3-Seed 95% 신뢰구간)

모든 평가는 고정 192경기 X+ 테스트 스위트(3.5 PPS, 공식 RAW APP) 및 5개 전술 분포 **Jensen-Shannon 발산(JS 거리)**, 32차원 비선형 **3종 튜링 분류기(LR · RF · GB, 50% = 인간 구분 불가)**로 수행했습니다.

### 2.1 3대 패러다임 비교

| 모델 | 5han Test Top-1 (%) | 192경기 승률 (`T=0`) | `T=1` 승률 (분포 진단) | RAW APP (APM) | JS 스타일 거리 (↓) | 3종 튜링 구분율 (50%=인간) | 평균 보드 높이 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **실제 5han (인간 기준)** | — | — | — | — | **0.0021** | **50.6%** | **9.36줄** |
| **`BC`** | **69.71%** | 65.4 ± 6.7% | 34.1 ± 6.6% | 0.837 (175.6) | 0.0233 | 74.8% | 8.95줄 |
| **`BC + RL` (Danger-Gated + GAIL, 3-Seed)** | **68.32 ± 0.45%** | **70.5 ± 4.2%** | **52.9 ± 6.2%** | **0.841 (176.5)** | **0.0208 ± 0.0015** | **73.1 ± 3.0%** | **8.78줄** |
| **`RL Only` (Rust 6-Ply CEM, G170)** | 23.25% | **97.9 ± 2.0%** | — | **0.997 (209.1)** | 0.0363 | **97.3%** | 5.16줄 |

- **`BC + RL`은 `BC` 대비 파레토 우위 달성**: 실전 승률 **`+5.1%p`**(65.4% → 70.5%), 정책 분포 스트레스 테스트(`T=1.0`) **`+18.8%p`**(34.1% → 52.9%)를 동시에 개선하면서 5han 스타일 유사도(`JS 0.0233 → 0.0208`, `Turing 74.8% → 73.1%`)까지 향상.
- **`RL Only`와의 극명한 대비**: `RL Only`는 97.9% 승률(APP 0.997)을 달성하지만, 평균 보드 높이 **5.16줄**과 미니 스핀 **39.3%** 위주의 비인간적 스태킹으로 튜링 분류기에 **97.3%** 즉시 적발.

<p align="center">
  <img src="docs/5han_report/slide_assets/attack_style_overview.png" alt="공격 수단 비율 및 보드 높이·튜링 비교" width="88%">
</p>

### 2.2 BC 기반 5종 강화학습 알고리즘 비교 (`Seeds: 42, 100, 2026`)

| 알고리즘 | Test Top-1 (%) | 192경기 승률 (`T=0`) | `T=1` 승률 (분포 진단) | JS 거리 (↓) | 튜링 평균 (%) | `KL_safe` | `KL_crisis` | 위기 선택성 (`crisis/safe`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure PPO (`β=0`) | 64.94 ± 0.06 | 63.9 ± 6.9 | 50.0 ± 1.1 | 0.0397 ± 0.0079 | 78.2 ± 6.0 | 0.3532 | 0.2937 | 0.83x |
| Uniform KL-PPO (`β=0.08`) | 67.78 ± 0.32 | 67.7 ± 6.2 | 54.9 ± 3.4 | 0.0255 ± 0.0016 | 75.1 ± 3.2 | 0.1146 | 0.1216 | 1.06x |
| Uniform KL-GRPO (`β=0.08`) | 67.64 ± 1.14 | 68.1 ± 3.9 | **60.2 ± 7.2** | 0.0293 ± 0.0109 | 73.4 ± 3.5 | 0.2219 | 0.1979 | 0.89x |
| Danger-Gated KL-PPO | **68.32 ± 0.57** | **70.6 ± 4.5** | 46.5 ± 8.7 | 0.0269 ± 0.0061 | 73.8 ± 1.2 | **0.0594** | 0.1205 | **2.04 ± 0.60x** |
| **Danger-Gated + GAIL KL-PPO** | **68.32 ± 0.45** | **70.5 ± 4.2** | **52.9 ± 6.2** | **0.0208 ± 0.0015** | **73.1 ± 3.0** | **0.0661** | 0.1100 | **1.67 ± 0.11x** |

---

## 3. 사전학습·릴리즈 모델 다운로드 및 빠른 실행

### 3.1 환경 설치 (Python 3.11+)

```bash
# uv 사용 시 (권장)
uv sync --extra test

# 또는 표준 pip 사용 시
pip install -e ".[test]"
```

### 3.2 릴리즈 모델 배치 (`release_models/`)

용량이 큰 학습 체크포인트와 사전 빌드 Rust 라이브러리는 Git 저장소 본문에 포함하지 않고, **GitHub Releases (`tetrio_5han_release_models.zip`, 약 32.0 MB)** 로 배포합니다. 압축을 해제해 저장소 루트의 `release_models/` 디렉터리에 배치하면 별도 학습이나 Rust 컴파일 없이 즉시 실행할 수 있습니다.

| 파일명 | 크기 | 설명 |
| :--- | :---: | :--- |
| `bc_5han.pt` | 8.53 MB | Stage 2 지도학습 `BC` 모델 (`SpatialAfterstateV5`) |
| `bc_rl_5han_seed42.pt` | 8.53 MB | 최종 **`BC + RL` (Danger-Gated + GAIL)** 모델 (Seed 42 · 대표 릴리즈) |
| `bc_rl_5han_seed100.pt` | 8.53 MB | 최종 `BC + RL` 모델 (Seed 100) |
| `bc_rl_5han_seed2026.pt` | 8.53 MB | 최종 `BC + RL` 모델 (Seed 2026) |
| `rl_only_rust_6ply.json` | 1.8 KB | 최종 **`RL Only`** (Rust 6-Ply Beam Search CEM · G170) 가중치 |
| `tetrio_rust_engine.dll` | 0.75 MB | Windows x86_64 네이티브 Rust 엔진 (`cdylib`, Zero-Copy `ctypes` 연동) |

> Linux/macOS 환경에서 `RL Only`를 실행하거나 Windows에서 직접 재빌드하려면 `rust_engine/`에서 `cargo build --release`를 실행하세요. (`rl_algo/rust_search.py`가 `rust_engine/target/release/`와 `release_models/`를 자동으로 탐색합니다.)

### 3.3 로컬 웹 아레나 실행 (실시간 1대1 관전 · 스파링)

```bash
python web_server.py --port 8765
```

브라우저에서 `http://127.0.0.1:8765`에 접속하면 `release_models/`의 5종 릴리즈 모델(`[Release] BC + RL`, `[Release] BC`, `[Release] RL Only`)과 휴리스틱 상대를 자유롭게 선택해 1대1 대전을 실시간으로 재생할 수 있습니다.

---

## 4. 검증 · 학습 · 평가 재현 명령어

### 4.1 단위·통합 테스트 및 Rust 물리 정합성 검증

```bash
# 전체 56개 단위·통합 테스트 (시즌 2 룰, 리플레이 파서, BFS, 웹 아레나 API)
pytest -q

# Rust Level-2 고속 엔진 빌드 (선택 · Windows는 release_models/tetrio_rust_engine.dll 포함)
cd rust_engine
cargo build --release
cd ..

# Rust 엔진 3단계 필수 검증 (시즌 2 전투 물리 1,152개 조합 오차 0건 + 속도 벤치마크)
python rust_engine/verify_and_benchmark.py
```

### 4.2 학습 파이프라인 재현 (리플레이 데이터 보유 시)

```bash
# 1) Stage 2 BC (X+ 사전학습 백본 기반 5han 파인튜닝)
python finetune_bc_v4.py --help

# 2) Stage 3 5종 강화학습 x 3-Seed (42, 100, 2026) 일괄 실행 및 평가
python run_v4_experiments.py --seeds 42 100 2026

# 3) RL Only (Rust 6-Ply Beam Search CEM 자기대전 진화)
python -m rl_algo.train_rust_alien --help
```

### 4.3 공식 평가 스위트 재현

```bash
# BC + 5종 RL 3-Seed 192경기 + 튜링 + KL 선택성 평가 -> results/v4_final/
python -m rl_eval.evaluate_v3 --help

# RL Only (Rust 5-6 Ply) vs BC / BC + RL 종합 비교 -> results/rust_alien_comparison/
python -m rl_eval.evaluate_rust_alien --help
```

---

## 5. 저장소 구조

```text
.
├── engine/                       # TETR.IO 시즌 2 공식 규칙·회전(SRS+)·공격력·시뮬레이터
├── parser/                       # .ttr / .ttrm 리플레이 파서 및 1대1 동기화 추출기
├── models/                       # SpatialAfterstateV5 (Tri-Branch + Hold-Aware Set-Transformer)
├── rl_env/                       # 고속 비트보드 1대1 환경 (FastBoard, Tetrio1v1Env, AsyncVec1v1Env)
├── rl_algo/                      # Danger-Gated KL-PPO/GRPO, GAIL 판별기, Offline Critic, Rust/Numba 탐색
├── rl_eval/                      # 192경기 X+ 평가, 5종 전술 JS 거리, 3종 튜링 분류기, 비교 GIF 생성
├── rust_engine/                  # Rust Level-2 6-Ply Beam Search & 12스레드 Rayon CEM 크레이트
├── web/                          # 로컬 인터랙티브 1대1 웹 아레나 UI 및 효과음
├── tests/                        # 56개 단위·통합 테스트 (엔진, 파서, 시뮬레이터, 웹 API)
├── results/
│   ├── v4_final/                 # BC + 5종 RL 3-Seed 공식 평가 JSON · 표 · 그래프
│   └── rust_alien_comparison/    # RL Only (Rust 6-Ply) 비교 JSON · 진화 곡선 · 대전 GIF
├── docs/5han_report/
│   ├── 5han_style_report.html    # 최종 18슬라이드 보고서 (Zero-JS · 애니메이션 GIF 내장)
│   └── slide_assets/             # 보고서용 TETR.IO 스타일 애니메이션 GIF 및 비교 차트
├── finetune_bc_v4.py             # Stage 2 BC 학습 진입점
├── run_v4_experiments.py         # Stage 3 5종 RL x 3-Seed 자동화 러너
├── web_server.py                 # 로컬 웹 아레나 서버 (release_models/ 자동 인식)
└── pyproject.toml                # 프로젝트 메타데이터 및 의존성 정의
```
