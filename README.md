# 프로 플레이스타일 모방 강화학습 AI (TETR.IO 시즌 2 1대1 대전)

- **팀 구성**: **1인 팀**
- **최종 발표 보고서 (PPT · 35슬라이드 · GIF 및 정량 그래프 포함)**: [20242261_전하진_강화학습개론_프로젝트보고서.pptx](docs/5han_report/20242261_전하진_강화학습개론_프로젝트보고서.pptx)
- **인터랙티브 보고서 (HTML · 18슬라이드 · GIF 내장)**: [`docs/5han_report/5han_style_report.html`](docs/5han_report/5han_style_report.html)
- **학습된 모델 다운로드 (바로 실행 가능)**: [`release_models/`](#6-학습된-모델-다운로드-및-실행-방법) (`BC`, `BC + RL` 3-Seed, `RL Only` Rust 6-Ply + 네이티브 엔진 포함)

세계 챔피언 **5han**의 리플레이를 기반으로, **고유한 인간 플레이스타일을 보존하면서도 실전 1대1 승률과 정책 안정성까지 끌어올리는 강화학습(`BC + RL`) 파이프라인**과 **인간 데이터 0% 순수 탐색 강화학습 대조군(`RL Only · Rust 6-Ply CEM`)**을 자체 TETR.IO 시즌 2 1대1 환경에서 구현·검증한 프로젝트입니다.

<p align="center">
  <img src="docs/5han_report/slide_assets/s12_h2h_tetrio_ui.gif" alt="1대1 실전 대전: BC + RL vs RL Only" width="49%">
  <img src="docs/5han_report/slide_assets/s17_four_boards_56.gif" alt="동일 7-Bag 4개 보드 비교 (실제 5han / BC / BC + RL / RL Only)" width="49%">
</p>

---

## 1. 프로젝트 주제 및 목표

모던 테트리스 최상위권(TETR.IO 시즌 2)에서는 극소수 최상위권(1-3위권)을 제외하면 상위 랭커 간에도 실력·템포 격차가 매우 큽니다. 기존 봇이나 순수 강화학습(**RL Only**)은 전투력이 매우 높지만 바닥 가까이에서 비직관적인 소형 스핀을 연발해 인간 프로와 대전하는 감각을 주지 못합니다. 본 프로젝트는 MLB 투구 머신 **Trajekt Arc**처럼 세계 챔피언 **5han**의 스타일을 재현하는 1대1 스파링 AI를 목표로 다음 3가지 패러다임을 동일 환경·동일 지표로 비교합니다.

1. **`BC` (Supervised Imitation)**: 5han 제외 X+ 137명(1,082경기 · 약 307만 수) 사전학습 백본 위에 5han 학습 85경기(113,180수)를 파인튜닝한 **`SpatialAfterstateV5`** (Tri-Branch Afterstate + Hold-Aware Set-Transformer).
2. **`BC + RL` (Danger-Gated KL-PPO + 6수 GAIL)**: 안전 구간에서는 강한 KL 제약($\beta_{\text{safe}}=0.45$)으로 5han 스타일을 잠그고, 고층·대기 가비지 위기 구간에서만 제약을 열어($\beta_{\text{danger}}=0.015$) 정책이 위기 상황에 적응하도록 학습. **6수 GAIL 판별기**는 최근 6수의 전술 특징을 점수화해 스타일 보상을 제공.
3. **`RL Only` (Zero-Human Rust 6-Ply CEM)**: 인간 기보 0%, 자체 구현 **Rust Level-2 비트보드 엔진**(`12스레드 Rayon`, `6-Ply Beam Search`)으로 32개 보드 피처 가중치를 **CEM(Cross-Entropy Method)** 170세대 자기대전 진화한 대조군.

---

## 2. 환경, 데이터셋 및 MDP 설계

### 2.1 자체 TETR.IO 시즌 2 1대1 환경 및 전처리 (Zero Leakage)
- **고속 비트보드 엔진 (`engine/`, `rl_env/fast_board.py`, `rust_engine/`)**: 가로 10칸을 10비트 정수로 압축(40×10)하고 가비지 마스크를 별도 분리. 7-Bag, Hold, SRS+ 180° 킥, All-Mini+, B2B Surge, Combo Blocking, Garbage Special Bonus를 구현해 단위·통합 테스트 **56개 전원 통과** 및 Rust 전투 물리 **1,152개 조합 오차 0건** 검증.
- **데이터 분할 및 전처리**: 1차 X+ 137명(1,082경기 · 3,067,260수) 사전학습 → 시즌 2 아키텍처 적응 → 5han 93경기 중 **학습 85경기(113,180수) / 검증 4경기(5,821수) / 테스트 4경기(5,011수)** 를 경기 단위로 엄격 분리. 원본 키 입력 로그를 역재생해 줄 삭제·공격량이 일치하는 라운드만 채택하고, 착수 직전 상대 보드·가비지 상태를 동기화한 뒤 BFS 합법 후보에 정답 라벨($y^*=1$)을 매칭(좌우 반전 증강 제외로 비대칭 우물 습관 보존).

### 2.2 MDP 정의 (State · Action · Reward)
- **State ($S$)**: 내 보드(40×10 점유·가비지 마스크), 상대 보드 상태, 현재·Hold·Next 5 블록, 최근 4수 이력, **23차원 전술 컨텍스트**(7-Bag 잔여 블록, B2B·서지 충전량, 대기 가비지 및 도착 임박 여부, 상대 높이·B2B 등).
- **Action ($A$)**: 개별 키 입력 대신 BFS로 도달 가능한 모든 **합법 최종 배치(좌표·회전·스핀 유형) + Hold 사용 여부** 후보군(평균 60-80개) 중 1개를 이산 선택.
- **Reward ($R$)**:
  - **1대1 대전 보상 (`reward_mode="linear"`)**: 에피소드 종료 승패 보상(`+1.0` 승 / `0.0` 무 / `-1.0` 패) + 선형 교전 보상 `+0.005 × attack_sent + 0.005 × garbage_canceled`.
  - **스타일 보존 목적함수 (`BC + RL`)**:
    - 상태 위험도 $d(s) = \max\big(\sigma((h-10)/1.5),\ \sigma((g-4)/1.0),\ \sigma((k-10)/1.5)\big) \in [0, 1]$ ($h$: 높이, $g$: 대기 가비지, $k$: 구멍 수).
    - 로그-선형 KL 계수 $\beta(s) = 0.45^{1-d(s)} \cdot 0.015^{d(s)}$를 적용한 $L = L_{\text{PPO-Clip}} - \beta(s)\,D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{BC}})$.
    - **6수 시퀀스 GAIL 스타일 보상**: 최근 6수(수별 12특징)를 3층 1D-CNN에 입력하고, 시간축 평균·최댓값·마지막 시점의 특징을 결합한 판별기 출력으로 $r_{\text{style}}(t) = 0.015 \cdot \tanh(\text{logit}_D(w_t)/2.0)$ 추가.

---

## 3. 실험 환경 및 하이퍼파라미터 명세

- **하드웨어 / 소프트웨어**: Windows 11, 12-Thread CPU, AMD Radeon RX 7900 GRE, Python 3.11.18, PyTorch 2.10 (ROCm), Rust 1.100.1 (`-C target-cpu=native -C opt-level=3 -C lto=thin`).
- **평가 스위트**: 고정 192경기 Strong X+ 대전(3.5 PPS, 4종 상대: `BC T=0.20` 64경기 · `초기 BC T=0.30` 64경기 · `Spike 4.8 PPS` 32경기 · `Downstack 4.8 PPS` 32경기), 5개 전술 분포 **JS 발산**, 32차원 5-Fold **3종 튜링 분류기(LR · RF · GB)**.

| 단계 / 알고리즘 | 주요 하이퍼파라미터 (코드 구현 일치) |
| :--- | :--- |
| **`BC` (`SpatialAfterstateV5`)** | `channels=48`, `blocks=4`, `context_dim=128`, `hidden_dim=256`, `after_dim=96`, Set-Transformer `d_model=160` · `2 layers` · `4 heads`, `dropout=0.12`, 14 epochs |
| **RL 온라인 수집 (`train_rl_v3.py`)** | `total_steps=131,072` (`64` 병렬 환경 × `8` 워커 × `64` 스텝 = 4,096/업데이트 × 32회), `agent_pps=3.5`, 오프라인 사전학습 Critic 초기화 |
| **PPO / GRPO 업데이트** | `actor_lr=1e-4`, `critic_lr=3e-4`, `clip_eps=0.2`, `gamma=0.99`, `gae_lambda=0.95`, `ppo_epochs=4`, `minibatch_size=128`, `max_grad_norm=0.5`, GRPO `group_size=4` |
| **스타일 제약 & 6수 GAIL** | Uniform `beta=0.08` vs Danger-Gated `beta_safe=0.45` → `beta_danger=0.015` (`h0=10, g0=4, k0=10`), GAIL `W=6`, `D=12`, `gail_lr=3e-4`, `lambda_style=0.015` |
| **`RL Only` (`train_rust_alien.py`)** | 32개 보드 피처 0.0 초기화, CEM `pop_size=36`, `init_std=0.30`, `step_gamma=0.92`, 총 170세대 (`d=5 bw=24 → d=5 bw=32 → d=6 bw=24 → d=6 bw=28`) |
| **다중 시드 신뢰구간** | BC 초기화 5종 RL 알고리즘 × **3 Seeds (`42, 100, 2026`)**, 95% Student-t 신뢰구간 ($df=2$) |

---

## 4. 핵심 실험 결과 및 하이퍼파라미터 비교 (Ablation)

### 4.1 3대 패러다임 비교

| 모델 | 5han Test Top-1 (%) | 192경기 승률 (`T=0`) | `T=1` 승률 (분포 진단) | RAW APP (APM) | JS 스타일 거리 (↓) | 3종 튜링 구분율 (50%=인간) | 평균 보드 높이 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **실제 5han (인간 기준)** | — | — | — | — | **0.0021** | **50.6%** | **9.36줄** |
| **`BC`** | **69.71%** | 65.4 ± 6.7% | 34.1 ± 6.6% | 0.837 (175.6) | 0.0233 | 74.8% | 8.95줄 |
| **`BC + RL` (Danger-Gated + GAIL, 3-Seed)** | **68.32 ± 0.45%** | **70.5 ± 4.2%** | **52.9 ± 6.2%** | **0.841 (176.5)** | **0.0208 ± 0.0015** | **73.1 ± 3.0%** | **8.78줄** |
| **`RL Only` (Rust 6-Ply CEM, G170)** | **33.25%** (399/1,200) | **97.9 ± 2.0%** | — | **0.997 (209.1)** | 0.0363 | **97.3%** | 5.16줄 |

착수 일치율(Top-1)은 블록 종류, 회전, 회전 원점 좌표, 홀드 사용 여부, 스핀 종류가 모두 일치한 비율입니다. 신경망은 테스트 5,011수 전체, Rust는 그중 처음 1,200수를 재채점했습니다.

- **`BC + RL`의 파레토 우위**: 실전 승률 **`+5.1%p`**(65.4% → 70.5%) 및 정책 분포 블런더 진단(`T=1.0`) **`+18.8%p`**(34.1% → 52.9%)를 동시에 개선하면서 5han 스타일 유사도(`JS 0.0233 → 0.0208`, `Turing 74.8% → 73.1%`)까지 향상.
- **`RL Only`와의 대비**: `RL Only`는 97.9% 승률(APP 0.997)을 달성하지만 평균 높이 **5.16줄**과 미니 스핀 **39.3%** 중심의 비인간적 스태킹으로 튜링 분류기에 **97.3%** 즉시 적발.

<p align="center">
  <img src="docs/5han_report/slide_assets/attack_style_overview.png" alt="공격 수단 비율 및 보드 높이·튜링 비교" width="90%">
</p>

### 4.2 BC 기반 5종 강화학습 알고리즘 3-Seed 비교 (`Seeds: 42, 100, 2026`)

| 알고리즘 | Test Top-1 (%) | 192경기 승률 (`T=0`) | `T=1` 승률 (분포 진단) | JS 거리 (↓) | 튜링 평균 (%) | `KL_safe` | `KL_crisis` | 위기 선택성 (`crisis/safe`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure PPO (`β=0`) | 64.94 ± 0.06 | 63.9 ± 6.9 | 50.0 ± 1.1 | 0.0397 ± 0.0079 | 78.2 ± 6.0 | 0.3532 | 0.2937 | 0.83x |
| Uniform KL-PPO (`β=0.08`) | 67.78 ± 0.32 | 67.7 ± 6.2 | 54.9 ± 3.4 | 0.0255 ± 0.0016 | 75.1 ± 3.2 | 0.1146 | 0.1216 | 1.06x |
| Uniform KL-GRPO (`β=0.08`) | 67.64 ± 1.14 | 68.1 ± 3.9 | **60.2 ± 7.2** | 0.0293 ± 0.0109 | 73.4 ± 3.5 | 0.2219 | 0.1979 | 0.89x |
| Danger-Gated KL-PPO (`λ=0`) | **68.32 ± 0.57** | **70.6 ± 4.5** | 46.5 ± 8.7 | 0.0269 ± 0.0061 | 73.8 ± 1.2 | **0.0594** | 0.1205 | **2.04 ± 0.60x** |
| **Danger-Gated + GAIL KL-PPO (`λ=0.015`)** | **68.32 ± 0.45** | **70.5 ± 4.2** | **52.9 ± 6.2** | **0.0208 ± 0.0015** | **73.1 ± 3.0** | **0.0661** | 0.1100 | **1.67 ± 0.11x** |

### 4.3 하이퍼파라미터 비교 (Ablation 요약) 및 시각화

- **KL 제약 스케줄 (`β=0` vs `Uniform 0.08` vs `Danger-Gated 0.45 → 0.015`)**: 무제약(`β=0`)은 스타일 붕괴(`JS 0.0397`, 승률 `63.9%`), 균일 제약(`0.08`)은 안전·위기 구분 없음(`1.06x`), Danger-Gated는 안전 구간 KL을 절반 이하(`0.0594`)로 잠그고 위기 구간만 개방(`2.04x`)해 승률(`70.6%`)과 스타일 동시 개선.
- **6수 GAIL 가중치 (`λ_style=0`, `0.015`)**. GAIL 추가 전후 전술 JS 발산은 0.0269에서 0.0208로 감소했고, T=1 승률은 46.5%에서 52.9%로 올랐습니다. T=0 승률은 70.6%와 70.5%였습니다.
- **GAIL 해석의 한계**. 전문가 데이터는 라운드 전체에서 높이 변화량을 계산한 뒤 6수씩 자릅니다. 에이전트는 6수 구간마다 첫 변화량을 0으로 둡니다. 공격 리듬 학습 효과를 판단하려면 두 전처리를 통일한 재실험이 필요합니다.
- **RL Only 탐색 깊이·빔 폭 (`5-Ply` vs `6-Ply`)**: `G70 (5-Ply bw=24)`: 승률 97.1% · APP 0.947 → `Rust G150 (5-Ply bw=32)`: APP 0.974 → `Rust G150 (6-Ply bw=24)`: 승률 97.7% · APP 0.993 → **`Rust G170 (6-Ply bw=28)`**: 승률 **97.9%** · APP **0.997** · VS **402.9**.

<p align="center">
  <img src="docs/5han_report/slide_assets/pareto_clean.png" alt="승률 vs 스타일 파레토 비교" width="49%">
  <img src="docs/5han_report/slide_assets/kl_selectivity_clean.png" alt="Safe vs Crisis KL 선택성 비교" width="49%">
</p>
<p align="center">
  <img src="results/rust_alien_comparison/figures/rust_evolution_g1_to_g170.png" alt="RL Only Rust 5-6 Ply G1-G170 진화 곡선" width="88%">
</p>

---

## 5. 토의, 한계점 및 향후 개선 방향

- **공간축(Spatial Axis) 모방 성과**: `BC + RL`은 어느 위치에 어떤 블록을 쌓아 B2B·서지·우물을 구성하는지(공격 수단 비율, 평균 높이 8.78줄, 서지 방출 높이 12.6줄 vs 5han 12.5줄)에서 매우 높은 인간 유사도를 달성.
- **시간축(Temporal Axis) 한계 및 개선 방향**: 현재 시뮬레이터는 고정 3.5 PPS로 착수하지만, 실제 5han은 상황에 따라 착수 간격을 `0.20초 → 1.00초`까지 가변 조절하며 상대 서지를 보고 타이밍을 늦추는 **다운스택·타이밍 전략**을 구사. 향후 행동 공간에 **가변 착수 지연(Variable PPS / Timing Delay)** 을 통합하면 튜링 구분율을 50%대에 한층 더 근접시킬 수 있을 것으로 기대.

---

## 6. 학습된 모델 다운로드 및 실행 방법

### 6.1 사전학습·강화학습 최종 모델 (직접 다운로드 링크)

모든 최종 체크포인트와 Windows용 네이티브 Rust 엔진은 본 저장소의 [`release_models/`](release_models/) 디렉터리에 직접 포함되어 있어, 별도 학습이나 컴파일 없이 클론 즉시 다운로드·실행할 수 있습니다.

| 모델 / 파일 | 다운로드 링크 | 크기 | 설명 |
| :--- | :--- | :---: | :--- |
| **`BC + RL` (대표 · Seed 42)** | [`release_models/bc_rl_5han_seed42.pt`](release_models/bc_rl_5han_seed42.pt) | 8.53 MB | 최종 Danger-Gated KL-PPO + 6수 GAIL (Seed 42) |
| **`BC + RL` (Seed 100)** | [`release_models/bc_rl_5han_seed100.pt`](release_models/bc_rl_5han_seed100.pt) | 8.53 MB | 최종 Danger-Gated KL-PPO + 6수 GAIL (Seed 100) |
| **`BC + RL` (Seed 2026)** | [`release_models/bc_rl_5han_seed2026.pt`](release_models/bc_rl_5han_seed2026.pt) | 8.53 MB | 최종 Danger-Gated KL-PPO + 6수 GAIL (Seed 2026) |
| **`BC` (지도 모방 기준)** | [`release_models/bc_5han.pt`](release_models/bc_5han.pt) | 8.53 MB | Stage 2 `SpatialAfterstateV5` 5han 파인튜닝 체크포인트 |
| **`RL Only` (Rust 6-Ply)** | [`release_models/rl_only_rust_6ply.json`](release_models/rl_only_rust_6ply.json) | 1.8 KB | Rust 6-Ply Beam Search CEM G170 최종 가중치 |
| **Rust 네이티브 엔진 (Win64)** | [`release_models/tetrio_rust_engine.dll`](release_models/tetrio_rust_engine.dll) | 0.75 MB | Windows x86_64 사전 빌드 `cdylib` (`ctypes` Zero-Copy) |

> Linux/macOS 환경에서 `RL Only`를 실행하거나 직접 재빌드하려면 `cd rust_engine && cargo build --release`를 실행하세요. (`rl_algo/rust_search.py`가 `rust_engine/target/release/`와 `release_models/`를 자동 탐색합니다.)

### 6.2 환경 설치 및 로컬 웹 아레나 실행 (즉시 체험)

**방법 A: `uv` 사용 (권장 — 별도 Python 설치·가상환경 활성화 불필요)**

```bash
# 1) 의존성 및 가상환경 자동 설치 (Python 3.11)
uv sync --extra test --extra numba

# 2) 로컬 1대1 웹 아레나 실행 (release_models/ 5종 모델 자동 인식)
uv run python web_server.py --port 8765
```

**방법 B: 표준 `pip` + 가상환경 사용 (Python 3.11+ 설치 환경)**

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -e ".[test,numba]"
python web_server.py --port 8765
```

실행 후 브라우저에서 `http://127.0.0.1:8765`에 접속하면 `[Release] BC + RL`, `[Release] BC`, `[Release] RL Only` 및 휴리스틱 상대를 선택해 실시간 1대1 대전 관전·비교를 바로 실행할 수 있습니다.

#### 직접 AI와 대전하기

같은 서버의 [직접 대전 화면](http://127.0.0.1:8765/play)에서 모델을 고르고 **대전 시작**을 누릅니다. 기존 관전 화면 오른쪽 위의 **직접 대전** 링크로도 들어갈 수 있습니다.

- **키 설정**에서 이동, 90°·180° 회전, 홀드, 하드드롭, 소프트드롭, 일시정지, 새 경기 키를 변경할 수 있습니다.
- **DAS**는 반복 이동 시작까지의 대기 시간이며 0~500ms로 설정합니다. **ARR**은 반복 이동 간격이며 0~100ms로 설정합니다. ARR 0은 DAS가 지난 뒤 벽까지 즉시 이동합니다.
- **소프트드롭**은 1~40배 가속 또는 ∞를 선택합니다. ∞는 바닥까지 즉시 내려가며 락 딜레이를 적용합니다.
- **AI PPS**는 0.25~10 범위에서 경기 중에도 변경할 수 있습니다. 실제 PPS는 보드 아래에 표시하며, 모델 계산 시간과 실행 장치에 따라 목표보다 낮아질 수 있습니다.
- 조작 설정과 PPS는 브라우저에 저장됩니다. 탭·창을 벗어나면 일시정지하며, **계속하기**를 누르면 3초 후 재개합니다.
- 모델·속도·시작 버튼은 상단 바에 있으며, **전체화면**으로 필드를 더 넓게 볼 수 있습니다. 홀드와 넥스트는 필드 블록에 가까운 크기로 표시합니다.
- **시작 전 NEXT 첫 칸**에는 첫 미노를 표시합니다. 3초 카운트다운이 끝나면 그 미노가 나오고 NEXT는 이후 순서로 바뀝니다. 경기 중 일시정지·재개에는 기존 다음 순서를 유지합니다.
- 필드는 **10×20칸**으로 표시하며, 위쪽에서 생성되는 미노는 필드 바깥의 투명 영역에 그립니다. 입체 블록·격자·흰색 고스트, 하드드롭 궤적과 착지 파편, 줄 삭제 빛과 스핀·콤보 표시를 제공합니다.
- **조작 설정**에서 효과음 볼륨과 시각 효과(화려하게·가볍게·끄기)를 바꾸고 **효과음 들어보기**로 확인할 수 있습니다. 드롭·스핀·쿼드·콤보·올 클리어에 서로 다른 자체 합성 효과음을 사용합니다.

| 동작 | 기본 키 |
| --- | --- |
| 좌우 이동 / 소프트드롭 | ← / → / ↓ |
| 시계 방향 / 반시계 방향 / 180° 회전 | ↑ / Z / A |
| 하드드롭 / 홀드 | Space / C |
| 일시정지 / 새 경기 | Esc / R |

키 입력은 브라우저에서 즉시 이동·회전·드롭을 예측해 그리고, 같은 포트의 WebSocket으로 즉시 전송합니다. 서버는 60Hz로 게임을 진행하며 입력 순번을 확인해 예측 화면을 보정합니다. 블록 모양·SRS+ 킥 표는 기존 Python 엔진에서 가져오고, 공격·가비지·승패는 서버가 확정합니다. 연결 지연 중 예측은 150ms로 제한하며 연결이 끊기면 일시정지합니다.

화면은 `requestAnimationFrame`으로 갱신하고 고정 블록 배경·미리보기를 캐시합니다. AI 추론은 별도 작업에서 실행하며 기존 AI 관전과 같은 모델 로딩·착수 선택 코드를 사용합니다. 하단에는 FPS, 서버 왕복 시간, 키 입력부터 캔버스 그리기까지의 시간이 표시됩니다. 그리기 시간에는 모니터의 실제 표시 지연이 포함되지 않습니다.

효과음은 Web Worker에서 미리 합성해 재사용합니다. 시각 효과는 보드당 파티클 160개로 제한하며, 운영체제의 동작 줄이기 설정에서는 파티클과 화면 반동을 생략합니다.

```bash
uv run pytest -q tests/test_human_arena.py tests/test_arena_socket.py tests/test_arena_prediction.py tests/test_arena_presentation.py tests/test_web_playback.py tests/test_engine.py
```

브라우저 입력 예측·미리보기·효과음·시각 효과 테스트에는 Node.js가 필요합니다. Node.js가 없으면 해당 8개 테스트만 건너뜁니다. 일반 대전 실행에는 Node.js나 프런트엔드 빌드 과정이 필요하지 않습니다.

> **GPU 가속 안내**: `web_server.py`는 기본값 `--device auto`로 동작해 CUDA/ROCm GPU가 감지되면 자동으로 GPU 추론을 사용합니다(신경망 1수 기준 GPU 약 23ms vs CPU 약 484ms, 약 21배 가속; GPU 미지원 환경은 자동 CPU 폴백). 빠른 실시간 관전·학습·평가를 위해 환경에 맞는 GPU용 PyTorch(NVIDIA CUDA 또는 AMD ROCm) 설치를 권장합니다. 강제 지정 시 `--device cuda` 또는 `--device cpu` 옵션을 사용할 수 있습니다.

### 6.3 테스트 및 학습·평가 재현 명령어

(`pip` 가상환경을 활성화한 상태라면 아래 명령에서 `uv run `을 생략하고 바로 실행할 수 있습니다.)

전체 테스트와 재학습에는 배포 모델 외에 학습용 체크포인트(`runs/`), 원본 리플레이(`data/`), 경기 분할 설정이 필요합니다. Git 추적 파일만 설치한 환경에서는 공개 배포에 포함되지 않은 이전 학습 체크포인트를 사용하는 4개 테스트가 실패하고, 리플레이 자료가 없는 5개 테스트는 건너뜁니다. 위 직접 대전 테스트 명령은 공개 배포 파일만으로 실행할 수 있습니다.

```bash
# 단위·통합 테스트 (시즌 2 물리, 리플레이 파서, BFS, 웹 API, 직접 대전)
uv run pytest -q

# Rust 엔진 3단계 검증 (시즌 2 전투 물리 1,152개 조합 오차 0건 + Numba 대비 속도 벤치마크)
uv run python rust_engine/verify_and_benchmark.py

# Stage 2 BC 학습 / Stage 3 5종 RL x 3-Seed 일괄 실행 / RL Only Rust CEM 진화
uv run python finetune_bc_v4.py --help
uv run python run_v4_experiments.py --seeds 42 100 2026
uv run python -m rl_algo.train_rust_alien --help

# 공식 평가 스위트 재현
uv run python -m rl_eval.evaluate_v3 --help
uv run python -m rl_eval.evaluate_rust_alien --help
```

---

## 7. 저장소 구조

```text
.
├── engine/                       # TETR.IO 시즌 2 공식 규칙·회전(SRS+)·공격력·시뮬레이터
├── parser/                       # .ttr / .ttrm 리플레이 파서 및 1대1 동기화 추출기
├── models/                       # SpatialAfterstateV5 (Tri-Branch + Hold-Aware Set-Transformer)
├── rl_env/                       # 고속 비트보드 1대1 환경 (FastBoard, Tetrio1v1Env, AsyncVec1v1Env)
├── rl_algo/                      # Danger-Gated KL-PPO/GRPO, 6수 GAIL 판별기, Offline Critic, Rust/Numba 탐색
├── rl_eval/                      # 192경기 X+ 평가, 5종 전술 JS 거리, 3종 튜링 분류기, 비교 GIF 생성
├── rust_engine/                  # Rust Level-2 6-Ply Beam Search & 12스레드 Rayon CEM 크레이트
├── release_models/               # 학습 완료 최종 모델 5종(.pt/.json) 및 사전 빌드 Rust DLL
├── web/                          # 로컬 인터랙티브 1대1 웹 아레나 UI 및 효과음
├── tests/                        # 단위·통합 테스트 (엔진, 파서, 시뮬레이터, 웹 API, 직접 대전)
├── results/
│   ├── v4_final/                 # BC + 5종 RL 3-Seed 공식 평가 JSON · 표 · 그래프
│   └── rust_alien_comparison/    # RL Only (Rust 6-Ply) 비교 JSON · 진화 곡선 · 대전 GIF
├── docs/5han_report/
│   ├── 20242261_전하진_강화학습개론_프로젝트보고서.pptx  # 최종 제출 PPT 보고서 (35슬라이드 · GIF · 정량 그래프)
│   ├── 5han_style_report.html               # 18슬라이드 HTML 보고서 (GIF 내장)
│   └── slide_assets/                        # TETR.IO 스타일 애니메이션 GIF 및 비교 차트
├── finetune_bc_v4.py             # Stage 2 BC 학습 진입점
├── run_v4_experiments.py         # Stage 3 5종 RL x 3-Seed 자동화 러너
├── web_server.py                 # 로컬 웹 아레나 서버 (release_models/ 자동 인식)
└── pyproject.toml                # 프로젝트 메타데이터 및 의존성 정의
```
