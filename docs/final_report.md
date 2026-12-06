# 프로 플레이어 디지털 트윈을 위한 스타일 보존 강화학습: TETR.IO Season 2 1v1 모방 AI (`5han` 케이스 스터디)

- **과목**: 강화학습 프로젝트 (서강대학교)
- **작성자**: `[학번 / 이름 입력]` (1인 팀)
- **GitHub Repository**: `[https://github.com/<username>/<repo> 입력]`
- **학습 완료 모델 다운로드**: `[GitHub Releases / Google Drive / HuggingFace 링크 입력]` (`runs/stage2_bc_v4/bc_v4_hybrid_opp232k/best.pt`, `runs/stage2_bc_v4/best.pt`, 최종 RL 체크포인트)

---

## 1. 프로젝트 주제 및 목표

### 1.1 동기: 야구의 Trajekt 투구 머신에서 테트리스 프로 스파링 AI로
메이저리그(MLB)에서는 특정 투수의 공 궤적·회전수·릴리스 포인트를 그대로 재현하는 **Trajekt 투구 머신**을 사용해 타자가 실제 경기 전에 해당 투수를 상대로 맞춤 스파링 훈련을 합니다. 본 프로젝트는 이 아이디어를 실시간 1v1 대전 게임인 **TETR.IO (모던 테트리스)**에 적용하여, **특정 최상위권 프로 플레이어 고유의 플레이스타일을 그대로 재현하는 1v1 스파링 파트너(Digital Twin AI)**를 구축하는 것을 목표로 합니다.

최종 비전은 `5han`, `Diao`, `Turtle`, `CZ` 등 테트라리그 상위권 프로 플레이어 여러 명을 메뉴에서 골라 스파링할 수 있는 멀티 프로 플랫폼이며, 본 프로젝트에서는 현재 최정상급 플레이어 **`5han`**(영구 UID `5e9d4eec530bc13f9fdcd2c0`)을 1호 케이스 스터디로 삼아 **데이터 수집 → 고충실도 모방 학습(Stage 2 BC) → 스타일 보존 강화학습(Stage 3 RL) → 정량·정성 검증**까지 전체 파이프라인을 End-to-End로 설계·구현·검증합니다.

### 1.2 비플레이어를 위한 30초 모던 1v1 테트리스 가이드
고전 테트리스가 "혼자 오래 버티며 점수를 쌓는 게임"이라면, 현대 경쟁 테트리스(**TETR.IO Season 2 Tetra League**)는 **상대방의 보드 아래에 '가비지(Garbage) 줄'을 밀어 올려 천장에 닿게(KO) 만드는 실시간 1v1 대전 게임**입니다.

![모던 1v1 테트리스 핵심 규칙](figures/modern_tetris_primer.png)

| 용어 | 쉬운 설명 | 본 프로젝트에서의 중요성 |
| :--- | :--- | :--- |
| **7-Bag & Hold** | 7종 블록(I, O, T, S, Z, J, L)이 한 묶음씩 무작위로 나오며, 현재 블록 1개를 **Hold(보관함)**에 넣어 나중에 꺼내 쓸 수 있음 | 프로 플레이어 실력의 핵심. `BC v3` 오답의 **56.8%**가 Hold 사용 여부 불일치에서 발생 |
| **가비지 줄 (Garbage)** | 상대가 보낸 공격으로 내 보드 밑에서 올라오는 회색 줄. 각 줄마다 **구멍 1칸**이 뚫려 있어 여기를 파내야(다운스택) 생존 | 기존 이진 보드(`!= 0`)는 가비지 블록(`8`)과 일반 블록을 구분 못 하는 **가비지 색맹** 유발 |
| **T-Spin & Quad** | 일반 1-2줄 삭제는 공격이 거의 없지만(0-1줄), T자 블록을 틈에 회전 삽입(**T-Spin**)하거나 4줄 동시 삭제(**Quad**) 시 4줄 이상 공격 | 프로 스타일의 지문. 단순 생존이 아니라 고효율 공격 패턴 유지가 핵심 |
| **B2B 체인 & 서지 (Surge)** | T-Spin·Quad를 연속 성공하면 B2B가 누적. **Season 2**에서는 `B2B >= 4` 충전 후 체인을 끊을 때 축적 공격(평균 8-12줄)이 일괄 폭발 | Season 2 메타의 핵심 전략(언제까지 B2B를 모으고 어느 높이에 서지를 터뜨리는가) |
| **상쇄 / 콤보 블로킹 / 탱킹** | 상대 공격 유입(`Incoming >= 4`) 시: ① 내 공격으로 즉시 깎기(**상쇄**), ② 연속 줄 삭제로 상승 지연(**콤보 블로킹**), ③ 맞고 빠르게 파내기(**탱킹**) | 공격적인 프로(`5han`) 특유의 교전 성향을 판별하는 핵심 지표 |
| **PPS & RAW APP (APM)** | **PPS**: 초당 블록 배치 수(본 실험 `3.5 PPS` 고정). **RAW APP**: 블록 1개당 평균 (보낸 공격 + 상쇄한 공격) 줄 수 (`APM = APP × PPS × 60`) | 실제 `5han`은 `0.993 RAW APP` (3.5 PPS 환산 약 `208 APM`)의 압도적 효율 |

### 1.3 핵심 연구 질문: 왜 지도학습(BC)만으로 부족하고, 왜 단순 RL(`Pure PPO`)도 실패하는가?
야구 투구 기계(Open-loop)와 달리 1v1 테트리스는 **상대와 매 순간 상호작용하는 Closed-loop 순차 의사결정 문제**입니다. 본 프로젝트는 흔한 교과서적 가정("BC는 위기 상태를 못 봐서 무조건 분포 이탈로 무너진다")을 맹신하지 않고, **실제 `5han` 93경기(127,050수)와 온라인 1v1 롤아웃의 보드 상태 분포를 직접 비교 측정**하여 RL의 진짜 역할을 정밀하게 규명했습니다.

| 대상 | 평균 높이 (`h>=14` 비율) | 평균 구멍 (`holes>=10` 비율) | `BC v3` 정책 엔트로피 | 192경기 X+ 승률 |
| :--- | :---: | :---: | :---: | :---: |
| **실제 `5han` 전체 (127,050수)** | 9.36 (`17.8%`) | 4.46 (`12.3%`) | 0.922 | (패배 라운드 31.2% 포함) |
| └ `5han` 패배 라운드만 (39,582수) | 9.94 (`22.3%`) | 5.16 (`17.0%`) | - | `inc>=4` 비중 11.6% |
| **`BC v3` 온라인 (`T=0.0` Greedy)** | 8.98 (`16.0%`) | 4.25 (`10.6%`) | 0.985 | 69.3% (구멍 4.38) |
| **`BC v3` 온라인 (`T=1.0` 확률적)** | **10.64 (`27.6%`)** | **6.25 (`21.1%`)** | 0.974 | **28.4%** (구멍 **6.21**) |
| **`Danger-Gated KL-PPO` (`T=0.0`)** | - | - | - | **73.9%** (구멍 **3.92**) |

위 실측 결과는 **강화학습(Stage 3 RL)이 스파링 디지털 트윈 구축에 필수적인 4가지 실질적 이유**를 명확히 보여줍니다.

1. **손실함수 불일치 해소 (Blunder Pruning & Credit Assignment)**: 오프라인 BC의 Cross-Entropy는 "승패에 무관한 1칸 차이"와 "가비지 구멍을 덮어 즉사하는 치명적 실수"를 동일 오답으로 취급하며, `5han`의 패배 라운드(`31.2%`) 실수까지 무차별 모방합니다. RL은 실제 승패 보상으로 Credit Assignment를 수행해 **치명적 블런더만 골라 제거**합니다(`T=0.0` 정면 대결 `vs BCv3` `42.2% → 57.8%`, 평균 구멍 `4.38 → 3.92`).
2. **스파링 다양성(`T > 0`) 확보**: `Greedy (T=0.0)`는 완전 결정론적이라 매 판 똑같은 수만 둡니다. 실제 스파링 파트너가 다양한 볼 배합(`T=1.0`)을 쓰려면 정책의 2-3순위 후보에도 자폭 수가 없어야 하는데, 순수 BC는 `T=1.0`에서 구멍 `6.25`·승률 `28.4%`로 붕괴하는 반면 RL은 비최적 후보 확률을 깎아내 승률을 **`52.3%`**까지 방어합니다.
3. **1-Step 모방 → 멀티스텝 시퀀스 일관성 (`GAIL`)**: 1-step BC는 4-6수 연속 버스트·다운스택 시퀀스를 직접 최적화하지 못하지만, 단기 시퀀스 GAIL은 실제 1v1 롤아웃의 **6수 행동 시퀀스 분포**를 직접 모방합니다.
4. **스타일 붕괴 방지와 실력 보정 (Style-Preserving Skill Calibration)**: 일반 RL(`Pure PPO`)은 승률만 쫓다 `5han`의 B2B·서지 습관을 파괴(`JS_xplus` 2배 악화, 튜링 `84.1%`)합니다. 본 연구는 **안전 상태에서는 `5han` 습관을 강하게 잠그고, 위기 상태에서만 RL 개입을 허용하는 `Danger-Gated KL-PPO` 및 `GAIL-DG-KL-PPO`**로 모방 충실도와 실전 스파링 강도의 파레토 전선을 개척합니다.

---

## 2. 환경 구현 및 데이터셋 전처리

### 2.1 자체 고속 TETR.IO Season 2 1v1 강화학습 환경 (`rl_env/`)
기존 오픈소스 Gym 테트리스 환경은 고전 1인용 점수 규칙만 지원하므로, 실제 프로 리플레이와 동일한 **TETR.IO Season 2 공식 1v1 룰셋**을 비트보드 기반으로 직접 구현했습니다.

- **비트보드 엔진 ([rl_env/fast_board.py](file:///E:/Syncthing/tetris_imitation_local/rl_env/fast_board.py))**: 40행×10열 보드(`rows`)와 별도로 **10비트 행별 가비지 셀 마스크(`gb_cells`)**를 유지해 `(TetrisBoard.grid == 8)`과 bit-for-bit 일치. SRS+ 킥 테이블, All-Mini+ 스핀 판정, Season 2 B2B Charging/Surge, Combo Blocking, Garbage Special Bonus, Opener Phase Cancel을 정확히 구현.
- **비동기 1v1 시뮬레이터 ([rl_env/tetrio_1v1.py](file:///E:/Syncthing/tetris_imitation_local/rl_env/tetrio_1v1.py), [rl_env/vec_env.py](file:///E:/Syncthing/tetris_imitation_local/rl_env/vec_env.py))**: 양 플레이어가 동일한 7-Bag 시드를 공유하며 각자의 PPS 타임라인에 따라 교전. `AsyncVec1v1Env` (`64 envs × 8 workers`)로 GPU 배치 추론과 CPU 환경 시뮬레이션을 병렬화.
- **정합성 검증**: 전체 56개 단위·통합 테스트(`pytest`)로 리플레이 시뮬레이터, 가비지 마스크, Danger Gate, `SpatialActorCriticV5` 체크포인트 라운드트립까지 100% 통과 검증.

### 2.2 실제 `5han` 리플레이 데이터셋 & Zero-Leakage 전처리
- **데이터 수집 및 UID 추적**: TETR.IO 리그 `.ttrm` 리플레이 **93경기** 확보(닉네임 변경 `5han → torawo_is_asleep` 대응을 위해 영구 UID 매칭 구현).
- **엄격한 경기 단위 분할 (Zero Data Leakage)**:
  - **Train**: 85경기 (`5han` 시점 **113,180수** + 동일 85경기 X+ 상대방 시점 **118,851수** = **총 232,031수** X+ 범용 프리트레이닝 데이터)
  - **Validation**: 4경기 (**5,821수**, 고정 분할)
  - **Held-out Test**: 4경기 (**5,011수**, 고정 분할; 상대방 프리트레이닝에서 Val/Test 8경기 100% 격리)
  - **좌우 미러 증강 미적용 (`mirror_prob=0.0`)**: `5han`의 고유 우물 방향 및 오프너 비대칭 습관을 훼손하지 않기 위함.
- **가비지 색맹 문제 진단 및 Schema-v4 해결 ([v4_features.py](file:///E:/Syncthing/tetris_imitation_local/v4_features.py))**:
  - 기존 스키마(`v3`)는 보드를 `grid != 0` 1채널로 이진화하여 가비지 구멍 정보를 완전히 잃어버렸습니다. 실제 `5han` Held-out Test를 4국면으로 분해한 결과 **전체 수의 73.1%(3,663/5,011수)가 가비지 교전 국면**이었고, 여기서 `BC v2`의 Top-1이 `-4.17%p` (`67.57%`), NLL이 `+0.155` 악화됨을 확인했습니다.
  - 이를 해결하기 위해 내/상대 가비지 마스크 2채널 + 23차원 교전 컨텍스트(`v4_context`) + 10차원 후보 전술 피처(`cand_v4_features`) + 라운드 승패 라벨(`round_win`, `round_steps_left`)을 추가한 `data/cache_v4/` (124,012수) 및 `data/cache_v4_opp/` (118,851수)를 구축했습니다.

---

## 3. MDP 설계: State, Action, Reward

| 요소 | 수학적 정의 및 설계 내용 |
| :--- | :--- |
| **State ($s_t$)** | • **공간 텐서**: 내 보드 `[1,40,10]`, 내 가비지 마스크 `[1,40,10]`, 상대 보드 `[1,40,10]`, 상대 가비지 마스크 `[1,40,10]`<br>• **이산/시퀀스 정보**: 현재 블록, Hold 블록, Next 5 큐, 직전 4수 배치 이력<br>• **전술 컨텍스트 (`v4_context` 23차원)**: 경과 수(`piece/100`), 7-Bag 위상 및 잔여 7비트 마스크, B2B 서지 준비 여부·충전량, 유입 가비지(`log1p`)·긴급 타이머(`<=20f`), 상대 최대 높이·가비지 높이·B2B·대기 가비지 |
| **Action ($a_t \in \mathcal{A}(s_t)$)** | • **가변 크기 합법 배치 집합(Variable-K Legal Placements)**: 매 턴 합법적으로 도달 가능한 최종 착지 후보 $K_t \in [20, 70]$개(Hold 사용 여부, 회전 0-3, 착지 좌표 $(x,y)$, T-Spin/All-Mini+ 판정 포함) 중 1개 선택<br>• **설계 이유**: 프레임 단위 좌/우/회전 키 입력은 행동 수평선이 수천 스텝으로 길어져 전략 학습이 비효율적이므로, 합법 배치 수준으로 추상화하여 **전략·전술 의사결정**에 학습 용량을 집중 |
| **Reward ($r_t$)** | • **기본 보상 (`linear`)**: 라운드 종료 시 승리 `+1.0` / 패배 `-1.0` / 무승부 `0.0` + 스텝별 교전 셰이핑 $+0.015 \cdot \text{attack\_sent}_t + 0.015 \cdot \text{canceled}_t$<br>• **보상 Ablation 검증**: `Pure Terminal (±1)` vs `Linear Shaping` vs `Surge/Burst Bonus` 3종을 동일 조건 비교<br>• **GAIL 결합 시 (`GAIL-DG-KL-PPO`)**: $r^{\text{total}}_t = r^{\text{env}}_t + \lambda_{\text{style}} \cdot \text{clip}(\log D_\phi(\tau_{t-5:t}), -2, 2)$ ($\lambda_{\text{style}} = 0.015$) |

---

## 4. 모델 아키텍처 및 강화학습 알고리즘

![3단계 디지털 트윈 파이프라인 아키텍처](figures/pipeline_architecture.png)

### 4.1 Stage 2 순수 모방 아키텍처 진화: `SpatialPolicyV4` → `SpatialAfterstateV5` (`BC v4`)
`stage2_bc_v3`의 오답 1,546건을 정밀 분석한 결과, **Top-3 정확도는 이미 `91.40%`에 달하지만 전체 오답의 `56.8%`(878건)가 Hold vs No-Hold 선택 불일치**였습니다. 원인은 기존 `SpatialPolicy`가 **착수 전 보드의 4칸만 보고 후보를 개별 채점**하여, 착수 후 보드의 가비지 구멍 개방 여부와 착수 후 남는 `(post_hold, post_next_0..2)` 미노 조합을 Hold/Non-Hold 후보 간에 비교하지 못했기 때문입니다.

이를 해결하기 위해 설계한 **[models/spatial_policy_v5.py](file:///E:/Syncthing/tetris_imitation_local/models/spatial_policy_v5.py) (`SpatialAfterstateV5`, 2.23M params)**의 핵심 구성은 다음과 같습니다.
1. **Zero-Init Residual Adapters (`v29` 100% 보존)**: 아카이브 사전학습 가중치(`v29`)를 Epoch 0에서 `0.00e+00` 오차로 완벽 보존한 상태에서 가비지 스템·전술 어댑터·Afterstate 모듈을 잔차로 결합.
2. **GPU 실시간 착수 후 보드 재구성 + rocBLAS Tri-Branch FiLM Encoder**: 모든 합법 후보에 대해 착수·줄삭제 후 5채널 `24×10` 보드(`occupancy, garbage, holes, diff, cavity/overhang`)와 52차원 전술 피처(최상단 가비지 구멍 위 덮인 블록 수 변화량 등)를 GPU에서 `2.9ms` 만에 재구성. Windows ROCm의 MIOpen `Conv2d` 역전파 병목(`403ms`)을 **전역 `24×10` + 열-공유(10열) + 행-공유(24행) 순수 GEMM Tri-Branch + Post-Hold Horizon FiLM**으로 대체해 **136배 가속(`2.96ms`)** 달성.
3. **2-Layer Hold-Group Cross-Candidate Set-Transformer**: Non-Hold 그룹과 Hold 그룹의 최선/평균 표현을 서로 교차 주입한 뒤 2층 Self-Attention으로 모든 합법 후보를 동시 비교.
4. **Multi-Task + EMA + Multi-Family 지식 증류 ([finetune_bc_v4.py](file:///E:/Syncthing/tetris_imitation_local/finetune_bc_v4.py))**: `Hold-Margin BCE (0.15)` + `Spin-Margin BCE (0.12)` + `Round-Win Value BCE (0.05)` 보조 손실, Model EMA(`0.997`), 232k X+ 1단계 프리트레이닝 → `5han` 2단계 특화, 그리고 5-Teacher 멀티패밀리 앙상블 지식 증류(KD) 적용.

### 4.2 Stage 3 스타일 보존 강화학습 알고리즘 (5종 체계적 비교)
사전학습된 Stage 2 BC 정책 $\pi_{\text{BC}}$를 기준 정책(Reference Policy)으로 고정하고, 가변 $K_t$ 합법 후보 집합 위에서 정확한 해석적 KL 발산 $D_{\text{KL}}(\pi_\theta(\cdot|s_t)\,\|\,\pi_{\text{BC}}(\cdot|s_t))$를 계산합니다.

1. **Offline Critic Pretraining ([rl_algo/critic_pretrain.py](file:///E:/Syncthing/tetris_imitation_local/rl_algo/critic_pretrain.py))**: RL 시작 전 BC 백본을 동결하고 실제 `.ttrm` 라운드 승패 수익 $G_t = \gamma^{\text{steps\_left}} \cdot y_{\text{win}}$으로 `value_head`를 사전학습(`BC v4` 기준 Val AUC `0.6421`, Test 승패 정확도 `72.9%`) → RL Update 1부터 `Explained Variance`를 `0.00 → 0.36-0.41`로 즉시 안정화.
2. **`Pure PPO` ($\beta = 0$)**: KL 제약 없는 표준 PPO-Clip (스타일 붕괴 대조군).
3. **`Uniform KL-PPO` ($\beta = 0.08$ 고정)**: 모든 상태에 동일한 KL 페널티를 부여하는 표준 RLHF 방식.
4. **`KL-GRPO` ($\beta = 0.08$, Critic-Free)**: 동일 초기 시드에서 여러 롤아웃을 돌려 그룹 내 정규화 보상 $\hat{A}_i = (R_i - \bar{R})/\sigma_R$로 업데이트하는 Critic-free 방식.
5. **핵심 제안 ① — `Danger-Gated KL-PPO` ([rl_algo/danger_gate.py](file:///E:/Syncthing/tetris_imitation_local/rl_algo/danger_gate.py))**:
   - 보드 최대 높이 $h(s_t)$와 유입 가비지 $g(s_t)$로 상태 위험도 $d(s_t) \in [0, 1]$를 산출($h_0=10, g_0=4$):
   $$d(s_t) = \max\!\Big(\sigma\!\big(k_h (h(s_t) - h_0)\big),\; \sigma\!\big(k_g (g(s_t) - g_0)\big)\Big)$$
   - 선형 보간 시 위기에서도 $\beta$가 과도하게 남는 문제를 해결하기 위해 **로그-선형(기하) 보간** 도입:
   $$\beta(s_t) = \beta_{\text{safe}}^{\,1 - d(s_t)} \cdot \beta_{\text{danger}}^{\,d(s_t)} \qquad (\beta_{\text{safe}} = 0.45,\; \beta_{\text{danger}} = 0.015)$$
   - PPO 목적함수:
   $$\mathcal{L}_{\text{DG-PPO}}(\theta) = \mathbb{E}_t\!\left[\min\!\big(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big) - \beta(s_t)\,D_{\text{KL}}\!\big(\pi_\theta(\cdot|s_t)\,\|\,\pi_{\text{BC}}(\cdot|s_t)\big)\right]$$
6. **핵심 제안 ② — `GAIL-DG-KL-PPO` ([rl_algo/gail_discriminator.py](file:///E:/Syncthing/tetris_imitation_local/rl_algo/gail_discriminator.py))**:
   - 최근 6수의 전술 요약 시퀀스(클리어·스핀·공격·서지·가비지·높이·B2B 변화 등 12차원 × 6스텝)를 입력받아 `5han` 실제 시퀀스(111,875개 학습 윈도우)와 AI 롤아웃을 판별하는 rocBLAS-native 1D-CNN Discriminator $D_\phi$를 교대 학습(Windows ROCm `nn.GRU` 정지 이슈를 `FastConv1dK3`로 대체해 100배 가속). `Danger-Gated KL-PPO`에 $\lambda_{\text{style}} \log D_\phi$ 보상을 결합.

### 4.3 주요 하이퍼파라미터 요약

| 구분 | 항목 | 설정값 |
| :--- | :--- | :--- |
| **Stage 2 BC v4** | 모델 / 옵티마이저 | `SpatialAfterstateV5` (2.23M) / `AdamW` (`wd=1.5e-2`, `EMA=0.997`) |
| | Stage 1 (232k X+) → Stage 2 (`5han`) | `B=128`, `lr=2.5e-4/6e-4` (8ep) → `B=64`, `lr=1.0e-4` (Cosine, `patience=5`) |
| | 보조 손실 및 가중치 | `hold_aux=0.15-0.18`, `spin_aux=0.12`, `value_aux=0.05`, Opener 감쇠(`α=1.0, γ=0.95`), 교전 `1.4x` |
| **Stage 3 RL** | 롤아웃 & 스텝 | `64 envs × 8 workers`, Update당 `4,096` 스텝, 총 `131,072` 스텝 (32 Updates) |
| | PPO / GAE | `lr_actor=1.5e-5`, `lr_critic=1e-4`, `clip=0.2`, `γ=0.99`, `λ_GAE=0.95`, `epochs=3`, `minibatch=256` |
| | Opponent Pool (강한 X+ 실전형) | `40% Stage 2 BC (T=0.20)` + `25% Self-Play (T=0.25)` + `25% v29 (T=0.30)` + `10% Clean Spike (4.8 PPS)` |
| | Danger Gate & GAIL | `β_safe=0.45`, `β_danger=0.015`, `h0=10.0`, `g0=4.0`, `λ_style=0.015`, 6-piece window |
| | 통계 재현성 | 3개 독립 시드 **`42, 100, 2026`** + Student-t 95% 신뢰구간 |

---

## 5. 실험 셋업 및 평가 지표

- **하드웨어/환경**: Windows 11, AMD Radeon RX 7900 GRE (16GB VRAM), PyTorch 2.10 (`ROCm`), 고정 `3.5 PPS`.
- **192경기 강한 X+ 1v1 평가 스위트** (`Greedy T=0.0` 메인 + `T=1.0` 스파링 다양성 비교):
  - `64경기 vs Stage 2 BC (T=0.20)` + `64경기 vs Stage 1 v29 (T=0.30)` + `32경기 vs Clean Spike (4.8 PPS)` + `32경기 vs Downstack (4.8 PPS)`.
- **Season 2 X+ 스타일 평가 & 비선형 튜링 테스트 ([rl_eval/style_metrics.py](file:///E:/Syncthing/tetris_imitation_local/rl_eval/style_metrics.py))**:
  - 단순 우물 위치(`well_counts`)는 참고 지표(`JS_well`)로 격하하고, **B2B>=4 유지율, 조건부 서지 방출 프로파일(내/상대 높이·크기), 4수 최대 버스트 및 서지 전후 ±3수 추가 화력, `Inc>=4` 교전 대응 비율, 초반 1-35수 일치율**의 6대 전술 분포 거리 **`JS_xplus`**를 메인 모방 지표로 채택.
  - 라운드별 **32차원 X+ 전술 벡터**로 AI vs 실제 `5han`을 구분하는 5-Fold CV 분류기 3종(**선형 `LogisticRegression` + 비선형 `RandomForest`, `GradientBoosting`**)을 동시 측정.
  - **인간 대 인간 하한선(Human Floor)** 산출: `5han` Train 85경기 vs Held-out 8경기 비교 결과 **`JS_xplus = 0.0021`**, **튜링 `LR 46.8% / RF 57.7% / GB 47.4%` (평균 `50.6%`)**.

---

## 6. 실험 결과 및 분석

### 6.1 Stage 2 순수 모방(BC) 고도화 결과 (`v29` → `BC v2` → `BC v3` → `BC v4`)

![BC v4 오프라인 4국면 및 NLL 진화](../results/bc_v4/figures/bc_v4_offline_4phase.png)

![BC v4 온라인 X+ 승률 vs 스타일/튜링 파레토](../results/bc_v4/figures/bc_v4_online_imitation.png)

| 모델 (순수 BC, RL 없음) | Test Top-1 (%) | Top-3 (%) | NLL (↓) | Hold Acc (%) | Opener / GbSkrm / Crisis (%) | X+ 승률 `T=0` (%) | RAW APP (APM) | `JS_xplus` (↓) | 비선형 튜링 평균 (%) | B2B>=4 유지 (%) | `T=1.0` 승률 (APP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real `5han` (인간)** | - | - | - | - | - | - | **0.993** | **0.0021** | **50.6** | **84.7** | - |
| `stage1_v29` | 61.80 | 87.45 | 1.1949 | 80.20 | 62.3 / 61.6 / 63.6 | 60.7 | 0.767 (160.8) | 0.0458 | 88.8 | 77.4 | 14.8% (0.389) |
| `stage2_bc_v2` (93m v3) | 68.69 | 91.28 | 0.9852 | 82.50 | 71.6 / 67.6 / 69.8 | 69.8 | 0.839 (176.0) | 0.0283 | 74.7 | 80.4 | 19.5% (0.473) |
| `stage2_bc_v3` (v4 어댑터) | 69.15 | 91.40 | 0.9806 | 82.48 | 72.6 / 68.1 / 69.6 | 73.2 | 0.842 (176.6) | 0.0284 | 73.9 | 78.5 | 28.6% (0.579) |
| `bc_v4_hybrid_5han` | 69.27 | 91.50 | 0.9662 | 82.68 | 73.3 / 68.0 / 69.7 | 71.4 | 0.822 (172.5) | 0.0317 | 73.9 | 80.0 | 34.4% (0.596) |
| **`bc_v4_hybrid_opp232k`** | 69.71 | 91.50 | 0.9684 | 82.94 | 73.8 / 68.4 / 70.4 | 70.3 (R1 74.5) | **0.855** (179.3) | **0.0173** | **71.0** | **82.1** | 28.9% (0.636) |
| **`bc_v4_deep3_opp232k`** | 69.43 | 91.76 | 0.9685 | 82.78 | 73.7 / 68.1 / 70.1 | 72.1 | 0.852 (178.7) | **0.0166** | 72.0 (LR **68.2**) | 81.1 | **39.3%** (0.636) |
| **`bc_v4_distilled_r1`** | **69.77** | 91.70 | **0.9581** | **83.20** | 73.4 / **68.7** / **70.8** | **72.7** | 0.853 (178.8) | 0.0237 | 74.0 | 80.6 | 34.9% (0.627) |
| **`bc_v4_ensemble_5m`** | 69.65 | **91.84** | **0.9528** | 83.02 | 73.8 / 68.4 / 70.1 | 69.8 | **0.858** (179.8) | 0.0199 | **71.5** | 81.4 | 35.7% (**0.650**) |

- **모방 품질의 정량적 도약**: `SpatialAfterstateV5` + 232k X+ 1단계 프리트레이닝 도입으로 **`JS_xplus`가 `0.0458 → 0.0166` (64% 단축)**, 비선형 튜링이 **`88.8% → 71.0%`**, `B2B>=4 유지율`이 **`82.1%`**(실제 `5han` `84.7%`와 `2.6%p` 차), `Inc>=4` 교전 대응(`21.6 / 17.2 / 61.2%`)이 실제 `5han`(`22.1 / 16.8 / 61.1%`)과 사실상 일치했습니다.
- **아카이브 사전학습의 결정적 역할**: `v29` 없이 스크래치로 키운 `64ch × 6blk` 모델(`bc_v4_wide_opp232k`)은 Test `66.95%` / `NLL 1.0935`에 그쳐, **`v29` 공용 파운데이션 + Zero-Init `SpatialAfterstateV5`** 구조의 우월성이 명확히 입증되었습니다.
- **시각적 검증**: 동일 시드(`seed=800003`) 4패널 1v1 비교 GIF([bc_evolution_1v1.gif](file:///E:/Syncthing/tetris_imitation_local/results/bc_v4/figures/bc_evolution_1v1.gif))에서 `v29`·`BC v2`·`BC v3`가 모두 KO 당하는 경기에서 `BC v4`만 순수 BC로 생존 승리(`1.00 APP / 210 APM`)합니다.

---

### 6.2 Stage 3 스타일 보존 RL 비교 결과 (3시드 `42, 100, 2026`, 95% Student-t CI)

#### (A) `Stage 2 BC v3` 기반 3시드 확정 비교 (`results/v3_final/`, 18개 RL 런 완료)

![v3 파레토 전선: X+ 승률 vs 스타일/튜링](../results/v3_final/figures/pareto_xplus.png)

![v3 Safe vs Crisis KL 선택성](../results/v3_final/figures/safe_vs_crisis_kl.png)

| 모델 (3시드 95% CI) | Greedy `T=0` X+ 승률 (%) | vs BCv3 (%) | RAW APP (APM) | `JS_xplus` (↓) | 튜링 평균 (%) | B2B>=4 유지 (%) | Test Top-1 (%) | Safe→Crisis KL 선택성 | `T=1.0` 승률 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage2_bc_v3` (1시드) | 69.3 ± 6.3 | 42.2 | 0.832 (174.6) | 0.0259 | 74.1 | 80.3 | **69.15** | - | 28.4 ± 6.3 |
| `v3_ppo_beta0` (Pure PPO) | 64.4 ± 9.1 | 44.3 | 0.776 (162.7) | 0.0500 ± 0.0148 | 84.1 ± 2.2 | 71.7 | 63.95 ± 1.95 | 0.94 ± 0.07x | 52.3 ± 5.1 |
| `v3_ppo_uniform0.08` | 72.0 ± 5.2 | 54.7 | 0.839 (175.9) | 0.0345 ± 0.0090 | 77.4 ± 2.6 | 75.9 | 66.81 ± 0.60 | 1.04 ± 0.06x | 48.7 ± 6.8 |
| `v3_grpo_uniform0.08` | 63.8 ± 5.5 | 43.2 | 0.814 (170.8) | 0.0329 ± 0.0114 | 76.4 ± 2.0 | 78.1 | 66.47 ± 0.97 | 0.84 ± 0.06x | 49.9 ± 11.7 |
| **`v3_dg_ppo_s0.45_d0.015`** | **73.9 ± 6.8** | **57.8** | 0.832 (174.5) | 0.0343 ± 0.0097 | **76.9 ± 3.0** | 77.1 | 67.52 ± 2.00 | **1.80 ± 0.09x** | 46.7 ± 6.0 |
| **`v3_dg_ppo_burst`** | 70.6 ± 5.1 | **57.8** | **0.840** (176.2) | 0.0304 ± 0.0102 | 77.6 ± 2.8 | 77.5 | **67.74 ± 0.53** | 1.63 ± 0.29x | 48.2 ± 2.3 |
| **`v3_gail_dg_ppo`** | 67.7 ± 4.5 | 52.1 | 0.835 (175.2) | **0.0263 ± 0.0012** | 77.1 ± 1.1 | **79.2** | 67.37 ± 0.88 | 1.56 ± 0.06x | **52.3 ± 1.7** |

- **`Pure PPO` 스타일 붕괴 실증**: KL 제약이 없으면 `JS_xplus`가 2배(`0.0500`), 비선형 튜링이 `84.1%`, `B2B>=4` 유지율이 `71.7%`로 무너졌고, 지나친 드리프트로 Greedy 승률(`64.4%`)과 화력(`0.776`)까지 BC 이하로 하락했습니다.
- **`KL-GRPO`의 1v1 한계**: Critic이 없는 GRPO는 장기 지연 보상 1v1 대전에서 분산이 커 Greedy 승률(`63.8%`)이 가장 낮았고, 안전 구간이 위기보다 더 많이 드리프트하는 역선택성(`0.84x`)을 보였습니다.
- **`Danger-Gated KL-PPO`의 파레토 우위**: 안전 구간 KL을 `0.0592`로 묶고(Uniform `0.1041` 대비 **43% 억제**) 위기 구간만 `0.1066`으로 풀어 **`1.80 ± 0.09x` 선택성**, **최고 Greedy X+ 승률 `73.9%`** (`vs BCv3 +15.6%p`), 평균 구멍 `4.38 → 3.92` 감소를 달성했습니다.
- **`GAIL-DG-KL-PPO`의 탁월한 스타일 보존 & 확률적 스파링 강건성**: RL 모델 중 **`JS_xplus 0.0263 ± 0.0012`** (BC `0.0259`와 사실상 동일, 최저 분산), `B2B>=4 79.2%`, 그리고 스파링 다양성 모드(`T=1.0`)에서 **최고 승률 `52.3 ± 1.7%` & 최고 RAW APP `0.705`**를 기록했습니다.
- **보상 함수 Ablation (`seed=42`, [results/v3_explore/summary_table.md](file:///E:/Syncthing/tetris_imitation_local/results/v3_explore/summary_table.md))**: Offline Critic 사전학습 덕분에 보상 셰이핑이 전혀 없는 **`Pure Terminal (±1)`**도 튜링 `73.9%`·B2B 유지 `80.2%`·선택성 `1.88x`로 안정 학습되었으며, `Linear Shaping`(`71.1%`)과 `Surge/Burst Bonus`(`72.9%`, `JS_xplus 0.0257`)가 실전 승률과 화력에서 우위를 보였습니다.
- **실전 대전 시각 비교 (`seed=800003`)**: [comparison_1v1_v3.gif](file:///E:/Syncthing/tetris_imitation_local/results/v3_final/figures/comparison_1v1_v3.gif) 및 [comparison_1v1_v3_gail.gif](file:///E:/Syncthing/tetris_imitation_local/results/v3_final/figures/comparison_1v1_v3_gail.gif)에서 `BC v3`, `Pure PPO`, `Uniform KL-PPO`가 모두 KO 당하는 위기 교전에서 `Danger-Gated KL-PPO`(`0.974 APP`)와 `GAIL-DG-KL-PPO`(`1.068 APP`)만 위기(`d > 0.97`)를 돌파하며 역전승합니다.

#### (B) `Stage 2 BC v4` (`bc_v4_hybrid_opp232k`) 기반 최종 3시드 통합 RL (`results/v4_final/`, 15런 완료 — 최종 메인 결과)

![v4_final 파레토 전선: X+ 승률 vs 스타일/튜링](../results/v4_final/figures/pareto_xplus.png)

![v4_final Safe vs Crisis KL 선택성](../results/v4_final/figures/safe_vs_crisis_kl.png)

| 모델 (3시드 95% CI, 대 `BC v4` 스위트) | Greedy `T=0` 승률 (%) | vs `BC v4` (%) | RAW APP (APM) | `JS_xplus` (↓) | 비선형 튜링 평균 (%) | Test Top-1 (%) | Safe→Crisis KL 선택성 | 평균 높이 (`h>=14%`) / 구멍 | `T=1.0` 승률 (APP / 구멍) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage2_bc_v4` (순수 BC, 1시드) | 65.4 ± 6.7 | 40.6 | 0.837 (175.6) | 0.0233 | 74.8 | **69.71** | - | 8.95 (`20.1%`) / 4.42 | 34.1% (0.629 / 5.55) |
| `v4_ppo_beta0` (Pure PPO) | 63.9 ± 6.9 | 41.1 | 0.781 (163.9) | 0.0397 ± 0.0079 | 78.2 ± 6.0 | 64.94 ± 0.06 | 0.83 ± 0.06x | 8.59 (`17.1%`) / 4.18 | 50.0% (0.701 / 4.86) |
| `v4_ppo_uniform0.08` | 67.7 ± 6.2 | 47.1 | 0.841 (176.3) | 0.0255 ± 0.0016 | 75.1 ± 3.2 | 67.78 ± 0.32 | 1.06 ± 0.25x | 8.76 (`17.7%`) / 4.22 | 54.9% (0.750 / 4.83) |
| `v4_grpo_uniform0.08` | 68.1 ± 3.9 | 47.1 | 0.817 (171.4) | 0.0293 ± 0.0109 | 73.4 ± 3.5 | 67.64 ± 1.14 | 0.89 ± 0.08x | 9.02 (`21.3%`) / 4.46 | **60.2%** (**0.771 / 4.68**) |
| **`v4_dg_ppo_s0.45_d0.015`** | **70.6 ± 4.5** | **51.8** | **0.841** (176.4) | 0.0269 ± 0.0061 | 73.8 ± 1.2 | **68.32 ± 0.57** | **2.04 ± 0.60x** | **8.64 (`17.3%`) / 4.20** | 46.5% (0.696 / 5.11) |
| **`v4_gail_dg_ppo`** | **70.5 ± 4.2** | **51.0** | **0.841** (176.5) | **0.0208 ± 0.0015** | **73.1 ± 3.0** | **68.32 ± 0.45** | **1.67 ± 0.11x** | **8.78 (`18.5%`) / 4.27** | **52.9%** (**0.735 / 4.97**) |

- **최종 통합 우승 모델 — `v4_gail_dg_ppo`의 파레토 완전 지배**:
  - 더 강해진 `Stage 2 BC v4` 상대 스위트에서 **`v4_gail_dg_ppo`**가 **Greedy X+ 승률 `70.5 ± 4.2%`** (`stage2_bc_v4` `65.4%` 대비 **`+5.1%p`**, 정면 대결 `vs BC v4` **`40.6% → 51.0%`**, `Pure PPO` `63.9%` 대비 `+6.6%p`), **최고 RAW APP `0.841 (176.5 APM)`**, **최고 RL 오프라인 Top-1 `68.32 ± 0.45%` (`Opener 72.73%`, `Crisis 68.75%`)**을 기록하면서 동시에 **순수 `stage2_bc_v4`(`JS 0.0233`, 튜링 `74.8%`)보다도 더 높은 스타일 충실도(`JS_xplus 0.0208 ± 0.0015`, 비선형 튜링 `73.1 ± 3.0%`)**를 달성했습니다!
  - 이는 6수 단기 시퀀스 GAIL 판별기가 온라인 1v1 롤아웃의 연속 버스트(`4-pc Burst 15.1`, `Surge Size 7.00`)와 교전 흐름을 실제 `5han` 분포에 직접 정렬시켜 준 결과입니다.
- **`v4_dg_ppo_s0.45_d0.015`의 2배 초과 KL 선택성 및 블런더 제거 실증**:
  - 안전 구간 KL(`0.0594`)을 Uniform KL(`0.1146`)의 절반 수준으로 묶고 위기 구간만 `0.1205`로 개방해 **`2.04 ± 0.60x` 선택성**을 달성했으며, 보드 건강도에서도 `h>=14%`를 `20.1% → 17.3%`, 평균 구멍을 `4.42 → 4.20`으로 낮추며 최고 Greedy 승률(**`70.6 ± 4.5%`**, `vs BC v4 51.8%`)을 기록했습니다.
- **스파링 다양성 (`T=1.0`)에서의 알고리즘별 흥미로운 특성**:
  - 순수 `stage2_bc_v4`는 `T=1.0`에서 승률 `34.1%`, `h>=14% 26.1%`, 구멍 `5.55`개로 여전히 무너지지만, RL 적용 시 모든 모델이 구멍을 `4.68-5.11`개로 억제하며 승률을 **`46.5-60.2%`**로 대폭 회복했습니다.
  - 특히 **`v4_grpo_uniform0.08`**은 `Greedy (T=0.0)`에서는 `DG-PPO`/`GAIL`에 뒤처졌으나(`68.1%`, `0.89x` 역선택성), 확률적 추론(`T=1.0`)에서는 온-폴리시 그룹 정규화 특성이 빛을 발해 **최고 `T=1.0` 승률 `60.2 ± 7.2%` (`APP 0.771`, `JS 0.0342`, 구멍 `4.68`)**을 보였습니다.
- **최종 `v4_final` 1v1 시각 비교 GIF (`seed=800017`)**: [comparison_1v1_v4_gail.gif](file:///E:/Syncthing/tetris_imitation_local/results/v4_final/figures/comparison_1v1_v4_gail.gif) — 동일 시드 1v1 교전에서 `Stage 2 BC v4`(`0.69 APP`), `Pure PPO v4`(`0.91 APP`), `Uniform KL-PPO v4`(`0.87 APP`)가 모두 KO 당하는 반면 **`GAIL-DG-KL-PPO v4`만 `0.96 APP (201 APM)`으로 단독 승리**합니다.

---

## 7. 토의, 한계점 및 향후 확장 방향

### 7.1 핵심 발견 및 의의
1. **데이터 기반 가설 수정**: 실제 `5han` 12.7만 수와 온라인 롤아웃을 직접 비교해, `Greedy (T=0.0)`에서는 거시적 분포 이탈보다 **손실함수 불일치(블런더 미제거·패배 라운드 31.2% 모방)**가 핵심 병목이고, **확률적 스파링(`T=1.0`)**에서 비로소 전형적 분포 이탈이 폭발함을 실증했습니다.
2. **가비지 색맹 + Hold-Aware Afterstate의 효과**: 테트리스 모방의 진짜 병목이 백본 크기보다 **가비지 구멍 인식 + 착수 후 보드와 Post-Hold 미노 조합의 교차 비교**에 있음을 오답 진단(Hold 불일치 56.8%)과 Ablation으로 증명했습니다.
3. **상태 조건부 KL 제어 + 단기 시퀀스 GAIL**: 균일 KL의 한계를 넘어 "평시 스타일 잠금 + 위기 블런더 제거 + 시퀀스 일관성"이라는 명확한 원리로 모방-승률 파레토 전선을 확장했습니다.

### 7.2 한계점 및 종강 후 발전 방향 (멀티 프로 스파링 플랫폼)
1. **1-Step 정책의 다중 수 탐색 한계 (14% 화력 격차)**: 비선형 튜링 판별기 변수 중요도 분석 결과, `BC v4`(`0.855 APP`, `4-pc Burst 15.4`)와 실제 `5han`(`0.993 APP`, `4-pc Burst 19.4`) 사이의 남은 격차는 4-6수 앞 도네이션·연속 T스핀을 계획하는 탐색 깊이 차이에서 비롯됩니다. 향후 경량 2-3 ply Beam Search / Value-Guided MCTS 결합으로 이 격차를 줄일 수 있습니다.
2. **고정 PPS vs 가변 PPS 시간 전략 (Timing Strategy)**: 현재 모델도 상대 B2B·유입 가비지에 따른 **공간적 배치 대응**(`Inc>=4` 상쇄·콤보블로킹·탱킹 비율 일치)은 학습했으나, 상대 공격 발화 직전 의도적으로 속도를 늦추는 **타이밍 상쇄(Delayed Cancel)**와 **서지 템포 심리전**은 고정 PPS(`3.5 PPS`) 환경에서는 표현할 수 없습니다. `.ttrm` 리플레이에 이미 존재하는 `lock_frame` 간격(`Δt`)을 라벨로 활용해 행동 공간을 $a_t = (\text{placement}, \Delta t)$로 확장하면 시간 완급 조절까지 모방·강화할 수 있습니다.
3. **다중 프로 플레이어 디지털 트윈 로스터 확장**: 본 연구의 **Stage 1 공용 X+ 파운데이션(`232k` 수)** 위에 선수당 50-100경기 리플레이만으로 약 15분 만에 Stage 2 특화가 가능하므로, 종강 후 `Diao`, `Turtle`, `CZ` 및 테트라리그 상위 10명 로스터를 탑재하고 실제 인간 키보드 조작 1v1 인터페이스로 확장할 계획입니다.
