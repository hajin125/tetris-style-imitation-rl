"""Generate clean explanatory diagrams for non-Tetris readers (Korean font: Malgun Gothic)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("docs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_modern_tetris_primer():
    """Visual 1-page guide explaining Modern 1v1 Tetris (TETR.IO Season 2) to RL readers."""
    fig = plt.figure(figsize=(15.0, 6.2), facecolor="#0F172A")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.25], wspace=0.18, left=0.03, right=0.98, top=0.81, bottom=0.06)

    fig.suptitle(
        "30초 만에 이해하는 모던 1v1 테트리스 (TETR.IO Season 2 핵심 규칙)",
        fontsize=17, fontweight="bold", color="#F8FAFC", y=0.965,
    )
    fig.text(
        0.5, 0.895,
        "고전 테트리스(점수 생존)와 달리, 블록을 지워 상대 보드 아래에 '가비지 줄'을 밀어 올려 KO시키는 실시간 1v1 대전 게임",
        ha="center", fontsize=10.5, color="#CBD5E1",
    )

    # Panel 1: Board anatomy (Stack + Garbage + Hole + Incoming Bar + Hold/Next)
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#1E293B")
    ax1.set_xlim(-2.6, 13.8)
    ax1.set_ylim(-0.8, 16.5)
    ax1.axis("off")
    ax1.set_title("① 보드 구조 & 가비지(공격 줄)", fontsize=12.5, fontweight="bold", color="#38BDF8", pad=8)

    # Draw 10x14 mini-board
    board_rect = mpatches.FancyBboxPatch((0, 0), 10, 14, boxstyle="round,pad=0.08", facecolor="#0B1120", edgecolor="#475569", linewidth=1.8)
    ax1.add_patch(board_rect)

    # Incoming garbage bar on left
    ax1.add_patch(mpatches.Rectangle((-1.2, 0), 0.7, 14, facecolor="#1E293B", edgecolor="#475569", linewidth=1))
    ax1.add_patch(mpatches.Rectangle((-1.15, 0.05), 0.6, 5.0, facecolor="#EF4444"))
    ax1.text(-0.85, 5.4, "유입\n5줄", ha="center", va="bottom", fontsize=8.5, color="#FCA5A5", fontweight="bold")

    # Garbage rows 0..3 with hole at col 6
    for r in range(4):
        for c in range(10):
            if c == 6:
                continue
            ax1.add_patch(mpatches.Rectangle((c + 0.08, r + 0.08), 0.84, 0.84, facecolor="#64748B", edgecolor="#334155", linewidth=0.6))
    # Normal stack rows 4..8 with right-side T-spin overhang & well
    stack_cells = [
        (0,4),(1,4),(2,4),(3,4),(4,4),(5,4),(7,4),(8,4),(9,4),
        (0,5),(1,5),(2,5),(3,5),(4,5),(7,5),(8,5),(9,5),
        (0,6),(1,6),(2,6),(3,6),(4,6),(8,6),(9,6),
        (0,7),(1,7),(2,7),(3,7),(7,7),(8,7),(9,7),  # overhang at (7,7) for T-spin!
        (0,8),(1,8),(2,8),(8,8),(9,8),
    ]
    for c, r in stack_cells:
        col = "#38BDF8" if c < 5 else "#A855F7"
        ax1.add_patch(mpatches.Rectangle((c + 0.08, r + 0.08), 0.84, 0.84, facecolor=col, edgecolor="#0F172A", linewidth=0.6))

    # Highlight garbage hole & T-spin pocket
    ax1.add_patch(mpatches.Rectangle((6.05, 0.05), 0.9, 3.9, fill=False, edgecolor="#FACC15", linewidth=2.0, linestyle="--"))
    ax1.annotate("가비지 구멍\n(여기를 파내야 생존)", xy=(6.5, 1.8), xytext=(10.4, 2.2),
                 color="#FDE047", fontsize=8.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#FACC15", lw=1.5))
    ax1.annotate("T-스핀 슬롯\n(오버행 회전 삽입)", xy=(6.5, 6.4), xytext=(10.4, 7.6),
                 color="#E879F9", fontsize=8.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#E879F9", lw=1.5))

    # Hold & Next boxes
    ax1.add_patch(mpatches.FancyBboxPatch((10.6, 11.2), 2.8, 2.6, boxstyle="round,pad=0.1", facecolor="#1E293B", edgecolor="#38BDF8", lw=1.2))
    ax1.text(12.0, 13.3, "HOLD", ha="center", fontsize=8.5, color="#38BDF8", fontweight="bold")
    ax1.text(12.0, 12.0, "T 보관", ha="center", fontsize=9.5, color="#F8FAFC", fontweight="bold")

    ax1.add_patch(mpatches.FancyBboxPatch((10.6, 4.4), 2.8, 2.3, boxstyle="round,pad=0.1", facecolor="#1E293B", edgecolor="#94A3B8", lw=1.0))
    ax1.text(12.0, 6.2, "NEXT 5", ha="center", fontsize=8.2, color="#CBD5E1", fontweight="bold")
    ax1.text(12.0, 5.0, "7-Bag 예고", ha="center", fontsize=8.5, color="#F8FAFC")

    ax1.text(5.0, 14.5, "블록이 상단 한계선 초과 시 패배 (KO)", ha="center", fontsize=8.8, color="#F87171", fontweight="bold")

    # Panel 2: Attack, B2B Surge & Combat Mechanics
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#1E293B")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("② 공격·B2B 서지 & 교전 대응 3가지", fontsize=12.5, fontweight="bold", color="#F59E0B", pad=8)

    cards_2 = [
        (7.2, 2.3, "#1D4ED8", "#93C5FD", "고난도 공격: T-Spin & Quad (4줄)",
         "일반 1-2줄 삭제는 공격력이 거의 없음 (0-1줄).\nT자 블록 회전 삽입(T-Spin)이나 4줄 동시 삭제(Quad)로\n4줄 이상의 강력한 공격을 생성."),
        (4.1, 2.6, "#B45309", "#FCD34D", "Season 2 핵심: B2B 체인 & 서지(Surge)",
         "T-Spin·Quad를 연속 성공하면 B2B 카운터 누적.\nB2B >= 4 이상 충전 후 체인을 끊는 순간, 축적된\n추가 공격(서지, 평균 8-12줄)이 한꺼번에 폭발!"),
        (0.4, 3.2, "#065F46", "#6EE7B7", "상대 공격 유입(Incoming >= 4) 시 3가지 대응",
         "1) 상쇄 (Cancel): 내 공격으로 유입 가비지를 즉시 깎음\n2) 콤보 블로킹: 연속 줄 삭제로 가비지 상승을 지연\n3) 탱킹 후 다운스택: 일단 맞고 구멍을 빠르게 파내며 역공"),
    ]
    for y0, h, edge, tc, head, body in cards_2:
        box = mpatches.FancyBboxPatch((0.3, y0), 9.4, h, boxstyle="round,pad=0.18", facecolor="#0B1120", edgecolor=edge, linewidth=1.8)
        ax2.add_patch(box)
        ax2.text(0.65, y0 + h - 0.35, head, fontsize=10.2, fontweight="bold", color=tc, va="top")
        ax2.text(0.65, y0 + h - 0.85, body, fontsize=8.8, color="#E2E8F0", va="top", linespacing=1.42)

    # Panel 3: Key Metrics Explained Simply
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#1E293B")
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")
    ax3.set_title("③ 논문·보고서 핵심 지표 쉽게 읽기", fontsize=12.5, fontweight="bold", color="#4ADE80", pad=8)

    cards_3 = [
        (7.3, 2.2, "#334155", "#38BDF8", "PPS & RAW APP / APM (속도와 효율)",
         "• PPS: 초당 배치 블록 수 (본 실험 3.5 PPS 고정)\n• RAW APP: 블록 1개당 평균 공격+상쇄 줄 수\n  (실제 5han = 0.993 APP / 약 208 APM @ 3.5 PPS)"),
        (4.1, 2.7, "#334155", "#C084FC", "모방 유사도: JS_xplus & 비선형 튜링 테스트",
         "• JS_xplus (↓): 5han vs AI의 6대 전술 분포 거리\n• 튜링 테스트 (50% = 인간과 구별 불가): 라운드 전술\n  벡터(32차원)로 AI vs 5han을 분류하는 정확도\n  (인간 대 인간 하한선 = 50.6%, JS = 0.0021)"),
        (0.4, 3.2, "#334155", "#FB923C", "왜 단순 승률 RL이 아니라 '스타일 보존 RL'인가?",
         "• 목표: 야구 Trajekt 투구 머신처럼 최상위 프로(5han)\n  특유의 습관을 재현하는 '1v1 스파링 디지털 트윈'\n• Pure PPO는 승률만 쫓다 B2B·서지 습관을 파괴!\n• 본 연구: 평시 스타일 잠금 + 위기 블런더 제거 + GAIL"),
    ]
    for y0, h, edge, tc, head, body in cards_3:
        box = mpatches.FancyBboxPatch((0.3, y0), 9.4, h, boxstyle="round,pad=0.18", facecolor="#0B1120", edgecolor=edge, linewidth=1.6)
        ax3.add_patch(box)
        ax3.text(0.65, y0 + h - 0.32, head, fontsize=10.0, fontweight="bold", color=tc, va="top")
        ax3.text(0.65, y0 + h - 0.80, body, fontsize=8.7, color="#E2E8F0", va="top", linespacing=1.40)

    fig.savefig(OUT_DIR / "modern_tetris_primer.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_pipeline_architecture():
    """Clean 3-stage system diagram (Stage 1 Pretrain -> Stage 2 BC v4 -> Stage 3 Style-Preserving RL)."""
    fig, ax = plt.subplots(figsize=(15.0, 5.4), facecolor="#0F172A")
    ax.set_facecolor("#0F172A")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(7.5, 5.05, "Pro-Player Digital Twin 3-Stage Architecture (5han Case Study -> Top-10 Roster Scalable)",
            ha="center", fontsize=15, fontweight="bold", color="#F8FAFC")

    stages = [
        (0.3, 0.55, 3.1, 4.0, "#38BDF8", "Stage 1: 공용 X+ 파운데이션",
         "• 아카이브 사전학습 (v29)\n  48ch x 4blk Spatial CNN\n\n• 85개 학습 경기 양측 플레이어\n  총 232,031수 X+ 프리트레이닝\n  (Val/Test 8경기 100% 격리)\n\n• 보편적 모던 테트리스 물리·\n  가비지·다운스택 표현 학습"),
        (3.85, 0.55, 3.55, 4.0, "#A855F7", "Stage 2: BC v4 (SpatialAfterstateV5)",
         "• Zero-Init 가비지 색맹 해소\n  (내/상대 garbage mask + v4 전술 33차원)\n\n• GPU 실시간 착수 후 보드 재구성\n  Tri-Branch Afterstate + Post-Hold FiLM\n  (전역 24x10 + 열 공유 + 행 공유)\n\n• 2-Layer Hold-Group Set-Transformer\n  + Hold/Spin/Value Aux + EMA\n  -> Test 69.8% / JS 0.017 / 튜링 71.0%"),
        (7.85, 0.55, 3.85, 4.0, "#F97316", "Stage 3: Style-Preserving RL",
         "• Offline Critic Pretraining\n  (.ttrm 승패 라벨 -> Update 1 EV 0.32)\n\n• Danger-Gated KL-PPO\n  beta(s) = beta_safe^(1-d) * beta_danger^d\n  안전(0.45): 5han 잠금 / 위기(0.015): 교정\n\n• Short-Window GAIL (6-piece 1D-CNN)\n  온라인 1v1 시퀀스 스타일 보상 결합\n  -> Blunder 제거 + T>0 스파링 안정화"),
        (12.15, 0.55, 2.55, 4.0, "#22C55E", "최종 출력 & 확장성",
         "• 5han 디지털 트윈\n  1v1 스파링 AI 완성\n  (웹 UI 실시간 대전)\n\n• 다중 프로 로스터 확장\n  Stage 1 공유 후\n  선수당 ~15분 특화\n  (Diao, Turtle, CZ,\n   Top-10 확장 가능)"),
    ]

    for x, y, w, h, col, title, body in stages:
        card = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor="#1E293B", edgecolor=col, linewidth=2.2)
        ax.add_patch(card)
        hdr = mpatches.FancyBboxPatch((x + 0.08, y + h - 0.62), w - 0.16, 0.54, boxstyle="round,pad=0.06", facecolor=col, edgecolor="none", alpha=0.22)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=col)
        ax.text(x + 0.18, y + h - 0.85, body, ha="left", va="top", fontsize=8.8, color="#E2E8F0", linespacing=1.42)

    for ax_x in (3.43, 7.43, 11.73):
        ax.annotate("", xy=(ax_x + 0.40, 2.55), xytext=(ax_x, 2.55),
                    arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=2.5, mutation_scale=18))

    fig.savefig(OUT_DIR / "pipeline_architecture.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw_modern_tetris_primer()
    draw_pipeline_architecture()
    print("[Diagrams] Saved modern_tetris_primer.png & pipeline_architecture.png -> docs/figures/")
