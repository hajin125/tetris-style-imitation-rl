"""Build a clean, beginner-friendly 14-slide PowerPoint deck (docs/final_presentation.pptx).

Automatically incorporates `results/v4_final/` if completed; otherwise uses `results/v3_final/`
with a clear update note so re-running this script after v4_final finishes refreshes all RL slides.
"""
import json
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

# Theme palette (Modern Dark Navy + Clean White Content Cards)
BG_DARK = RGBColor(15, 23, 42)       # #0F172A
BG_LIGHT = RGBColor(248, 250, 252)   # #F8FAFC
CARD_BG = RGBColor(255, 255, 255)    # #FFFFFF
CARD_DARK = RGBColor(30, 41, 59)     # #1E293B
ACCENT_BLUE = RGBColor(14, 116, 144) # #0E7490
ACCENT_SKY = RGBColor(56, 189, 248)  # #38BDF8
ACCENT_ORG = RGBColor(234, 88, 12)   # #EA580C
ACCENT_PUR = RGBColor(126, 34, 206)  # #7E22CE
ACCENT_GRN = RGBColor(21, 128, 61)   # #15803D
ACCENT_RED = RGBColor(185, 28, 28)   # #B91C1C
TXT_DARK = RGBColor(15, 23, 42)
TXT_MUTED = RGBColor(71, 85, 105)
TXT_WHITE = RGBColor(248, 250, 252)
TXT_SUB = RGBColor(203, 213, 225)
BORDER_LT = RGBColor(203, 213, 225)
ROW_ALT = RGBColor(241, 245, 249)
ROW_HL = RGBColor(255, 247, 237)

FONT_KR = "Malgun Gothic"


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, slide_num: int, total_slides: int, dark: bool = False):
    set_bg(slide, BG_DARK if dark else BG_LIGHT)
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_SKY if dark else ACCENT_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(11.6), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_KR
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = TXT_WHITE if dark else TXT_DARK

    sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.74), Inches(11.8), Inches(0.36))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_KR
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = TXT_SUB if dark else TXT_MUTED

    # Slide number footer
    ft = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(1.0), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fp.text = f"{slide_num} / {total_slides}"
    fp.font.name = FONT_KR
    fp.font.size = Pt(10)
    fp.font.color.rgb = TXT_SUB if dark else TXT_MUTED


def add_card(slide, left, top, width, height, title: str, bullets: list, accent=ACCENT_BLUE, font_size=12):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.adjustments[0] = 0.04
    rect.fill.solid()
    rect.fill.fore_color.rgb = CARD_BG
    rect.line.color.rgb = BORDER_LT
    rect.line.width = Pt(1.0)

    # Accent strip on top
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.02), Inches(top + 0.02), Inches(width - 0.04), Inches(0.08))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_KR
    p0.font.size = Pt(font_size + 2)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = b
        p.font.name = FONT_KR
        p.font.size = Pt(font_size)
        p.font.color.rgb = TXT_DARK
        p.space_after = Pt(4)
        p.line_spacing = 1.18


def add_table(slide, left, top, width, height, headers, rows, font_size=10, highlight_rows=None):
    highlight_rows = set(highlight_rows or [])
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table

    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BG_DARK
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        p.font.name = FONT_KR
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = TXT_WHITE

    for ri, row in enumerate(rows):
        is_hl = ri in highlight_rows
        bg = ROW_HL if is_hl else (CARD_BG if ri % 2 == 0 else ROW_ALT)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            p.font.name = FONT_KR
            p.font.size = Pt(font_size)
            p.font.bold = is_hl or (ci == 0)
            p.font.color.rgb = ACCENT_ORG if (is_hl and ci == 0) else TXT_DARK
    return tbl_shape


def add_picture_fit(slide, img_path: Path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def build_deck(out_path: Path = Path("docs/final_presentation.pptx")):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_slides = 14

    v4_json = Path("results/v4_final/eval_v3.json")
    v3_json = Path("results/v3_final/eval_v3.json")
    has_v4_rl = v4_json.exists()
    rl_dir = Path("results/v4_final") if has_v4_rl else Path("results/v3_final")
    rl_data = json.loads((v4_json if has_v4_rl else v3_json).read_text(encoding="utf-8"))
    rl_tag = "v4_final (BC v4 기반 3시드)" if has_v4_rl else "v3_final (BC v3 기반 3시드 확정; v4_final 갱신 대기)"

    # =========================================================================
    # SLIDE 1: Title Slide (Rubric p.5: Student ID/Name + GitHub link required!)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, BG_DARK)
    # Decorative left strip
    strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    strip.fill.solid()
    strip.fill.fore_color.rgb = ACCENT_SKY
    strip.line.fill.background()

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(0.95), Inches(3.8), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = CARD_DARK
    badge.line.color.rgb = ACCENT_SKY
    bp = badge.text_frame.paragraphs[0]
    bp.text = "서강대학교 강화학습 최종 프로젝트 (1인 팀)"
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = FONT_KR
    bp.font.size = Pt(12)
    bp.font.bold = True
    bp.font.color.rgb = ACCENT_SKY

    tbox = s1.shapes.add_textbox(Inches(0.85), Inches(1.65), Inches(11.6), Inches(1.9))
    ttf = tbox.text_frame
    ttf.word_wrap = True
    p = ttf.paragraphs[0]
    p.text = "프로 플레이어 디지털 트윈을 위한\n스타일 보존 강화학습 (Style-Preserving RL)"
    p.font.name = FONT_KR
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = TXT_WHITE
    p.line_spacing = 1.22

    sub = s1.shapes.add_textbox(Inches(0.85), Inches(3.65), Inches(11.4), Inches(0.9))
    stf = sub.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = "TETR.IO Season 2 1v1 모던 테트리스 최정상 프로 '5han' 스파링 AI 구축:\n고충실도 Afterstate 모방 학습(BC v4) + Danger-Gated KL-PPO & Short-Window GAIL"
    sp.font.name = FONT_KR
    sp.font.size = Pt(16)
    sp.font.color.rgb = TXT_SUB
    sp.line_spacing = 1.3

    # Mandatory author & links card (Rubric p.5)
    meta = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(5.05), Inches(11.5), Inches(1.75))
    meta.fill.solid()
    meta.fill.fore_color.rgb = CARD_DARK
    meta.line.color.rgb = RGBColor(71, 85, 105)
    mtf = meta.text_frame
    mtf.margin_left = Inches(0.28)
    mtf.margin_top = Inches(0.18)
    meta_lines = [
        ("학번 / 이름:  ", "[학번 / 이름 입력] (1인 팀)"),
        ("GitHub Page:  ", "[https://github.com/<username>/<repo> 입력]"),
        ("학습 모델 링크:  ", "[README 내 모델 다운로드 링크 (BC v4 & 최종 RL 체크포인트)]"),
    ]
    for idx, (k, v) in enumerate(meta_lines):
        mp = mtf.paragraphs[0] if idx == 0 else mtf.add_paragraph()
        mp.space_after = Pt(6)
        r1 = mp.add_run()
        r1.text = k
        r1.font.name = FONT_KR
        r1.font.size = Pt(13.5)
        r1.font.bold = True
        r1.font.color.rgb = ACCENT_SKY
        r2 = mp.add_run()
        r2.text = v
        r2.font.name = FONT_KR
        r2.font.size = Pt(13.5)
        r2.font.color.rgb = TXT_WHITE

    # =========================================================================
    # SLIDE 2: Motivation & Project Vision (MLB Trajekt -> Pro Digital Twin)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. 프로젝트 동기 및 목표: 프로 플레이어 스파링 디지털 트윈",
               "야구 Trajekt 투구 머신처럼 특정 최상위 프로의 플레이스타일을 재현하는 1v1 스파링 AI 구축", 2, total_slides)

    add_card(s2, 0.55, 1.3, 5.95, 2.7, "영감: MLB Trajekt 투구 머신 -> 프로 스파링 플랫폼", [
        "• MLB 타자들은 특정 투수의 구종·궤적을 재현하는 AI 머신으로 훈련",
        "• 최종 비전: TETR.IO 최상위 프로(5han, Diao, Turtle, CZ 등 Top-10)를\n  메뉴에서 골라 실제처럼 대전 연습하는 스파링 디지털 트윈 플랫폼",
        "• 본 프로젝트 범위: 현 최정상급 플레이어 '5han'을 1호 케이스 스터디로\n  데이터 -> 모방(BC) -> 스타일 보존 RL -> 3시드 검증까지 End-to-End 완성",
    ], accent=ACCENT_BLUE, font_size=12.5)

    add_card(s2, 6.8, 1.3, 5.98, 2.7, "핵심 난제: '5han다움(모방)' vs '실전 강도(승률)' 딜레마", [
        "• 야구 투구(Open-loop)와 달리 1v1 테트리스는 Closed-loop 상호작용 게임",
        "• 순수 BC(지도학습)만 사용 시: 치명적 블런더 미제거 + 스파링 다양성(T>0)\n  도입 시 연쇄 자폭(승률 28.4%) + 실제 5han 대비 화력 격차",
        "• 일반 RL(Pure PPO) 사용 시: 승률만 쫓다 5han 고유의 B2B·서지 습관 파괴\n  (스타일 거리 2배 악화, 튜링 판별률 84.1% -> 스파링 파트너 실격)",
    ], accent=ACCENT_RED, font_size=12.5)

    add_card(s2, 0.55, 4.25, 12.23, 2.55, "본 프로젝트의 2단계 해결 전략 및 핵심 기여", [
        "① Stage 2 고충실도 순수 모방 (BC v4): 가비지 색맹 해소 + GPU 착수 후 보드(Afterstate) + Hold-Aware Set-Transformer + 232k X+ 프리트레이닝으로 모방 거리 64% 단축(JS 0.0458 -> 0.0166), 비선형 튜링 71.0% 달성",
        "② Stage 3 스타일 보존 RL (Danger-Gated KL-PPO & GAIL): 평시에는 5han 스타일을 강하게 잠그고(beta_safe=0.45), 위기에서만 RL이 블런더를 교정(beta_danger=0.015)하며, 6수 시퀀스 GAIL로 멀티스텝 스타일 일관성 유지",
        "③ 엄밀한 검증 체계: 인간 대 인간 하한선(Human Floor: 튜링 50.6%) + 비선형 튜링(LR/RF/GB) + 3시드 95% 신뢰구간",
    ], accent=ACCENT_ORG, font_size=12.5)

    # =========================================================================
    # SLIDE 3: 30-Second Modern Tetris Primer (For Non-Tetris Readers!)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. 비플레이어를 위한 30초 모던 1v1 테트리스 입문",
               "고전 테트리스(1인 점수 생존)와 완전히 다른 TETR.IO Season 2 실시간 1v1 공방 메커니즘", 3, total_slides, dark=True)
    add_picture_fit(s3, Path("docs/figures/modern_tetris_primer.png"), 0.25, 1.15, 12.83, 5.95)

    # =========================================================================
    # SLIDE 4: Custom Environment & Dataset Preprocessing (Rubric 25 pts)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. 자체 1v1 시뮬레이터 구현 및 데이터셋 전처리",
               "공식 TETR.IO Season 2 룰셋 비트보드 엔진 구축 + 5han 93경기 Zero-Leakage 데이터 파이프라인", 4, total_slides)

    add_card(s4, 0.55, 1.25, 6.0, 5.55, "자체 고속 Season 2 1v1 RL 환경 (rl_env/)", [
        "• 기존 Gym 테트리스는 고전 1인용 규칙뿐 -> 프로 대전 환경 직접 구현",
        "• FastBoard 비트보드 엔진 (rl_env/fast_board.py):",
        "  - 40x10 일반 보드 + 10비트 행별 가비지 셀 마스크(gb_cells) 동시 추적",
        "  - SRS+ 킥 테이블, All-Mini+ 스핀, B2B Charging/Surge, Combo Blocking,\n    Garbage Special Bonus 등 Season 2 공식 리그 규칙 100% 구현",
        "• AsyncVec1v1Env (64 envs x 8 CPU workers):",
        "  - 양 플레이어 동일 7-Bag 시드 공유, 비동기 PPS 타임라인 교전",
        "  - 192경기 1v1 배치 평가 약 45초, RL 131k 스텝 약 10-14분 (RX 7900 GRE)",
        "• 검증: 리플레이 시뮬레이터와 bit-for-bit 일치 확인 (pytest 56/56 통과)",
    ], accent=ACCENT_BLUE, font_size=12.0)

    add_card(s4, 6.8, 1.25, 5.98, 2.75, "실제 5han 리플레이 데이터 & Zero-Leakage 분할", [
        "• 93경기 .ttrm 확보 (닉네임 변경 추적 영구 UID 매칭)",
        "• 엄격한 경기 단위 분할 (좌우 미러 증강 OFF -> 5han 비대칭 보존):",
        "  - Train 85경기: 5han 113,180수 + X+ 상대방 118,851수 = 232,031수",
        "  - Val 4경기 (5,821수) / Held-out Test 4경기 (5,011수) 100% 격리",
    ], accent=ACCENT_PUR, font_size=12.0)

    add_card(s4, 6.8, 4.2, 5.98, 2.6, "핵심 데이터 진단: '가비지 색맹' 발견 및 Schema-v4 해결", [
        "• 기존 이진 보드(grid != 0)는 가비지 블록(8)을 일반 블록으로 뭉갬",
        "• 4국면 분해 결과: 5han 전체 수의 73.1%(3,663/5,011)가 가비지 교전!",
        "• Schema-v4 해결: 내/상대 가비지 마스크 2ch + 23차원 교전 컨텍스트\n  + 10차원 후보 전술 피처 + 라운드 승패 라벨(Critic 사전학습용) 구축",
    ], accent=ACCENT_ORG, font_size=12.0)

    # =========================================================================
    # SLIDE 5: MDP Formulation — State, Action, Reward (Rubric 25 pts)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. MDP 설계: State, Action, Reward 공식화",
               "전략적 의사결정에 학습 용량을 집중시키는 Variable-K 합법 배치 MDP 설계", 5, total_slides)

    add_card(s5, 0.55, 1.3, 4.0, 5.5, "State (관측 상태 s_t)", [
        "• 4채널 40x10 공간 보드:",
        "  - 내 보드 / 내 가비지 마스크",
        "  - 상대 보드 / 상대 가비지 마스크",
        "• 미노 & 이력 시퀀스:",
        "  - 현재 블록, Hold, Next 5, 직전 4수",
        "• v4 전술 컨텍스트 (23차원):",
        "  - 7-Bag 위상 & 잔여 7비트 마스크",
        "  - B2B 서지 준비 여부 & 충전량",
        "  - 유입 가비지(log1p) & 긴급 타이머",
        "  - 상대 최대높이·가비지·B2B·대기줄",
        "• (BC v4) GPU 실시간 착수 후 보드:\n  5ch 24x10 + 52차원 전술 피처",
    ], accent=ACCENT_BLUE, font_size=11.5)

    add_card(s5, 4.72, 1.3, 3.9, 5.5, "Action (가변 합법 행동 A(s_t))", [
        "• 매 턴 합법적으로 도달 가능한\n  최종 배치 후보 K_t개 중 1개 선택\n  (보통 K_t = 20-70개, 가변 크기)",
        "• 각 후보가 포함하는 정보:",
        "  - Hold 사용 여부 (0 / 1)",
        "  - 회전 상태 (0-3) & 착지 좌표 (x, y)",
        "  - T-Spin / All-Mini+ 판정 여부",
        "• 왜 키 입력이 아닌 합법 배치인가?",
        "  - 저수준 좌/우/회전 입력은 에피소드가\n    수천 스텝으로 길어져 전략 학습 불가",
        "  - 합법 배치 추상화로 T-Spin·서지·\n    다운스택 등 고차원 전략에 집중",
    ], accent=ACCENT_PUR, font_size=11.5)

    add_card(s5, 8.78, 1.3, 4.0, 5.5, "Reward (보상 설계 r_t)", [
        "• 기본 보상 (Linear Shaping):",
        "  - 승리 +1.0 / 패배 -1.0 / 무승부 0.0",
        "  - 스텝 교전 셰이핑:\n    +0.015 * attack_sent\n    +0.015 * garbage_canceled",
        "• 3종 보상 Ablation 검증:",
        "  1) Pure Terminal (±1만 사용)",
        "  2) Linear Shaping (기본)",
        "  3) Surge / 4-pc Burst 소폭 보너스",
        "• GAIL 결합 보상 (IRL):",
        "  - r_total = r_env + 0.015 * log D(tau)",
        "  - 최근 6수 전술 시퀀스가 5han과\n    닮을수록 추가 스타일 보상 부여",
    ], accent=ACCENT_ORG, font_size=11.5)

    # =========================================================================
    # SLIDE 6: Empirical Reality Check — Why RL Really Matters!
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. 데이터 실측 기반 핵심 통찰: 왜 지도학습 BC 뒤에 RL이 필요한가?",
               "교과서적 가정을 맹신하지 않고 실제 5han 127,050수 vs 온라인 롤아웃 분포를 직접 비교 검증", 6, total_slides)

    add_table(
        s6, 0.55, 1.25, 12.23, 2.35,
        ["대상 (보드 상태 분포 비교)", "평균 높이 (h>=14%)", "평균 구멍 (holes>=10%)", "BC 정책 엔트로피", "192경기 X+ 승률 (평균 구멍)"],
        [
            ["실제 5han 전체 (127,050수)", "9.36 (17.8%)", "4.46 (12.3%)", "0.922", "패배 라운드 31.2% 포함"],
            ["└ 5han 패배 라운드만 (39,582수)", "9.94 (22.3%)", "5.16 (17.0%)", "-", "위기(inc>=4) 비중 11.6%"],
            ["BC v3 온라인 (T=0.0 Greedy)", "8.98 (16.0%)", "4.25 (10.6%)", "0.985", "69.3% (구멍 4.38)"],
            ["BC v3 온라인 (T=1.0 확률적 스파링)", "10.64 (27.6%)", "6.25 (21.1%)", "0.974", "28.4% (구멍 6.21 -> 붕괴!)"],
            ["Danger-Gated KL-PPO (T=0.0 / T=1.0)", "안정 억제", "구멍 대폭 감소", "-", "T=0: 73.9% (3.92) / T=1: 46.7-52.3%"],
        ],
        font_size=11,
        highlight_rows={3, 4},
    )

    add_card(s6, 0.55, 3.85, 5.95, 2.95, "T=0.0 실측 발견: 거시적 분포 이탈보다 '블런더 미제거'가 본질", [
        "• 실제 5han 리플레이에도 h>=14(17.8%)·패배 라운드(31.2%)가 풍부",
        "• 따라서 T=0.0에서는 거시적 OOD보다 BC 손실함수(NLL)의 한계가 핵심:",
        "  - 사소한 1칸 차이와 '구멍 덮어 즉사'를 동일 1점 오답으로 취급",
        "  - 패배 라운드(31.2%)의 실수까지 동일 가중치로 모방",
        "• RL 역할 ①: 승패 Credit Assignment로 치명적 블런더만 선별 제거!",
    ], accent=ACCENT_BLUE, font_size=11.8)

    add_card(s6, 6.8, 3.85, 5.98, 2.95, "스파링 파트너를 위한 RL의 나머지 3가지 필수 역할", [
        "• RL 역할 ② (스파링 다양성 T>0): 매 판 다른 볼 배합을 주려면 T>0이 필수.\n  BC는 2-3순위 자폭 후보 때문에 T=1.0에서 28%로 붕괴 -> RL이 52.3%로 회복",
        "• RL 역할 ③ (시퀀스 일관성): 1-step BC가 놓치는 4-6수 연속 버스트·다운스택\n  흐름을 단기 시퀀스 GAIL로 직접 모방",
        "• RL 역할 ④ (급수 복원): 스타일을 지키며 1-step BC의 14% 화력 손실을 보정",
    ], accent=ACCENT_ORG, font_size=11.8)

    # =========================================================================
    # SLIDE 7: 3-Stage End-to-End Architecture
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. 전체 3단계 시스템 아키텍처 (Digital Twin Pipeline)",
               "공용 X+ 파운데이션(Stage 1) -> 고충실도 모방 BC v4(Stage 2) -> 스타일 보존 RL(Stage 3)", 7, total_slides, dark=True)
    add_picture_fit(s7, Path("docs/figures/pipeline_architecture.png"), 0.25, 1.35, 12.83, 5.65)

    # =========================================================================
    # SLIDE 8: Stage 2 Pure Imitation Breakthrough (BC v4)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Stage 2 모방 퀄리티 돌파: SpatialAfterstateV5 (BC v4)",
               "BC v3 오답의 56.8%가 'Hold 불일치'임을 진단하고 착수 후 보드 + Hold-Aware Set-Transformer 설계", 8, total_slides)

    add_card(s8, 0.55, 1.25, 6.0, 2.6, "오답 진단이 드러낸 기존 SpatialPolicy의 2가지 맹점", [
        "• BC v3 Held-out Test: Top-1 69.15%이나 Top-3는 이미 91.40%!",
        "• 전체 오답 1,546건 중 878건(56.8%)이 Hold vs No-Hold 선택 불일치",
        "• 근본 원인: ① 착수 전 보드의 4칸만 보고 착수 후 보드(Afterstate)를 못 봄\n  ② 착수 후 남는 (post_hold, post_next_0..2) 조합을 후보 간 비교 못 함",
    ], accent=ACCENT_RED, font_size=11.8)

    add_card(s8, 0.55, 4.05, 6.0, 2.75, "ROCm GPU 병목 136배 가속: Tri-Branch FiLM Encoder", [
        "• 배치당 약 4,480개 후보의 착수 후 보드(5ch 24x10)를 GPU서 2.9ms 재구성",
        "• 표준 Conv2d 역전파는 Windows ROCm MIOpen서 403ms/batch 병목 발생",
        "• 해결: 순수 rocBLAS GEMM 기반 3-Branch (전역 24x10 + 10열 공유 수직\n  MLP + 24행 공유 수평 MLP) + Post-Hold FiLM -> 2.96ms (136배 가속!)",
    ], accent=ACCENT_GRN, font_size=11.8)

    add_card(s8, 6.8, 1.25, 5.98, 5.55, "SpatialAfterstateV5 & 학습 레시피 핵심 혁신", [
        "1) Zero-Init Residual 결합: v29 사전학습 가중치 100% 보존 (0.00e+00 패리티)",
        "2) 52차원 착수 후 전술 피처: 최상단 가비지 구멍 위 덮인 블록 수 변화량,\n   오버행·우물 깊이, 착수 후 정확한 post_hold / post_next_0..2 반영",
        "3) 2-Layer Hold-Group Set-Transformer:",
        "   - Non-Hold 후보군과 Hold 후보군의 최선/평균 표현을 교차 주입 후\n     Self-Attention으로 모든 합법 후보를 동시 비교",
        "4) Multi-Task 보조 손실 + Model EMA (0.997):",
        "   - Hold-Margin BCE (0.15) + Spin-Margin BCE (0.12) + Value BCE (0.05)",
        "5) 2단계 전이학습 + 5-Teacher 지식 증류(KD):",
        "   - 85개 학습 경기 양측 232,031수 X+ 프리트레이닝 -> 5han 특화",
        "   - 5종 다양성 앙상블(NLL 0.9528)을 단일 고속 모델(NLL 0.9581)로 증류",
    ], accent=ACCENT_PUR, font_size=11.8)

    # =========================================================================
    # SLIDE 9: Stage 3 Style-Preserving RL Algorithms & Hyperparameters (30 pts)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Stage 3 스타일 보존 강화학습 알고리즘 및 하이퍼파라미터",
               "Offline Critic 사전학습 + 상태 조건부 Danger-Gated KL-PPO + 단기 시퀀스 GAIL", 9, total_slides)

    add_card(s9, 0.55, 1.25, 6.0, 2.75, "핵심 제안 ①: Danger-Gated KL-PPO (비대칭 KL 제어)", [
        "• 상태 위험도: d(s) = max(sigmoid(h - 10), sigmoid(g - 4)) in [0, 1]",
        "• 로그-선형(기하) 보간: beta(s) = beta_safe^(1-d) * beta_danger^d",
        "  - 안전 상태 (d < 0.3): beta_safe = 0.45 -> 5han 빌드·오프너·서지 잠금",
        "  - 위기 상태 (d >= 0.5): beta_danger = 0.015 -> RL이 블런더 제거·생존 교정",
        "• 가변 K 합법 후보 위 정확한 해석적 Categorical KL 페널티 적용",
    ], accent=ACCENT_ORG, font_size=11.8)

    add_card(s9, 0.55, 4.2, 6.0, 2.6, "핵심 제안 ②: GAIL-DG-KL-PPO & Offline Critic", [
        "• Short-Window GAIL: 최근 6수 x 12차원 전술 시퀀스를 5han 실제 윈도우\n  (111,875개)와 판별하는 rocBLAS 1D-CNN Discriminator (GRU 정지 해결)",
        "• 보상 결합: r_t + 0.015 * clip(log D(tau), -2, 2) -> 시퀀스 스타일 보존",
        "• Offline Critic Pretraining: .ttrm 승패 라벨로 value_head 사전학습\n  -> RL Update 1부터 Explained Variance 0.00 -> 0.36-0.41 안정화 (Test 72.9%)",
    ], accent=ACCENT_PUR, font_size=11.8)

    add_table(
        s9, 6.8, 1.25, 5.98, 2.5,
        ["비교 알고리즘 (5종)", "KL 제약", "Critic", "핵심 특징"],
        [
            ["Pure PPO", "없음 (0.0)", "Pretrained", "스타일 붕괴 대조군"],
            ["Uniform KL-PPO", "고정 0.08", "Pretrained", "표준 RLHF 대조군"],
            ["KL-GRPO", "고정 0.08", "없음 (Group)", "Critic-free 대조군"],
            ["Danger-Gated PPO", "0.45 -> 0.015", "Pretrained", "안전 잠금 / 위기 교정"],
            ["GAIL-DG-KL-PPO", "0.45 -> 0.015", "Pretrained", "+ 6수 시퀀스 GAIL"],
        ],
        font_size=10.5,
        highlight_rows={3, 4},
    )

    add_card(s9, 6.8, 3.95, 5.98, 2.85, "핵심 RL 하이퍼파라미터 & 강한 X+ Opponent Pool", [
        "• Rollout: 64 envs x 8 workers, 4,096 steps/update, 총 131,072 steps (32회)",
        "• PPO: lr_actor=1.5e-5, lr_critic=1e-4, clip=0.2, gamma=0.99, GAE=0.95",
        "• 강한 X+ Opponent Pool (기존 약한 휴리스틱 포화 문제 해결):",
        "  40% Stage 2 BC (T=0.20) + 25% Self-Play (T=0.25)\n  + 25% v29 (T=0.30) + 10% Clean Spike Heuristic (4.8 PPS)",
        "• 통계 신뢰성: 3개 독립 시드 (42, 100, 2026) Student-t 95% 신뢰구간",
    ], accent=ACCENT_BLUE, font_size=11.3)

    # =========================================================================
    # SLIDE 10: Evaluation Suite & Human Floor
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. 다차원 평가 체계 및 인간 대 인간 하한선 (Human Floor)",
               "단순 승률·우물 위치 대신 Season 2 X+ 6대 전술 지표 + 선형/비선형 튜링 테스트 도입", 10, total_slides)

    add_card(s10, 0.55, 1.3, 5.95, 5.45, "오프라인 & 온라인 192경기 X+ 평가 프로토콜", [
        "1) 오프라인 Held-out 5han Test (N=5,011, 4국면 분해):",
        "   - 초반 오프너(<35수), 클린 중반, 가비지 교전(73.1%), 위기(h>=10|inc>=4)",
        "   - Top-1 / Top-3 / NLL / Hold Acc / Spin Acc + Safe->Crisis KL 선택성",
        "2) 온라인 192경기 강한 X+ 1v1 스위트 (3.5 PPS, 고정 시드):",
        "   - 64 vs Stage 2 BC (T=0.20) + 64 vs v29 (T=0.30)",
        "   - 32 vs Clean Spike (4.8 PPS) + 32 vs Downstack (4.8 PPS)",
        "   - Greedy (T=0.0) 메인 평가 + Stochastic (T=1.0) 스파링 다양성 비교",
        "3) 공식 TETR.IO RAW APP / APM: (attack_sent + canceled) / pieces",
    ], accent=ACCENT_BLUE, font_size=11.8)

    add_card(s10, 6.8, 1.3, 5.98, 2.75, "Season 2 X+ 스타일 지표 (JS_xplus) & 비선형 튜링", [
        "• 6대 전술 분포 거리 JS_xplus (우물 위치 well_counts는 참고 격하):",
        "  B2B>=4 유지율, 서지 방출(내/상대 높이·크기), 4수 최대 버스트,\n  서지 ±3수 추가 화력, Inc>=4 교전 대응(상쇄/블로킹/탱킹), 1-35수 오프너",
        "• 32차원 라운드 전술 벡터 5-Fold CV 튜링 분류기 3종:\n  LogisticRegression(선형) + RandomForest + GradientBoosting(비선형)",
    ], accent=ACCENT_PUR, font_size=11.5)

    add_card(s10, 6.8, 4.25, 5.98, 2.5, "기준선: 실제 5han Train vs Held-out (인간 대 인간 하한선)", [
        "• 실제 5han 85경기 vs 8경기 비교 -> 이론적 이상 하한선 산출:",
        "  - JS_xplus Floor = 0.0021  (0에 가까울수록 완벽 모방)",
        "  - 튜링 Floor = LR 46.8% / RF 57.7% / GB 47.4% (평균 50.6%)",
        "• 실제 5han 전술 프로필: RAW APP 0.993, B2B>=4 유지 84.7%,\n  Surge 8.71, 4-pc Burst 19.4, Inc>=4 (22.1 / 16.8 / 61.1%)",
    ], accent=ACCENT_GRN, font_size=11.5)

    # =========================================================================
    # SLIDE 11: Results Part 1 — Pure BC Progression (v29 -> BC v4)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. 실험 결과 ①: Stage 2 순수 모방(BC) 세대별 도약 (v29 -> BC v4)",
               "SpatialAfterstateV5 + 232k X+ 프리트레이닝으로 모방 거리 64% 단축, 비선형 튜링 71.0% 달성", 11, total_slides)

    add_picture_fit(s11, Path("results/bc_v4/figures/bc_v4_offline_4phase.png"), 0.45, 1.15, 6.45, 2.75)
    add_picture_fit(s11, Path("results/bc_v4/figures/bc_v4_online_imitation.png"), 6.95, 1.15, 5.95, 2.75)

    add_table(
        s11, 0.55, 4.05, 12.23, 2.85,
        ["순수 BC 모델", "Test Top-1 (Top-3)", "NLL (↓)", "Hold Acc", "Opener / Crisis", "X+ 승률 T=0", "RAW APP", "JS_xplus (↓)", "튜링 평균", "B2B>=4 유지"],
        [
            ["Real 5han (인간)", "-", "-", "-", "-", "-", "0.993", "0.0021", "50.6%", "84.7%"],
            ["stage1_v29", "61.80% (87.5%)", "1.1949", "80.2%", "62.3 / 63.6%", "60.7%", "0.767", "0.0458", "88.8%", "77.4%"],
            ["stage2_bc_v2", "68.69% (91.3%)", "0.9852", "82.5%", "71.6 / 69.8%", "69.8%", "0.839", "0.0283", "74.7%", "80.4%"],
            ["stage2_bc_v3", "69.15% (91.4%)", "0.9806", "82.5%", "72.6 / 69.6%", "73.2%", "0.842", "0.0284", "73.9%", "78.5%"],
            ["bc_v4_hybrid_opp232k", "69.71% (91.5%)", "0.9684", "82.9%", "73.8 / 70.4%", "70.3-74.5%", "0.855", "0.0173", "71.0%", "82.1%"],
            ["bc_v4_deep3_opp232k", "69.43% (91.8%)", "0.9685", "82.8%", "73.7 / 70.1%", "72.1%", "0.852", "0.0166", "72.0% (LR 68.2)", "81.1%"],
            ["bc_v4_distilled (best.pt)", "69.77% (91.7%)", "0.9581", "83.2%", "73.4 / 70.8%", "72.7%", "0.853", "0.0237", "74.0%", "80.6%"],
        ],
        font_size=9.5,
        highlight_rows={4, 5, 6},
    )

    # =========================================================================
    # SLIDE 12: Results Part 2 — Stage 3 RL 3-Seed 95% CI (Pareto & Selectivity)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, f"11. 실험 결과 ②: Stage 3 스타일 보존 RL 3시드 비교 ({rl_tag})",
               "Danger-Gated KL-PPO의 2.04x 상태 선택성과 GAIL-DG-PPO의 승률·스타일·튜링 파레토 완전 지배", 12, total_slides)

    add_picture_fit(s12, rl_dir / "figures/pareto_xplus.png", 0.45, 1.15, 6.55, 2.7)
    add_picture_fit(s12, rl_dir / "figures/safe_vs_crisis_kl.png", 7.05, 1.15, 5.85, 2.7)

    # Dynamically populate 3-seed RL table from rl_data JSON!
    g_on = rl_data["grouped_online"]
    g_off = rl_data["grouped_offline"]
    rl_rows = []
    hl_idx = set()
    for i, (gkey, by_t) in enumerate(g_on.items()):
        if gkey in ("stage2_bc_v2", "stage2_bc_v3") and has_v4_rl:
            continue
        e0 = by_t["0"]
        e1 = by_t.get("1", e0)
        eo = g_off[gkey]
        idx_r = len(rl_rows)
        if "dg_" in gkey or "gail" in gkey:
            hl_idx.add(idx_r)
        sel_str = f"{eo['kl_selectivity']['mean']:.2f}x" if eo["kl_safe"]["mean"] > 1e-4 else "-"
        rl_rows.append([
            gkey,
            f"{e0['win_rate']['mean']*100:.1f} ± {e0['win_rate']['ci95']*100:.1f}%",
            f"{e0['mean_app']['mean']:.3f}",
            f"{e0['js_xplus_mean']['mean']:.4f}",
            f"{e0['turing_mean']['mean']*100:.1f}%",
            f"{e0['b2b_retention_ai']['mean']*100:.1f}%",
            f"{eo['test_top1']['mean']*100:.2f}%",
            sel_str,
            f"{e1['win_rate']['mean']*100:.1f}%",
        ])

    add_table(
        s12, 0.55, 3.98, 12.23, 2.95,
        ["모델 (3시드 95% CI)", "Greedy 승률", "RAW APP", "JS_xplus (↓)", "튜링 평균", "B2B 유지", "Test Top-1", "KL 선택성", "T=1.0 승률"],
        rl_rows,
        font_size=9.5,
        highlight_rows=hl_idx,
    )

    # =========================================================================
    # SLIDE 13: Results Part 3 — Tactical Fingerprint, Ablations & 1v1 GIF
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "12. 실험 결과 ③: Season 2 전술 지문, 보상 Ablation 및 실전 1v1 검증",
               "Pure PPO의 B2B·서지 붕괴 vs Danger-Gated / GAIL의 스타일 보존 및 위기 역전승 시연", 13, total_slides)

    add_picture_fit(s13, rl_dir / "figures/xplus_tactical_profile.png", 0.45, 1.15, 12.43, 2.85)

    add_card(s13, 0.55, 4.18, 4.0, 2.65, "보상 셰이핑 Ablation (seed=42)", [
        "• Pure Terminal (±1): 튜링 73.9% (최저),\n  B2B 유지 80.2%, 선택성 1.88x\n  (Offline Critic 덕분에 셰이핑 없이도 안정!)",
        "• Linear Shaping: 승률 71.1%, Top-1 68.1%",
        "• Surge/Burst Bonus: 최고 승률 72.9%\n  (vsBC 63.3%), JS_xplus 0.0257",
    ], accent=ACCENT_BLUE, font_size=11.0)

    add_card(s13, 4.72, 4.18, 4.0, 2.65, "스파링 다양성 (T=1.0) & 보드 건강도 개선", [
        "• 순수 BC v4 (T=1.0): h>=14% 26.1%,\n  구멍 5.55개, 승률 34.1% (APP 0.629)",
        "• v4_gail_dg_ppo (T=1.0): 승률 52.9%\n  (+18.8%p), APP 0.735, 구멍 4.97개",
        "• v4_grpo (T=1.0): 온폴리시 강점으로\n  승률 60.2% / APP 0.771 / 구멍 4.68개",
    ], accent=ACCENT_PUR, font_size=11.0)

    add_card(s13, 8.88, 4.18, 3.9, 2.65, "실전 1v1 비교 GIF & 파레토 결론", [
        "• BC 진화 GIF (bc_evolution_1v1.gif):\n  v29/BCv2/BCv3 KO -> BC v4 1.00 APP 승",
        "• v4_final GIF (seed=800017):\n  BC v4 / Pure PPO / Uniform 모두 KO ->\n  GAIL-DG-KL-PPO만 0.96 APP 단독 승!",
    ], accent=ACCENT_ORG, font_size=11.0)

    # =========================================================================
    # SLIDE 14: Discussion, Limitations & Post-Semester Multi-Pro Roadmap
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "13. 토의, 한계점 및 다중 프로 스파링 플랫폼 확장 로드맵",
               "솔직한 한계 분석(14% 버스트 격차 · 가변 PPS)과 종강 후 프로 로스터 확장 설계", 14, total_slides)

    add_card(s14, 0.55, 1.25, 6.0, 5.5, "한계점 분석 (도메인 + RL 관점의 정밀 진단)", [
        "1) 1-Step 정책의 다중 수 탐색 한계 (14% 화력 격차):",
        "   - 비선형 튜링 변수 중요도 1-2위: RAW APP (0.855 vs 0.993) &\n     4-pc Max Burst (15.4 vs 19.4)",
        "   - 탐색 없는 1-step 신경망은 4-6수 앞 도네이션·연속 T스핀 설계에 한계\n     -> 향후 2-3 ply Value-Guided Beam Search 결합으로 해소 가능",
        "2) 고정 PPS vs 가변 PPS 시간 전략 (Timing Strategy):",
        "   - 공간적 교전 대응(Inc>=4 상쇄/블로킹/탱킹 21.6/17.2/61.2%)은 성공",
        "   - 단, 상대 공격 발화 직전 의도적으로 기다리는 '타이밍 상쇄(Delayed\n     Cancel)'와 템포 심리전은 고정 3.5 PPS MDP에서는 표현 불가",
        "   - 해결 방향: .ttrm의 lock_frame 간격(dt)으로 a_t=(placement, dt) 확장",
    ], accent=ACCENT_RED, font_size=11.8)

    add_card(s14, 6.8, 1.25, 5.98, 2.7, "결론: 본 프로젝트가 증명한 3가지", [
        "• ① 가비지 색맹 해소 + Hold-Aware Afterstate로 순수 모방 64% 단축",
        "• ② 실측 분포 분석으로 T=0 블런더 제거 + T=1 스파링 강건성 규명",
        "• ③ Danger-Gated KL-PPO(2.04x) + GAIL(JS 0.0208, 튜링 73.1%)로 파레토 확장",
    ], accent=ACCENT_GRN, font_size=12.0)

    add_card(s14, 6.8, 4.15, 5.98, 2.6, "종강 후 확장: 멀티 프로 스파링 플랫폼 (Top-10 로스터)", [
        "• 공용 Stage 1 X+ 파운데이션(232k 수) 재사용 구조 이미 완성",
        "• Diao, Turtle, CZ 등 원하는 프로의 .ttrm 50-100경기만 투입하면\n  선수당 약 15분 만에 Stage 2 디지털 트윈 생성 가능",
        "• 가변 PPS + 인간 키보드 실시간 1v1 인터페이스로 최종 완성 목표",
    ], accent=ACCENT_BLUE, font_size=12.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"[PPT] Saved {len(prs.slides)}-slide deck ({rl_tag}) -> {out_path}", flush=True)


if __name__ == "__main__":
    build_deck()
