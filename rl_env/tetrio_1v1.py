"""TETR.IO Season 2 1v1 Battle Environment with async PPS scheduling, Surge, and Style Telemetry.

Supports both fast built-in heuristic opponents and neural opponents (Stage 1 pi_base,
Stage 2 pi_BC, or Self-Play snapshots) via dual-side step interface.
"""
from collections import deque
from dataclasses import dataclass, field, replace
import math
import random
from typing import Dict, List, Optional, Tuple
import numpy as np

from engine.pieces import PieceType
from engine.rng import BagGenerator, TetrIORNG
from engine.rules import GameRules

from .fast_board import (
    SEASON2_LEAGUE_RULES,
    FastBoard,
    FastCandidate,
    encode_fast_decision,
    fast_generate_decision_candidates,
)


def classify_clear(lines: int, spin: Optional[str], is_pc: bool) -> Optional[str]:
    if lines <= 0:
        return None
    if is_pc:
        return "PC"
    if spin == "full":
        return f"TSpin-{min(lines, 3)}"
    if spin == "mini":
        return f"Mini-{min(lines, 3)}"
    return f"Line-{min(lines, 4)}"


class HeuristicOpponent:
    """Fast rule-based opponents for Opponent Pool diversity (aggro, downstack, clean spike)."""

    def __init__(self, style: str = "aggro"):
        if style not in ("aggro", "downstack", "spike"):
            raise ValueError(f"Unknown heuristic style: {style}")
        self.style = style

    def select_action(self, candidates: List[FastCandidate], incoming_garbage: float = 0.0) -> int:
        best_idx = 0
        best_score = -1e18
        if self.style == "aggro":
            for i, c in enumerate(candidates):
                spin_bonus = 2.5 if c.tspin_type == "full" else (0.8 if c.tspin_type == "mini" else 0.0)
                b2b_bonus = 1.2 if c.next_b2b > 0 else 0.0
                score = (
                    2.6 * (c.attack_sent + c.surge_attack)
                    + spin_bonus
                    + b2b_bonus
                    + 0.4 * c.lines_cleared
                    - 1.8 * c.holes
                    - 0.45 * c.board_height
                    - 0.12 * c.bumpiness
                )
                if score > best_score:
                    best_score = score
                    best_idx = i
        elif self.style == "spike":
            # Clean B2B charger + timed Surge / counter-spike when incoming is high
            urgent = incoming_garbage >= 4.0
            for i, c in enumerate(candidates):
                raw_atk = c.attack_sent + c.surge_attack
                spin_bonus = 3.2 if c.tspin_type == "full" else (1.0 if c.tspin_type == "mini" else 0.0)
                tet_bonus = 2.2 if c.lines_cleared >= 4 else 0.0
                b2b_bonus = 1.8 if c.next_b2b > 0 else 0.0
                # Penalize wasteful single/double clears that break B2B unless urgent or releasing large surge
                b2b_break_pen = -3.0 if (c.lines_cleared in (1, 2) and c.tspin_type is None and c.surge_attack == 0 and not urgent) else 0.0
                atk_w = 3.6 if urgent else 2.2
                score = (
                    atk_w * raw_atk
                    + spin_bonus
                    + tet_bonus
                    + b2b_bonus
                    + b2b_break_pen
                    + (1.2 if urgent else 0.4) * c.garbage_cleared
                    - 3.5 * c.holes
                    - 0.65 * c.board_height
                    - 0.18 * c.bumpiness
                )
                if score > best_score:
                    best_score = score
                    best_idx = i
        else:  # downstack
            for i, c in enumerate(candidates):
                score = (
                    1.3 * (c.attack_sent + c.surge_attack)
                    + 1.4 * c.garbage_cleared
                    + 0.8 * c.lines_cleared
                    - 3.2 * c.holes
                    - 0.95 * c.board_height
                    - 0.22 * c.bumpiness
                )
                if score > best_score:
                    best_score = score
                    best_idx = i
        return best_idx


@dataclass
class PlayerTelemetry:
    pieces: int = 0
    lines: int = 0
    attack_sent: int = 0
    surge_sent: int = 0
    garbage_canceled: int = 0
    garbage_tanked: int = 0
    garbage_cleared: int = 0
    holds: int = 0
    max_b2b: int = 0
    clear_counts: Dict[str, int] = field(default_factory=dict)
    well_counts: List[int] = field(default_factory=lambda: [0] * 10)
    height_sum: float = 0.0
    height_samples: int = 0
    holes_sum: float = 0.0
    surge_releases: List[int] = field(default_factory=list)
    opener_seq: List[Tuple[int, int, int, int]] = field(default_factory=list)
    # Compact per-step log for Season 2 X+ style metrics & GAIL discriminator:
    # (b2b_before, next_b2b, raw_atk, surge_atk, own_h_before, opp_h_before,
    #  inc_before, canceled, combo_blocked, tanked, cleared, spin_code,
    #  gb_cleared, hold_used, phys_x, piece_id)
    step_records: List[Tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int]] = field(
        default_factory=list
    )

    def to_dict(self) -> dict:
        return {
            "pieces": self.pieces,
            "lines": self.lines,
            "attack_sent": self.attack_sent,
            "surge_sent": self.surge_sent,
            "garbage_canceled": self.garbage_canceled,
            "garbage_tanked": self.garbage_tanked,
            "garbage_cleared": self.garbage_cleared,
            "holds": self.holds,
            "max_b2b": self.max_b2b,
            "clear_counts": dict(self.clear_counts),
            "well_counts": list(self.well_counts),
            "mean_height": self.height_sum / max(1, self.height_samples),
            "mean_holes": self.holes_sum / max(1, self.height_samples),
            "surge_releases": list(self.surge_releases),
            "opener_seq": list(self.opener_seq),
            "step_records": list(self.step_records),
        }


class PlayerState:
    """Mutable per-player match state implementing TETR.IO Season 2 combat mechanics."""

    __slots__ = (
        "board", "bag", "rngex", "current", "held", "b2b", "combo",
        "history", "pending", "last_clear", "last_column", "column_changed",
        "pps", "next_time", "topped_out", "termination", "total_sent",
        "telemetry", "candidates", "rules",
    )

    def __init__(self, seed: int, pps: float, rules: GameRules = SEASON2_LEAGUE_RULES):
        self.rules = rules
        self.board = FastBoard()
        self.bag = BagGenerator(seed)
        self.rngex = TetrIORNG(seed ^ 0x5A5A5A)
        self.current: int = int(self.bag.next_piece())
        self.held: int = int(PieceType.NONE)
        self.b2b: int = 0
        self.combo: int = -1
        self.history: deque = deque(maxlen=4)
        self.pending: List[dict] = []  # [{'amt': int, 'ready_frame': float}]
        self.last_clear: bool = False
        self.last_column: Optional[int] = None
        self.column_changed: bool = False
        self.pps: float = float(pps)
        self.next_time: float = 0.0  # seconds
        self.topped_out: bool = False
        self.termination: Optional[str] = None
        self.total_sent: int = 0
        self.telemetry = PlayerTelemetry()
        self.candidates: List[FastCandidate] = []

    def pending_amount(self) -> int:
        return sum(g["amt"] for g in self.pending)

    def min_timer_frames(self, current_frame: float) -> float:
        if not self.pending:
            return 0.0
        return min(max(0.0, g["ready_frame"] - current_frame) for g in self.pending)

    def refresh_candidates(self, rules: GameRules) -> List[FastCandidate]:
        nxt = [int(p) for p in self.bag.peek_next(5)]
        cands = fast_generate_decision_candidates(
            self.board, self.current, self.held, nxt,
            self.b2b, self.combo, rules=rules, can_hold=True, can_clutch=self.last_clear,
        )
        self.candidates = cands
        if not cands:
            self.topped_out = True
            self.termination = "blocked_spawn"
        return cands

    def ready_amount(self, current_frame: float) -> int:
        return sum(g["amt"] for g in self.pending if g["ready_frame"] <= current_frame + 1e-8)

    def remaining_bag_7bit(self) -> np.ndarray:
        from v4_features import compute_remaining_bag_mask
        drawn = self.bag.bag_count * 7 - len(self.bag.queue)
        rem = (7 - (drawn % 7)) % 7
        rem_pieces = [int(p) for p in self.bag.queue[:rem]] if rem > 0 else []
        return compute_remaining_bag_mask(rem_pieces)

    def encode_obs(self, other: "PlayerState", current_frame: float, rules: GameRules = SEASON2_LEAGUE_RULES) -> dict:
        nxt = [int(p) for p in self.bag.peek_next(5)]
        return encode_fast_decision(
            board=self.board,
            opp_board=other.board,
            current_piece=self.current,
            hold_piece=self.held,
            next_queue=nxt,
            history=list(self.history),
            incoming_garbage=float(self.pending_amount()),
            garbage_timer_frames=self.min_timer_frames(current_frame),
            combo=self.combo,
            b2b=self.b2b,
            candidates=self.candidates,
            include_v4=True,
            piece_idx=self.telemetry.pieces,
            rem_bag_7bit=self.remaining_bag_7bit(),
            opp_b2b=other.b2b,
            opp_pending=float(other.pending_amount()),
            ready_incoming=float(self.ready_amount(current_frame)),
            total_sent_so_far=self.total_sent,
            rules=rules,
        )

    def _reroll_column(self) -> int:
        col = math.floor(self.rngex.next_float() * 10)
        self.last_column = col
        return col

    def _send_chunk(self, amount: int, opp: "PlayerState", current_frame: float, rules: GameRules) -> Tuple[int, int]:
        """Cancel own pending garbage, then queue remainder to opponent. Returns (sent, canceled)."""
        if amount <= 0:
            return 0, 0
        cancel_budget = amount + math.floor((rules.cancelmultiplier - 1.0) * amount)
        if self.telemetry.pieces <= rules.openerphase and self.pending_amount() >= self.total_sent:
            cancel_budget += amount
        canceled = 0
        while cancel_budget > 0 and self.pending:
            g = self.pending[0]
            take = min(cancel_budget, g["amt"])
            used_normal = min(amount, take)
            amount -= used_normal
            g["amt"] -= take
            cancel_budget -= take
            canceled += take
            if g["amt"] <= 0:
                self.pending.pop(0)
                self._reroll_column()
                self.column_changed = True
        sent = 0
        if amount > 0:
            sent = amount
            self.total_sent += sent
            delay_frames = rules.garbagespeed + rules.garbageare
            opp.pending.append({"amt": sent, "ready_frame": current_frame + delay_frames})
        return sent, canceled

    def _tank_ready_garbage(self, current_frame: float, rules: GameRules) -> Tuple[int, bool]:
        """Tank active garbage packets up to garbagecap. Returns (lines_tanked, survived)."""
        cap = rules.garbagecap
        tanked = 0
        active = [g for g in self.pending if g["ready_frame"] <= current_frame + 1e-8]
        self.pending = active + [g for g in self.pending if g not in active]
        for g in list(self.pending):
            if g["ready_frame"] > current_frame + 1e-8:
                continue
            while g["amt"] > 0 and tanked < cap:
                g["amt"] -= 1
                if self.last_column is None:
                    col = self._reroll_column()
                else:
                    col = self.last_column
                if not self.board.push_garbage(1, col):
                    self.topped_out = True
                    self.termination = "garbage_overflow"
                    return tanked, False
                self.column_changed = False
                tanked += 1
                if g["amt"] == 0:
                    self.pending.remove(g)
                    self._reroll_column()
                    self.column_changed = True
            if tanked >= cap:
                break
        return tanked, True

    def apply_action(self, action_idx: int, opp: "PlayerState", current_frame: float,
                     rules: GameRules) -> dict:
        """Apply candidate action_idx, resolve Surge/cancel/garbage, advance queue & clock."""
        cand = self.candidates[action_idx]
        tel = self.telemetry

        # Capture pre-action combat state for Season 2 X+ style telemetry & GAIL
        b2b_before = self.b2b
        own_h_before = self.board.max_height()
        opp_h_before = opp.board.max_height()
        inc_before = self.pending_amount()
        ready_before = self.ready_amount(current_frame)

        # Record pre-placement board well for style histogram
        well = self.board.well_column()
        if well is not None:
            tel.well_counts[well] += 1

        if cand.hold_used:
            tel.holds += 1
            old = self.current
            self.current = int(self.bag.next_piece()) if self.held == int(PieceType.NONE) else self.held
            self.held = old

        cleared, all_above_20 = self.board.lock_candidate(cand)
        self.b2b = cand.next_b2b
        self.combo = cand.next_combo
        self.last_clear = cleared > 0

        tel.pieces += 1
        tel.lines += cleared
        tel.garbage_cleared += cand.garbage_cleared
        if self.b2b > tel.max_b2b:
            tel.max_b2b = self.b2b
        tel.height_sum += cand.board_height
        tel.holes_sum += cand.holes
        tel.height_samples += 1

        ctype = classify_clear(cleared, cand.tspin_type, cand.is_pc)
        if ctype is not None:
            tel.clear_counts[ctype] = tel.clear_counts.get(ctype, 0) + 1
        if tel.pieces <= 35:
            tel.opener_seq.append((cand.piece, cand.rot, cand.phys_x, int(cand.hold_used)))

        # Resolve Season 2 Surge (3-chunk split) + Normal Attack + PC
        total_sent = 0
        total_canceled = 0
        surge = cand.surge_attack
        if surge > 0:
            tel.surge_sent += surge
            tel.surge_releases.append(surge)
            chunk = math.floor(surge / 3 + 0.5)
            for n in (chunk, chunk, surge - 2 * chunk):
                if n > 0:
                    s, c = self._send_chunk(n, opp, current_frame, rules)
                    total_sent += s
                    total_canceled += c

        pc_atk = math.floor(rules.allclear_garbage * rules.garbagemultiplier) if cand.is_pc else 0
        normal_atk = cand.attack_sent - pc_atk
        if normal_atk > 0:
            s, c = self._send_chunk(normal_atk, opp, current_frame, rules)
            total_sent += s
            total_canceled += c
        if pc_atk > 0:
            s, c = self._send_chunk(pc_atk, opp, current_frame, rules)
            total_sent += s
            total_canceled += c

        tel.attack_sent += total_sent
        tel.garbage_canceled += total_canceled

        # History update (matches engine/simulator.py)
        self.history.append((cand.piece, cand.rot, cand.phys_x, cleared))

        # Garbage tanking (combo blocking: clears/attacks postpone incoming garbage)
        blocked = rules.garbageblocking == "combo blocking" and (cleared > 0 or cand.attack_sent > 0 or surge > 0)
        tanked = 0
        combo_blocked_amt = 0
        if not blocked:
            tanked, survived = self._tank_ready_garbage(current_frame, rules)
            tel.garbage_tanked += tanked
        else:
            combo_blocked_amt = min(rules.garbagecap, max(0, ready_before - total_canceled))
            survived = True

        spin_code = 2 if cand.tspin_type == "full" else (1 if cand.tspin_type == "mini" else 0)
        raw_atk = cand.attack_sent + surge
        tel.step_records.append((
            b2b_before, self.b2b, raw_atk, surge, own_h_before, opp_h_before,
            inc_before, total_canceled, combo_blocked_amt, tanked, cleared,
            spin_code, cand.garbage_cleared, int(cand.hold_used), cand.phys_x, cand.piece,
        ))

        # Lock-out check (all 4 blocks above row 20 without clutch clear)
        if survived and all_above_20 and not (cleared > 0 and rules.clutch):
            self.topped_out = True
            self.termination = "lock_out"

        # Draw next piece & advance clock
        self.current = int(self.bag.next_piece())
        self.next_time += 1.0 / self.pps

        return {
            "attack_sent": total_sent,
            "raw_attack": cand.attack_sent + surge,
            "canceled": total_canceled,
            "tanked": tanked,
            "cleared": cleared,
        }


class Tetrio1v1Env:
    """Single-instance TETR.IO Season 2 1v1 RL Environment.

    Dual-turn protocol for fast GPU batching:
      - `reset(...)` returns `(obs, actor_turn, info)` where `actor_turn` is 0 (agent) or 1 (neural opp).
      - Built-in heuristic opponents (`aggro`, `downstack`) execute internally so `actor_turn` is always 0.
      - Neural opponents (`base_bc`, `self_play`, `eval_opp`) pause at `actor_turn == 1` so the caller
        can batch GPU forward passes across all parallel envs in one call!
    """

    def __init__(
        self,
        rules: GameRules = SEASON2_LEAGUE_RULES,
        max_pieces: int = 300,
        agent_pps: float = 3.5,
        opp_pps_range: Tuple[float, float] = (3.0, 3.8),
        margin_time_sec: float = 60.0,
        margin_rate: float = 0.02,
        attack_shaping: float = 0.003,
        cancel_shaping: float = 0.003,
        surge_shaping: float = 0.0,
        burst_shaping: float = 0.0,
    ):
        self.base_rules = rules
        self.max_pieces = max_pieces
        self.agent_pps = agent_pps
        self.opp_pps_range = opp_pps_range
        self.margin_time_sec = margin_time_sec
        self.margin_rate = margin_rate
        self.attack_shaping = attack_shaping
        self.cancel_shaping = cancel_shaping
        self.surge_shaping = surge_shaping
        self.burst_shaping = burst_shaping

        self._heuristics = {
            "heuristic_aggro": HeuristicOpponent("aggro"),
            "heuristic_downstack": HeuristicOpponent("downstack"),
            "heuristic_spike": HeuristicOpponent("spike"),
        }
        self.p0: Optional[PlayerState] = None
        self.p1: Optional[PlayerState] = None
        self.opp_kind: str = "base_bc"
        self.done: bool = True
        self.winner: Optional[int] = None
        self.current_turn: int = 0
        self.pending_agent_shaping: float = 0.0
        self.match_seed: int = 0

    def _effective_rules(self, time_sec: float) -> GameRules:
        if time_sec <= self.margin_time_sec or self.margin_rate <= 0:
            return self.base_rules
        mult = self.base_rules.garbagemultiplier + (time_sec - self.margin_time_sec) * self.margin_rate
        return replace(self.base_rules, garbagemultiplier=mult)

    def _is_heuristic_opp(self) -> bool:
        return self.opp_kind in self._heuristics

    def reset(
        self,
        seed: int,
        opp_kind: str = "base_bc",
        agent_pps: Optional[float] = None,
        opp_pps: Optional[float] = None,
    ) -> Tuple[Optional[dict], int, dict]:
        rng = random.Random(seed)
        self.match_seed = int(seed)
        self.opp_kind = opp_kind
        p0_pps = float(agent_pps if agent_pps is not None else self.agent_pps)
        if opp_pps is None:
            lo, hi = self.opp_pps_range
            p1_pps = rng.uniform(lo, hi)
        else:
            p1_pps = float(opp_pps)

        bag_seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        if bag_seed == 0:
            bag_seed = 42
        # Both players share the same 7-bag sequence, matching TETRA LEAGUE
        self.p0 = PlayerState(bag_seed, p0_pps, self.base_rules)
        self.p1 = PlayerState(bag_seed, p1_pps, self.base_rules)
        # Small random initial stagger to break tie deterministically
        self.p0.next_time = 0.0
        self.p1.next_time = 0.001
        self.done = False
        self.winner = None
        self.pending_agent_shaping = 0.0

        return self._advance_to_next_decision()

    def _check_terminal(self) -> bool:
        if self.p0.topped_out and self.p1.topped_out:
            self.done = True
            self.winner = None
            return True
        if self.p0.topped_out:
            self.done = True
            self.winner = 1
            return True
        if self.p1.topped_out:
            self.done = True
            self.winner = 0
            return True
        if self.p0.telemetry.pieces >= self.max_pieces or self.p1.telemetry.pieces >= self.max_pieces:
            self.done = True
            self.winner = None
            return True
        return False

    def _terminal_reward(self) -> float:
        if self.winner == 0:
            return 1.0
        if self.winner == 1:
            return -1.0
        return 0.0

    def _episode_info(self) -> dict:
        t0 = self.p0.telemetry
        t1 = self.p1.telemetry
        dur_min = max(1e-6, max(self.p0.next_time, self.p1.next_time) / 60.0)
        raw_atk0 = t0.attack_sent + t0.garbage_canceled
        raw_atk1 = t1.attack_sent + t1.garbage_canceled
        return {
            "match_seed": self.match_seed,
            "opp_kind": self.opp_kind,
            "winner": self.winner,
            "win": 1.0 if self.winner == 0 else (0.5 if self.winner is None else 0.0),
            "duration_sec": max(self.p0.next_time, self.p1.next_time),
            "agent_pps": self.p0.pps,
            "opp_pps": self.p1.pps,
            "agent_apm": raw_atk0 / dur_min,
            "opp_apm": raw_atk1 / dur_min,
            "agent_app": raw_atk0 / max(1, t0.pieces),
            "opp_app": raw_atk1 / max(1, t1.pieces),
            "agent_net_apm": t0.attack_sent / dur_min,
            "agent_net_app": t0.attack_sent / max(1, t0.pieces),
            "agent_vs": (raw_atk0 + t0.garbage_cleared) / dur_min * (100.0 / 60.0),
            "agent_termination": self.p0.termination,
            "opp_termination": self.p1.termination,
            "agent_telemetry": t0.to_dict(),
            "opp_telemetry": t1.to_dict(),
        }

    def _advance_to_next_decision(self) -> Tuple[Optional[dict], int, dict]:
        """Advance heuristic turns until either a terminal state or a neural/agent turn."""
        while True:
            if self._check_terminal():
                return None, -1, self._episode_info()

            # Pick player with earlier action clock
            if self.p0.next_time <= self.p1.next_time:
                turn = 0
                actor, other = self.p0, self.p1
            else:
                turn = 1
                actor, other = self.p1, self.p0

            t_sec = actor.next_time
            rules = self._effective_rules(t_sec)
            cands = actor.refresh_candidates(rules)
            if not cands:
                # Blocked spawn -> immediate top-out
                continue

            if turn == 1 and self._is_heuristic_opp():
                h_act = self._heuristics[self.opp_kind].select_action(cands, actor.pending_amount())
                actor.apply_action(h_act, other, t_sec * 60.0, rules)
                continue

            self.current_turn = turn
            obs = actor.encode_obs(other, t_sec * 60.0, rules=rules)
            return obs, turn, {}

    def step_turn(self, action_idx: int) -> Tuple[Optional[dict], float, bool, int, dict]:
        """Apply action for whoever currently holds `self.current_turn` (0=agent, 1=neural opp).

        Returns:
            (next_obs, agent_reward_delta, done, next_actor_turn, info)
        Note: `agent_reward_delta` is ONLY finalized for agent steps or terminal events;
        caller accumulates reward for the agent's most recent action when done=True on opp turn!
        """
        if self.done:
            raise RuntimeError("Cannot step a terminated Tetrio1v1Env; call reset() first")

        turn = self.current_turn
        if turn == 0:
            actor, other = self.p0, self.p1
        else:
            actor, other = self.p1, self.p0

        t_sec = actor.next_time
        rules = self._effective_rules(t_sec)
        res = actor.apply_action(action_idx, other, t_sec * 60.0, rules)

        reward_delta = 0.0
        if turn == 0:
            reward_delta += self.attack_shaping * res["attack_sent"] + self.cancel_shaping * res["canceled"]
            if self.surge_shaping != 0.0 or self.burst_shaping != 0.0:
                recs = self.p0.telemetry.step_records
                if recs:
                    surge_now = recs[-1][3]
                    if self.surge_shaping != 0.0 and surge_now > 0:
                        reward_delta += self.surge_shaping * surge_now
                    if self.burst_shaping != 0.0:
                        win4 = sum(r[2] for r in recs[-4:])
                        if win4 >= 8 and recs[-1][2] > 0:
                            reward_delta += self.burst_shaping * min(win4 - 7, 10)

        next_obs, next_turn, info = self._advance_to_next_decision()
        if self.done:
            reward_delta += self._terminal_reward()
            if self.p0.telemetry.step_records:
                info["last_step_rec"] = self.p0.telemetry.step_records[-1]
        elif turn == 0 and self.p0.telemetry.step_records:
            info = {"last_step_rec": self.p0.telemetry.step_records[-1]}
        return next_obs, reward_delta, self.done, next_turn, info
