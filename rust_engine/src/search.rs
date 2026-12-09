//! Zero-allocation Multi-Ply Beam Search (`select_nth_unstable` + 64-bit Zobrist dedup),
//! native Season 2 Solo/1v1 simulators, and `rayon` 12-thread Zero-GIL population evaluator.

use rayon::prelude::*;

use crate::engine::*;
use crate::tables::*;

#[derive(Clone, Copy)]
pub struct BeamNode {
    pub board: Board,
    pub held: u8,
    pub qidx: u8,
    pub b2b: i16,
    pub combo: i16,
    pub root: u16,
    pub inc: f32,
    pub cumr: f32,
    pub score: f32,
    pub hash: u64,
}

impl Default for BeamNode {
    fn default() -> Self {
        Self {
            board: Board::empty(),
            held: 7,
            qidx: 0,
            b2b: 0,
            combo: -1,
            root: 0,
            inc: 0.0,
            cumr: 0.0,
            score: -1e9,
            hash: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct RootMove {
    pub piece: i32,
    pub rot: i32,
    pub x: i32,
    pub y: i32,
    pub hold: i32,
    pub spin: i32,
}

/// Thread-local reusable scratch buffers: ZERO heap allocations per move or match!
pub struct SearchScratch {
    pub bfs: BfsScratch,
    pub cur_beam: Vec<BeamNode>,
    pub exp_pool: Vec<BeamNode>,
    pub order: Vec<usize>,
    pub kept_hashes: Vec<u64>,
    pub roots: [RootMove; 240],
}

impl SearchScratch {
    pub fn new(max_beam_w: usize) -> Self {
        let bw = max_beam_w.max(64);
        let cap_exp = bw * 120 + 256;
        Self {
            bfs: BfsScratch::new(),
            cur_beam: vec![BeamNode::default(); bw],
            exp_pool: vec![BeamNode::default(); cap_exp],
            order: vec![0usize; cap_exp],
            kept_hashes: vec![0u64; bw],
            roots: [RootMove::default(); 240],
        }
    }

    #[inline]
    fn ensure_cap(&mut self, beam_w: usize) {
        if self.cur_beam.len() < beam_w {
            self.cur_beam.resize(beam_w, BeamNode::default());
            self.kept_hashes.resize(beam_w, 0u64);
        }
        let need_exp = beam_w * 120 + 256;
        if self.exp_pool.len() < need_exp {
            self.exp_pool.resize(need_exp, BeamNode::default());
            self.order.resize(need_exp, 0usize);
        }
    }
}

/// Multi-ply (1..=6 ply) Beam Search with `select_nth_unstable` Top-K & 64-bit Zobrist dedup.
/// Uses ONLY legal visible TETR.IO pieces (`cur0` + `held0` + `next_q[..n_q]`).
#[inline]
pub fn beam_search_best_move(
    b0: &Board,
    cur0: usize,
    held0: usize,
    next_q: &[i32],
    b2b0: i32,
    combo0: i32,
    inc0: f32,
    mult: f64,
    can_clutch0: bool,
    weights: &[f32; N_FEATURES],
    depth: usize,
    beam_w: usize,
    step_gamma: f32,
    sc: &mut SearchScratch,
) -> (RootMove, f32) {
    sc.ensure_cap(beam_w);
    let n_q = next_q.len();
    let max_d = depth.min(n_q + 1).max(1);
    let cap_exp = sc.exp_pool.len();
    let max_h0 = b0.top as i32;

    // --- PLY 1: Root expansion ---
    let mut n_root = 0usize;
    let mut n_exp = 0usize;

    for hu in 0..2usize {
        let (p_play, n_held, n_qidx) = if hu == 0 {
            (cur0, held0, 0usize)
        } else {
            if held0 == cur0 {
                continue;
            }
            if held0 == 7 {
                if n_q < 1 {
                    continue;
                }
                (next_q[0] as usize, cur0, 1usize)
            } else {
                (held0, cur0, 0usize)
            }
        };

        let cnt = gen_reachable_piece(b0, p_play, can_clutch0, &mut sc.bfs);
        let has_t = n_held == 2
            || (n_qidx < n_q && next_q[n_qidx] == 2)
            || (n_qidx + 1 < n_q && next_q[n_qidx + 1] == 2);

        for i in 0..cnt {
            if n_root >= 240 || n_exp >= cap_exp {
                break;
            }
            let mc = sc.bfs.cands[i];
            let ev = apply_and_score(
                b0, p_play, mc.rot as usize, mc.x as i32, mc.y as i32, mc.spin,
                b2b0, combo0, inc0, max_h0, mult, has_t, weights,
            );
            sc.roots[n_root] = RootMove {
                piece: p_play as i32,
                rot: mc.rot as i32,
                x: mc.x as i32,
                y: mc.y as i32,
                hold: hu as i32,
                spin: mc.spin as i32,
            };
            if !ev.dead {
                let ninc = (inc0 - ((ev.atk + ev.surge) as f32)).max(0.0);
                let b2b_k = (ev.next_b2b as usize).min(15);
                sc.exp_pool[n_exp] = BeamNode {
                    board: ev.board_after,
                    held: n_held as u8,
                    qidx: n_qidx as u8,
                    b2b: ev.next_b2b as i16,
                    combo: ev.next_combo as i16,
                    root: n_root as u16,
                    inc: ninc,
                    cumr: ev.step_val,
                    score: ev.step_val + ev.board_val,
                    hash: ev.zhash ^ ZOBRIST_HELD[n_held] ^ ZOBRIST_B2B[b2b_k],
                };
                n_exp += 1;
            }
            n_root += 1;
        }
    }

    if n_root == 0 {
        return (
            RootMove { piece: -1, rot: 0, x: 0, y: 0, hold: 0, spin: 0 },
            -1e9,
        );
    }
    if n_exp == 0 {
        return (sc.roots[0], -1e6);
    }
    if max_d == 1 {
        let mut best_i = 0usize;
        let mut best_s = sc.exp_pool[0].score;
        for i in 1..n_exp {
            if sc.exp_pool[i].score > best_s {
                best_s = sc.exp_pool[i].score;
                best_i = i;
            }
        }
        return (sc.roots[sc.exp_pool[best_i].root as usize], best_s);
    }

    // --- PLY 2..=max_d: O(N) `select_nth_unstable` Top-K + Zobrist deduplication ---
    let mut gamma_pow = 1.0f32;
    for _ply in 2..=max_d {
        // Initialize index slice 0..n_exp
        for i in 0..n_exp {
            sc.order[i] = i;
        }
        let exp_ref = &sc.exp_pool;
        let ord = &mut sc.order[..n_exp];

        // Linear-time O(N) partition around top `k_cut = min(3 * beam_w, n_exp)` then sort only top slice!
        let k_cut = (beam_w * 3).min(n_exp);
        if k_cut < n_exp {
            ord.select_nth_unstable_by(k_cut - 1, |&a, &b| {
                exp_ref[b].score.total_cmp(&exp_ref[a].score)
            });
            ord[..k_cut].sort_unstable_by(|&a, &b| exp_ref[b].score.total_cmp(&exp_ref[a].score));
        } else {
            ord.sort_unstable_by(|&a, &b| exp_ref[b].score.total_cmp(&exp_ref[a].score));
        }

        // Deduplicate by 64-bit Zobrist hash into `cur_beam[..n_beam]`
        let mut n_beam = 0usize;
        let mut scan_limit = k_cut;
        let mut sorted_tail = false;
        let mut oi = 0usize;
        while oi < scan_limit && n_beam < beam_w {
            let idx = sc.order[oi];
            oi += 1;
            let h = sc.exp_pool[idx].hash;
            let mut dup = false;
            for kh in 0..n_beam {
                if sc.kept_hashes[kh] == h {
                    dup = true;
                    break;
                }
            }
            if dup {
                // Rare fallback: if top 3*beam_w had massive duplicates, sort remainder once
                if oi == scan_limit && n_beam < beam_w && !sorted_tail && k_cut < n_exp {
                    sorted_tail = true;
                    sc.order[k_cut..n_exp].sort_unstable_by(|&a, &b| {
                        sc.exp_pool[b].score.total_cmp(&sc.exp_pool[a].score)
                    });
                    scan_limit = n_exp;
                }
                continue;
            }
            sc.kept_hashes[n_beam] = h;
            sc.cur_beam[n_beam] = sc.exp_pool[idx];
            n_beam += 1;
        }

        if n_beam == 0 {
            break;
        }

        gamma_pow *= step_gamma;
        n_exp = 0;

        for bi in 0..n_beam {
            let node = sc.cur_beam[bi];
            let qi = node.qidx as usize;
            if qi >= n_q {
                // Carry forward completed 6-ply hold-empty branch cleanly so depth=6 never drops it!
                if n_exp < cap_exp {
                    sc.exp_pool[n_exp] = node;
                    n_exp += 1;
                }
                continue;
            }
            let p_cur = next_q[qi] as usize;
            let h_cur = node.held as usize;
            let mh_b = node.board.top as i32;

            for hu in 0..2usize {
                let (p_play, n_held, n_qidx) = if hu == 0 {
                    (p_cur, h_cur, qi + 1)
                } else {
                    if h_cur == p_cur {
                        continue;
                    }
                    if h_cur == 7 {
                        if qi + 1 >= n_q {
                            continue;
                        }
                        (next_q[qi + 1] as usize, p_cur, qi + 2)
                    } else {
                        (h_cur, p_cur, qi + 1)
                    }
                };

                let cnt = gen_reachable_piece(&node.board, p_play, false, &mut sc.bfs);
                let has_t = n_held == 2
                    || (n_qidx < n_q && next_q[n_qidx] == 2)
                    || (n_qidx + 1 < n_q && next_q[n_qidx + 1] == 2);

                for i in 0..cnt {
                    if n_exp >= cap_exp {
                        break;
                    }
                    let mc = sc.bfs.cands[i];
                    let ev = apply_and_score(
                        &node.board, p_play, mc.rot as usize, mc.x as i32, mc.y as i32, mc.spin,
                        node.b2b as i32, node.combo as i32, node.inc, mh_b, mult, has_t, weights,
                    );
                    if ev.dead {
                        continue;
                    }
                    let new_cumr = node.cumr + gamma_pow * ev.step_val;
                    let tot_sc = new_cumr + gamma_pow * ev.board_val;
                    let ninc = (node.inc - ((ev.atk + ev.surge) as f32)).max(0.0);
                    let b2b_k = (ev.next_b2b as usize).min(15);
                    sc.exp_pool[n_exp] = BeamNode {
                        board: ev.board_after,
                        held: n_held as u8,
                        qidx: n_qidx as u8,
                        b2b: ev.next_b2b as i16,
                        combo: ev.next_combo as i16,
                        root: node.root,
                        inc: ninc,
                        cumr: new_cumr,
                        score: tot_sc,
                        hash: ev.zhash ^ ZOBRIST_HELD[n_held] ^ ZOBRIST_B2B[b2b_k],
                    };
                    n_exp += 1;
                }
            }
        }

        if n_exp == 0 {
            return (sc.roots[sc.cur_beam[0].root as usize], -1e5);
        }
    }

    let mut best_i = 0usize;
    let mut best_s = sc.exp_pool[0].score;
    for i in 1..n_exp {
        if sc.exp_pool[i].score > best_s {
            best_s = sc.exp_pool[i].score;
            best_i = i;
        }
    }
    (sc.roots[sc.exp_pool[best_i].root as usize], best_s)
}

#[inline(always)]
fn fill_bag_pm(bag_buf: &mut [i32; 7], mut s: i64) -> i64 {
    let mut arr = [0i32, 1, 2, 3, 4, 5, 6];
    for i in (1..7).rev() {
        s = (s * 16807i64) % 2147483647i64;
        let j = (s % ((i + 1) as i64)) as usize;
        arr.swap(i, j);
    }
    *bag_buf = arr;
    s
}

#[inline]
fn build_piece_stream(seed: i64, n_stream: usize) -> (Vec<i32>, i64) {
    let mut stream = vec![0i32; n_stream];
    let mut bag_tmp = [0i32; 7];
    let mut rs = (seed.wrapping_mul(1103515245).wrapping_add(12345)) & 0x7FFFFFFF;
    if rs <= 0 {
        rs = 42;
    }
    for b in 0..(n_stream / 7) {
        rs = fill_bag_pm(&mut bag_tmp, rs);
        for k in 0..7 {
            stream[b * 7 + k] = bag_tmp[k];
        }
    }
    (stream, rs)
}

#[inline(always)]
fn count_total_holes(b: &Board) -> i32 {
    let mut h = 0i32;
    for c in 0..10 {
        let col = b.cols[c];
        if col != 0 {
            let ch = 64 - col.leading_zeros();
            let h_bits = ((1u64 << ch) - 1) & !col;
            h += h_bits.count_ones() as i32;
        }
    }
    h
}

/// Solo Season 2 Attack Efficiency Sprint -> [raw_app, max_b2b, tsp_pct, mini_pct, quad_pct, mean_holes, pieces].
pub fn play_solo_sprint(
    weights: &[f32; N_FEATURES],
    seed: i64,
    depth: usize,
    beam_w: usize,
    step_gamma: f32,
    max_pieces: usize,
    sc: &mut SearchScratch,
) -> [f64; 7] {
    let (stream, _) = build_piece_stream(seed, max_pieces + 35);
    let mut board = Board::empty();
    let mut cur = stream[0] as usize;
    let mut s_idx = 1usize;
    let mut held = 7usize;
    let mut b2b = 0i32;
    let mut combo = -1i32;
    let mut last_clear = false;

    let mut raw_atk_tot = 0i32;
    let mut max_b2b = 0i32;
    let mut tspins = 0i32;
    let mut minis = 0i32;
    let mut quads = 0i32;
    let mut clears_n = 0i32;
    let mut holes_sum = 0.0f64;
    let mut pieces = 0usize;

    for _ in 0..max_pieces {
        let nq = &stream[s_idx..s_idx + 5];
        let (mv, _) = beam_search_best_move(
            &board, cur, held, nq, b2b, combo, 0.0, 1.0, last_clear,
            weights, depth, beam_w, step_gamma, sc,
        );
        if mv.piece < 0 {
            break;
        }
        if mv.hold == 1 {
            if held == 7 {
                s_idx += 1;
            }
            held = cur;
        }
        let ev = apply_and_score(
            &board, mv.piece as usize, mv.rot as usize, mv.x, mv.y, mv.spin as u8,
            b2b, combo, 0.0, board.top as i32, 1.0, false, weights,
        );
        if ev.dead {
            break;
        }
        board = ev.board_after;
        b2b = ev.next_b2b;
        combo = ev.next_combo;
        last_clear = ev.lines > 0;
        raw_atk_tot += ev.atk + ev.surge;
        if b2b > max_b2b {
            max_b2b = b2b;
        }
        if ev.lines > 0 {
            clears_n += 1;
            if mv.spin == 2 {
                tspins += 1;
            } else if mv.spin == 1 {
                minis += 1;
            } else if ev.lines >= 4 {
                quads += 1;
            }
        }
        holes_sum += count_total_holes(&board) as f64;
        pieces += 1;
        cur = stream[s_idx] as usize;
        s_idx += 1;
    }

    let dp = pieces.max(1) as f64;
    let dc = clears_n.max(1) as f64;
    [
        (raw_atk_tot as f64) / dp,
        max_b2b as f64,
        100.0 * (tspins as f64) / dc,
        100.0 * (minis as f64) / dc,
        100.0 * (quads as f64) / dc,
        holes_sum / dp,
        pieces as f64,
    ]
}

/// Full native Season 2 1v1 Battle -> (win0, app0, vs0, max_b2b0, tsp0, mini0, quad0, holes0, pieces0).
pub fn play_1v1_match(
    w0: &[f32; N_FEATURES],
    w1: &[f32; N_FEATURES],
    seed: i64,
    d0: usize,
    bw0: usize,
    d1: usize,
    bw1: usize,
    step_gamma: f32,
    pps0: f64,
    pps1: f64,
    max_pieces: usize,
    sc: &mut SearchScratch,
) -> [f64; 9] {
    let (stream, rs) = build_piece_stream(seed, max_pieces + 35);
    let mut boards = [Board::empty(), Board::empty()];
    let mut cur = [stream[0] as usize, stream[0] as usize];
    let mut s_idx = [1usize, 1usize];
    let mut held = [7usize, 7usize];
    let mut b2b = [0i32, 0i32];
    let mut combo = [-1i32, -1i32];
    let mut last_clr = [false, false];
    let mut nxt_t = [0.0f64, 0.001f64];
    let pps = [pps0, pps1];
    let mut pcs = [0usize, 0usize];
    let mut dead = [false, false];

    let mut pend_amt = [[0i32; 64]; 2];
    let mut pend_rf = [[0.0f64; 64]; 2];
    let mut pend_head = [0usize, 0usize];
    let mut pend_tail = [0usize, 0usize];
    let mut g_rng = [rs ^ 0x5A5A5Ai64, rs ^ 0xA5A5A5i64];
    let mut g_col = [(g_rng[0] % 10).abs() as usize, (g_rng[1] % 10).abs() as usize];

    let mut raw_atk0 = 0i32;
    let mut gb_clr0 = 0i32;
    let mut max_b2b0 = 0i32;
    let mut tsp0 = 0i32;
    let mut mini0 = 0i32;
    let mut quad0 = 0i32;
    let mut clrs0 = 0i32;
    let mut holes_sum0 = 0.0f64;

    while !dead[0] && !dead[1] && pcs[0] < max_pieces && pcs[1] < max_pieces {
        let p = if nxt_t[0] <= nxt_t[1] { 0usize } else { 1usize };
        let o = 1 - p;
        let t_sec = nxt_t[p];
        let cur_f = t_sec * 60.0;
        let mult = if t_sec > 60.0 { 1.0 + (t_sec - 60.0) * 0.02 } else { 1.0 };

        let mut inc_p = 0i32;
        for qi in pend_head[p]..pend_tail[p] {
            inc_p += pend_amt[p][qi & 63];
        }

        let si = s_idx[p];
        let nq = &stream[si..si + 5];
        let (mv, _) = if p == 0 {
            beam_search_best_move(
                &boards[0], cur[0], held[0], nq, b2b[0], combo[0], inc_p as f32, mult, last_clr[0],
                w0, d0, bw0, step_gamma, sc,
            )
        } else {
            beam_search_best_move(
                &boards[1], cur[1], held[1], nq, b2b[1], combo[1], inc_p as f32, mult, last_clr[1],
                w1, d1, bw1, step_gamma, sc,
            )
        };

        if mv.piece < 0 {
            dead[p] = true;
            break;
        }
        if mv.hold == 1 {
            let old = cur[p];
            if held[p] == 7 {
                cur[p] = stream[s_idx[p]] as usize;
                s_idx[p] += 1;
            } else {
                cur[p] = held[p];
            }
            held[p] = old;
        }

        let wp = if p == 0 { w0 } else { w1 };
        let ev = apply_and_score(
            &boards[p], mv.piece as usize, mv.rot as usize, mv.x, mv.y, mv.spin as u8,
            b2b[p], combo[p], inc_p as f32, boards[p].top as i32, mult, false, wp,
        );
        boards[p] = ev.board_after;
        b2b[p] = ev.next_b2b;
        combo[p] = ev.next_combo;
        last_clr[p] = ev.lines > 0;
        pcs[p] += 1;

        let total_out = ev.atk + ev.surge;
        if p == 0 {
            raw_atk0 += total_out;
            gb_clr0 += ev.gb_cleared;
            if ev.next_b2b > max_b2b0 {
                max_b2b0 = ev.next_b2b;
            }
            if ev.lines > 0 {
                clrs0 += 1;
                if mv.spin == 2 {
                    tsp0 += 1;
                } else if mv.spin == 1 {
                    mini0 += 1;
                } else if ev.lines >= 4 {
                    quad0 += 1;
                }
            }
            holes_sum0 += count_total_holes(&boards[0]) as f64;
        }

        // Cancel & send garbage
        let mut rem_atk = total_out;
        while rem_atk > 0 && pend_head[p] < pend_tail[p] {
            let slot = pend_head[p] & 63;
            let take = rem_atk.min(pend_amt[p][slot]);
            rem_atk -= take;
            pend_amt[p][slot] -= take;
            if pend_amt[p][slot] <= 0 {
                pend_head[p] += 1;
                g_rng[p] = (g_rng[p] * 16807i64) % 2147483647i64;
                g_col[p] = (g_rng[p] % 10).abs() as usize;
            }
        }
        if rem_atk > 0 && (pend_tail[o] - pend_head[o]) < 60 {
            let slot = pend_tail[o] & 63;
            pend_amt[o][slot] = rem_atk;
            pend_rf[o][slot] = cur_f + 25.0;
            pend_tail[o] += 1;
        }

        // Combo blocking & garbage tanking (cap = 8)
        if ev.lines == 0 && total_out == 0 {
            let mut tanked = 0i32;
            while tanked < 8 && pend_head[p] < pend_tail[p] {
                let slot = pend_head[p] & 63;
                if pend_rf[p][slot] > cur_f + 1e-6 {
                    break;
                }
                let take = (8 - tanked).min(pend_amt[p][slot]);
                if !boards[p].push_garbage(take as usize, g_col[p]) {
                    dead[p] = true;
                    break;
                }
                tanked += take;
                pend_amt[p][slot] -= take;
                if pend_amt[p][slot] <= 0 {
                    pend_head[p] += 1;
                    g_rng[p] = (g_rng[p] * 16807i64) % 2147483647i64;
                    g_col[p] = (g_rng[p] % 10).abs() as usize;
                }
            }
        }

        if ev.dead {
            dead[p] = true;
            break;
        }

        cur[p] = stream[s_idx[p]] as usize;
        s_idx[p] += 1;
        nxt_t[p] += 1.0 / pps[p];
    }

    let win0 = if dead[0] && !dead[1] {
        0.0
    } else if dead[1] && !dead[0] {
        1.0
    } else {
        0.5
    };
    let dur_s = nxt_t[0].max(nxt_t[1]).max(0.05);
    let dp0 = pcs[0].max(1) as f64;
    let dc0 = clrs0.max(1) as f64;
    let app0 = (raw_atk0 as f64) / dp0;
    let vs0 = ((raw_atk0 + gb_clr0) as f64) / dur_s * 100.0;
    [
        win0,
        app0,
        vs0,
        max_b2b0 as f64,
        100.0 * (tsp0 as f64) / dc0,
        100.0 * (mini0 as f64) / dc0,
        100.0 * (quad0 as f64) / dc0,
        holes_sum0 / dp0,
        pcs[0] as f64,
    ]
}

/// 12-thread Rayon Zero-GIL parallel CEM generation evaluator!
pub fn eval_population_rayon(
    pop_w: &[[f32; N_FEATURES]],
    champ_w: &[[f32; N_FEATURES]],
    match_seeds: &[i64],
    solo_seeds: &[i64],
    depth: usize,
    beam_w: usize,
    champ_depth: usize,
    champ_bw: usize,
    step_gamma: f32,
    max_pieces_1v1: usize,
    max_pieces_solo: usize,
    out: &mut [[f64; 10]],
) {
    let n_c = champ_w.len().max(1);
    let n_m = match_seeds.len();
    let n_s = solo_seeds.len();
    let max_bw = beam_w.max(champ_bw).max(64);

    out.par_iter_mut()
        .enumerate()
        .for_each_init(
            || SearchScratch::new(max_bw),
            |sc, (i, row_out)| {
                let wi = &pop_w[i];
                let mut wr_s = 0.0;
                let mut app1_s = 0.0;
                let mut vs1_s = 0.0;
                let mut b2b_s = 0.0;
                let mut tsp_s = 0.0;
                let mut mini_s = 0.0;
                let mut quad_s = 0.0;
                let mut hol_s = 0.0;

                for (m, &seed) in match_seeds.iter().enumerate() {
                    let cw = &champ_w[m % n_c];
                    let opp_pps = 3.5 + 0.15 * ((m % 3) as f64);
                    let r = play_1v1_match(
                        wi, cw, seed, depth, beam_w, champ_depth, champ_bw,
                        step_gamma, 3.5, opp_pps, max_pieces_1v1, sc,
                    );
                    wr_s += r[0];
                    app1_s += r[1];
                    vs1_s += r[2];
                    b2b_s += r[3];
                    tsp_s += r[4];
                    mini_s += r[5];
                    quad_s += r[6];
                    hol_s += r[7];
                }

                let mut app_solo_s = 0.0;
                for &seed in solo_seeds.iter() {
                    let sr = play_solo_sprint(wi, seed, depth, beam_w, step_gamma, max_pieces_solo, sc);
                    app_solo_s += sr[0];
                    b2b_s += sr[1];
                    tsp_s += sr[2];
                    mini_s += sr[3];
                    quad_s += sr[4];
                    hol_s += sr[5];
                }

                let wr_1v1 = if n_m > 0 { wr_s / (n_m as f64) } else { 0.0 };
                let app_1v1 = if n_m > 0 { app1_s / (n_m as f64) } else { 0.0 };
                let vs_1v1 = if n_m > 0 { vs1_s / (n_m as f64) } else { 0.0 };
                let app_solo = if n_s > 0 { app_solo_s / (n_s as f64) } else { 0.0 };
                let denom_tot = (n_m + n_s).max(1) as f64;
                let mb2b = b2b_s / denom_tot;
                let mtsp = tsp_s / denom_tot;
                let mmini = mini_s / denom_tot;
                let mquad = quad_s / denom_tot;
                let mhol = hol_s / denom_tot;

                // Identical Season 2 Monster Fitness to train_numba_alien.py!
                let fit = 45.0 * wr_1v1 + 75.0 * app_1v1 + 55.0 * app_solo + 0.12 * vs_1v1;
                *row_out = [fit, wr_1v1, app_1v1, app_solo, vs_1v1, mb2b, mtsp, mmini, mquad, mhol];
            },
        );
}
