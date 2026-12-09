//! Level-2 Native Rust TETR.IO Season 2 Bitboard Engine (`[u16; 40]` rows + `[u64; 10]` column bitboards).
//!
//! Uses hardware `leading_zeros()`, `trailing_zeros()`, and `count_ones()` (`LZCNT`/`TZCNT`/`POPCNT`)
//! compiled with `-C target-cpu=native -C opt-level=3 -C lto=thin`.
//! Matches `engine/damage.py`, `rl_env/fast_board.py`, and `rl_algo/numba_search.py` bit-for-bit.

use crate::tables::*;

pub const FULL_ROW: u16 = 0x3FF;
pub const N_FEATURES: usize = 32;

/// Synchronized row + column bitboard for ultra-fast collision, clear, and 1-clock column features.
#[derive(Clone, Copy)]
pub struct Board {
    pub rows: [u16; 40],
    pub gb: [u16; 40],
    pub cols: [u64; 10],
    pub top: usize,
}

impl Board {
    #[inline(always)]
    pub fn empty() -> Self {
        Self {
            rows: [0u16; 40],
            gb: [0u16; 40],
            cols: [0u64; 10],
            top: 0,
        }
    }

    #[inline]
    pub fn from_rows_gb(rows_in: &[u16; 40], gb_in: &[u16; 40]) -> Self {
        let mut b = Self {
            rows: *rows_in,
            gb: *gb_in,
            cols: [0u64; 10],
            top: 0,
        };
        b.rebuild_cols_and_top();
        b
    }

    #[inline(always)]
    pub fn rebuild_cols_and_top(&mut self) {
        let mut top = 0usize;
        for ry in (0..40).rev() {
            if self.rows[ry] != 0 {
                top = ry + 1;
                break;
            }
        }
        self.top = top;
        let mut cols = [0u64; 10];
        for ry in 0..top {
            let mut m = self.rows[ry] as u32;
            let bit = 1u64 << ry;
            while m != 0 {
                let c = m.trailing_zeros() as usize;
                cols[c] |= bit;
                m &= m - 1;
            }
        }
        self.cols = cols;
    }

    #[inline(always)]
    pub fn push_garbage(&mut self, amt: usize, hole_x: usize) -> bool {
        if amt == 0 {
            return true;
        }
        if amt >= 40 {
            return false;
        }
        for ry in (40 - amt)..40 {
            if self.rows[ry] != 0 {
                return false;
            }
        }
        for ry in (amt..40).rev() {
            self.rows[ry] = self.rows[ry - amt];
            self.gb[ry] = self.gb[ry - amt];
        }
        let gmask = FULL_ROW ^ (1u16 << hole_x);
        for ry in 0..amt {
            self.rows[ry] = gmask;
            self.gb[ry] = gmask;
        }
        // Update column bitboards in O(10) bit shifts!
        let low_mask = (1u64 << amt) - 1;
        for c in 0..10 {
            let shifted = (self.cols[c] << amt) & ((1u64 << 40) - 1);
            self.cols[c] = if c == hole_x { shifted } else { shifted | low_mask };
        }
        self.top = (self.top + amt).min(40);
        true
    }
}

#[inline(always)]
pub fn is_valid(rows: &[u16; 40], p: usize, r: usize, x: i32, y: i32) -> bool {
    let mx = MIN_X[p][r];
    if x < mx || x > MAX_X[p][r] || y < MIN_Y[p][r] || y > MAX_Y[p][r] {
        return false;
    }
    let xi = (x - mx) as usize;
    let n = RM_LEN[p][r][xi];
    for k in 0..n {
        let ry = (y + RM_DY[p][r][xi][k]) as usize;
        if (rows[ry] & RM_BITS[p][r][xi][k]) != 0 {
            return false;
        }
    }
    true
}

#[inline(always)]
pub fn check_spin(rows: &[u16; 40], p: usize, x: i32, y: i32, rot: usize, last_rot: bool, kick4: u8) -> u8 {
    if !last_rot {
        return 0;
    }
    if p == 2 {
        // PieceType.T 3-corner rule
        let cx = x + 1;
        let cy = y + 1;
        let tl = if cx - 1 < 0 || cy + 1 < 0 || (cy + 1 < 40 && (rows[(cy + 1) as usize] & (1u16 << (cx - 1))) != 0) { 1 } else { 0 };
        let tr = if cx + 1 >= 10 || cy + 1 < 0 || (cy + 1 < 40 && (rows[(cy + 1) as usize] & (1u16 << (cx + 1))) != 0) { 1 } else { 0 };
        let bl = if cx - 1 < 0 || cy - 1 < 0 || (cy - 1 < 40 && (rows[(cy - 1) as usize] & (1u16 << (cx - 1))) != 0) { 1 } else { 0 };
        let br = if cx + 1 >= 10 || cy - 1 < 0 || (cy - 1 < 40 && (rows[(cy - 1) as usize] & (1u16 << (cx + 1))) != 0) { 1 } else { 0 };
        if tl + tr + bl + br >= 3 {
            let front = match rot {
                0 => tl + tr,
                1 => tr + br,
                2 => bl + br,
                _ => tl + bl,
            };
            return if front == 2 || kick4 == 1 { 2 } else { 1 };
        }
    }
    // All-Mini+ immobile rule
    if !is_valid(rows, p, rot, x - 1, y)
        && !is_valid(rows, p, rot, x + 1, y)
        && !is_valid(rows, p, rot, x, y + 1)
        && !is_valid(rows, p, rot, x, y - 1)
    {
        return 1;
    }
    0
}

/// Exact TETR.IO Season 2 Tetra League combat formula -> (attack, surge, next_b2b, next_combo).
#[inline(always)]
pub fn calc_combat(
    lines: i32,
    spin_code: u8,
    current_b2b: i32,
    current_combo: i32,
    is_pc: bool,
    gb_cleared: i32,
    mult: f64,
) -> (i32, i32, i32, i32) {
    if lines <= 0 {
        return (0, 0, current_b2b, -1);
    }
    let mut addition = if lines >= 4 || spin_code > 0 { 1 } else { 0 };
    if is_pc && addition < 1 {
        addition = 1;
    }
    let next_b2b = if addition > 0 { current_b2b + addition } else { 0 };
    let next_combo = current_combo + 1;

    let mut dmg: f64 = if spin_code == 2 {
        match lines {
            1 => 2.0,
            2 => 4.0,
            3 => 6.0,
            4 => 10.0,
            _ => 12.0 + (lines - 5) as f64,
        }
    } else {
        match lines {
            1 => 0.0,
            2 => 1.0,
            3 => 2.0,
            4 => 4.0,
            _ => 5.0 + (lines - 5) as f64,
        }
    };

    if next_b2b > 1 {
        dmg += 1.0;
    }
    if next_combo > 0 {
        dmg *= 1.0 + 0.25 * (next_combo as f64);
        if next_combo >= 2 {
            let c_floor = (1.25 * (next_combo as f64)).ln_1p();
            if c_floor > dmg {
                dmg = c_floor;
            }
        }
    }

    let mut atk = (dmg * mult + 1e-9).floor() as i32;
    if gb_cleared > 0 && (lines >= 4 || spin_code > 0) {
        atk += 1;
    }
    if is_pc {
        atk += (5.0 * mult).floor() as i32;
    }

    let surge = if next_b2b == 0 && current_b2b > 4 {
        (((current_b2b - 4 + 3) as f64) * mult).floor() as i32
    } else {
        0
    };

    (atk, surge, next_b2b, next_combo)
}

#[derive(Clone, Copy, Default)]
pub struct MoveCand {
    pub rot: u8,
    pub x: i8,
    pub y: i8,
    pub spin: u8,
}

/// Zero-allocation BFS buffers reused across all moves on a worker thread.
pub struct BfsScratch {
    pub visited: [u8; 11264],
    pub rest_seen: [u8; 8448],
    pub q_x: [i8; 4096],
    pub q_y: [i8; 4096],
    pub q_rot: [u8; 4096],
    pub q_lrot: [u8; 4096],
    pub q_k4: [u8; 4096],
    pub cands: [MoveCand; 160],
    pub visit_stamp: u8,
    pub rest_stamp: u8,
}

impl BfsScratch {
    pub fn new() -> Self {
        Self {
            visited: [0u8; 11264],
            rest_seen: [0u8; 8448],
            q_x: [0i8; 4096],
            q_y: [0i8; 4096],
            q_rot: [0u8; 4096],
            q_lrot: [0u8; 4096],
            q_k4: [0u8; 4096],
            cands: [MoveCand::default(); 160],
            visit_stamp: 0,
            rest_stamp: 0,
        }
    }

    /// Generation-stamped O(1) reset (avoids 18KB memset on 254 out of 255 calls!).
    #[inline(always)]
    fn next_stamps(&mut self) -> (u8, u8) {
        self.visit_stamp = self.visit_stamp.wrapping_add(1);
        if self.visit_stamp == 0 {
            self.visited.fill(0);
            self.visit_stamp = 1;
        }
        self.rest_stamp = self.rest_stamp.wrapping_add(1);
        if self.rest_stamp == 0 {
            self.rest_seen.fill(0);
            self.rest_stamp = 1;
        }
        (self.visit_stamp, self.rest_stamp)
    }
}

/// Generate all legal resting placements for `piece` into `sc.cands[..cnt]`. Zero heap allocs!
#[inline]
pub fn gen_reachable_piece(
    board: &Board,
    piece: usize,
    can_clutch: bool,
    sc: &mut BfsScratch,
) -> usize {
    if piece >= 7 {
        return 0;
    }
    let rows = &board.rows;
    let sx = SPAWN[piece][0];
    let mut sy = SPAWN[piece][1];
    if can_clutch {
        while !is_valid(rows, piece, 0, sx, sy) && sy < 36 {
            sy += 1;
        }
    }
    if !is_valid(rows, piece, 0, sx, sy) {
        return 0;
    }
    let fast_sy = (board.top as i32) + 4;
    if sy > fast_sy {
        sy = fast_sy;
    }

    let (vst, rst) = sc.next_stamps();
    let skey = ((((sy + 2) * 16 + (sx + 2)) << 4)) as usize;
    sc.visited[skey] = vst;
    sc.q_x[0] = sx as i8;
    sc.q_y[0] = sy as i8;
    sc.q_rot[0] = 0;
    sc.q_lrot[0] = 0;
    sc.q_k4[0] = 0;
    let mut head = 0usize;
    let mut tail = 1usize;
    let mut cnt = 0usize;

    while head < tail {
        let x = sc.q_x[head] as i32;
        let y = sc.q_y[head] as i32;
        let rot = sc.q_rot[head] as usize;
        let lrot = sc.q_lrot[head];
        let k4 = sc.q_k4[head];
        head += 1;

        let mx = MIN_X[piece][rot];
        let maxx = MAX_X[piece][rot];
        let my = MIN_Y[piece][rot];

        // Check drop (y - 1)
        let mut can_drop = false;
        if y - 1 >= my {
            let xi = (x - mx) as usize;
            let n = RM_LEN[piece][rot][xi];
            let mut ok = true;
            for k in 0..n {
                let ry = (y - 1 + RM_DY[piece][rot][xi][k]) as usize;
                if (rows[ry] & RM_BITS[piece][rot][xi][k]) != 0 {
                    ok = false;
                    break;
                }
            }
            can_drop = ok;
        }

        if !can_drop {
            let spin = check_spin(rows, piece, x, y, rot, lrot == 1, k4);
            let r_eff = if piece == 1 && spin == 0 { 0 } else { rot };
            let rkey = (((y + 2) * 16 + (x + 2)) as usize) * 12 + r_eff * 3 + (spin as usize);
            if sc.rest_seen[rkey] != rst {
                sc.rest_seen[rkey] = rst;
                if cnt < 160 {
                    sc.cands[cnt] = MoveCand {
                        rot: rot as u8,
                        x: x as i8,
                        y: y as i8,
                        spin,
                    };
                    cnt += 1;
                }
            }
        } else {
            let ny = y - 1;
            let nkey = ((((ny + 2) * 16 + (x + 2)) << 4) | ((rot as i32) << 2)) as usize;
            if sc.visited[nkey] != vst {
                sc.visited[nkey] = vst;
                sc.q_x[tail] = x as i8;
                sc.q_y[tail] = ny as i8;
                sc.q_rot[tail] = rot as u8;
                sc.q_lrot[tail] = 0;
                sc.q_k4[tail] = 0;
                tail += 1;
            }
        }

        // Left
        let lx = x - 1;
        if lx >= mx {
            let xi = (lx - mx) as usize;
            let n = RM_LEN[piece][rot][xi];
            let mut ok = true;
            for k in 0..n {
                let ry = (y + RM_DY[piece][rot][xi][k]) as usize;
                if (rows[ry] & RM_BITS[piece][rot][xi][k]) != 0 {
                    ok = false;
                    break;
                }
            }
            if ok {
                let nkey = ((((y + 2) * 16 + (lx + 2)) << 4) | ((rot as i32) << 2)) as usize;
                if sc.visited[nkey] != vst {
                    sc.visited[nkey] = vst;
                    sc.q_x[tail] = lx as i8;
                    sc.q_y[tail] = y as i8;
                    sc.q_rot[tail] = rot as u8;
                    sc.q_lrot[tail] = 0;
                    sc.q_k4[tail] = 0;
                    tail += 1;
                }
            }
        }

        // Right
        let rx = x + 1;
        if rx <= maxx {
            let xi = (rx - mx) as usize;
            let n = RM_LEN[piece][rot][xi];
            let mut ok = true;
            for k in 0..n {
                let ry = (y + RM_DY[piece][rot][xi][k]) as usize;
                if (rows[ry] & RM_BITS[piece][rot][xi][k]) != 0 {
                    ok = false;
                    break;
                }
            }
            if ok {
                let nkey = ((((y + 2) * 16 + (rx + 2)) << 4) | ((rot as i32) << 2)) as usize;
                if sc.visited[nkey] != vst {
                    sc.visited[nkey] = vst;
                    sc.q_x[tail] = rx as i8;
                    sc.q_y[tail] = y as i8;
                    sc.q_rot[tail] = rot as u8;
                    sc.q_lrot[tail] = 0;
                    sc.q_k4[tail] = 0;
                    tail += 1;
                }
            }
        }

        // Rotations (CW, CCW, 180)
        if piece != 1 {
            for &diff in &[1usize, 3usize, 2usize] {
                let nr = (rot + diff) & 3;
                let nmx = MIN_X[piece][nr];
                let nmaxx = MAX_X[piece][nr];
                let nmy = MIN_Y[piece][nr];
                let nmaxy = MAX_Y[piece][nr];
                let nk = KICK_LEN[piece][rot][nr];
                for ki in 0..nk {
                    let nx = x + KICK_X[piece][rot][nr][ki];
                    let ny = y + KICK_Y[piece][rot][nr][ki];
                    if nx >= nmx && nx <= nmaxx && ny >= nmy && ny <= nmaxy {
                        let xi = (nx - nmx) as usize;
                        let n = RM_LEN[piece][nr][xi];
                        let mut ok = true;
                        for k in 0..n {
                            let ry = (ny + RM_DY[piece][nr][xi][k]) as usize;
                            if (rows[ry] & RM_BITS[piece][nr][xi][k]) != 0 {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let nk4: u8 = if ki == 4 { 1 } else { 0 };
                            let nkey = ((((ny + 2) * 16 + (nx + 2)) << 4) | ((nr as i32) << 2) | 2 | (nk4 as i32)) as usize;
                            if sc.visited[nkey] != vst {
                                sc.visited[nkey] = vst;
                                sc.q_x[tail] = nx as i8;
                                sc.q_y[tail] = ny as i8;
                                sc.q_rot[tail] = nr as u8;
                                sc.q_lrot[tail] = 1;
                                sc.q_k4[tail] = nk4;
                                tail += 1;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    cnt
}

pub struct EvalOut {
    pub board_after: Board,
    pub board_val: f32,
    pub step_val: f32,
    pub zhash: u64,
    pub atk: i32,
    pub surge: i32,
    pub next_b2b: i32,
    pub next_combo: i32,
    pub lines: i32,
    pub gb_cleared: i32,
    pub dead: bool,
}

/// Extract exact 32-feature vector (identical to `rl_algo/numba_search.py`!) using hardware bitboard ops.
#[inline(always)]
pub fn extract_32_features(
    b: &Board,
    atk: i32,
    surge: i32,
    next_b2b: i32,
    next_combo: i32,
    lines: i32,
    gb_cleared: i32,
    is_pc: bool,
    spin_code: u8,
    b2b_before: i32,
    inc_before: f32,
    max_h_before: i32,
    has_t_soon: bool,
) -> ([f32; N_FEATURES], u64) {
    let top = b.top;
    let rows = &b.rows;
    let cols = &b.cols;
    let gb = &b.gb;

    let mut col_h = [0i32; 10];
    let mut closed_holes = 0i32;
    let mut open_overhangs = 0i32;
    let mut covered = 0i32;
    let mut col_trans = 0i32;
    let mut row_trans = 0i32;
    let mut tspin_slots = 0i32;
    let mut tst_overhangs = 0i32;
    let mut zhash = 0u64;

    if top > 0 {
        // 1. Hardware 1-clock column bitboard sweep ([u64; 10] -> LZCNT, TZCNT, POPCNT!)
        let scan_hi = if top - 1 < 18 { top - 1 } else { 18 };
        let tst_mask: u64 = if scan_hi > 2 {
            ((1u64 << scan_hi) - 1) & !0x3u64
        } else {
            0u64
        };

        for c in 0..10 {
            let col = cols[c];
            let ch = (64 - col.leading_zeros()) as i32;
            col_h[c] = ch;
            // Vertical column transitions (floor bit -1 = 1, sky above top = 0)
            let shifted = (col << 1) | 1u64;
            col_trans += (col ^ shifted).count_ones() as i32;

            if ch > 0 {
                let h_bits = ((1u64 << ch) - 1) & !col;
                if h_bits != 0 {
                    let empty_l = if c > 0 { !cols[c - 1] } else { 0u64 };
                    let empty_r = if c < 9 { !cols[c + 1] } else { 0u64 };
                    let open_h = h_bits & (empty_l | empty_r);
                    let closed_h = h_bits & !open_h;
                    open_overhangs += open_h.count_ones() as i32;
                    closed_holes += closed_h.count_ones() as i32;

                    // Covered cells strictly above lowest hole in column c
                    let low_hole = h_bits.trailing_zeros();
                    covered += (col >> low_hole).count_ones() as i32;

                    // 2-high stacked overhang cavities in ry in 2..scan_hi
                    if tst_mask != 0 {
                        let hm2 = h_bits & (h_bits << 1) & tst_mask;
                        if hm2 != 0 {
                            let e2_l = if c > 0 { empty_l & (empty_l << 1) } else { 0u64 };
                            let e2_r = if c < 9 { empty_r & (empty_r << 1) } else { 0u64 };
                            tst_overhangs += (hm2 & (e2_l | e2_r)).count_ones() as i32;
                        }
                    }
                }
            }
        }

        // 2. Row sweep: horizontal row transitions + Zobrist hash + exact T-Spin Double pockets
        let z_hi = top.min(24);
        for ry in 0..top {
            let rm = rows[ry];
            if ry < z_hi {
                zhash ^= ZOBRIST_ROW[ry][rm as usize];
            }
            let padded = ((rm as u32) << 1) | 1u32 | 2048u32;
            row_trans += ((padded ^ (padded >> 1)) & 0x7FF).count_ones() as i32;
        }

        for ry in 1..scan_hi {
            let r_bot = rows[ry - 1];
            let notch_bot = (!r_bot) & (r_bot >> 1) & (r_bot << 1) & 0x1FE;
            if notch_bot != 0 {
                let r_mid = rows[ry];
                let r_top = rows[ry + 1];
                let empty_mid3 = (!r_mid) & ((!r_mid) >> 1) & ((!r_mid) << 1) & 0x1FE;
                let overhang_top = (!r_top) & ((r_top >> 1) ^ (r_top << 1)) & 0x1FE;
                let mut sm = (notch_bot & empty_mid3 & overhang_top) as u32;
                while sm != 0 {
                    let c = sm.trailing_zeros() as usize;
                    if col_h[c] <= (ry as i32) {
                        tspin_slots += 1;
                    }
                    sm &= sm - 1;
                }
            }
        }
    }

    let max_h = top as f32;
    let dh = if max_h > 10.0 { max_h - 10.0 } else { 0.0 };
    let danger_h_sq = (dh * dh) / 25.0;
    let mut sum_h = 0i32;
    for c in 0..10 {
        sum_h += col_h[c];
    }
    let mean_h = (sum_h as f32) * 0.1;

    let mut bump = 0i32;
    let mut bump_sq = 0i32;
    for c in 0..9 {
        let ad = (col_h[c] - col_h[c + 1]).abs();
        bump += ad;
        bump_sq += ad * ad;
    }

    let mut best_well = 0i32;
    let mut extra_wells = 0i32;
    for c in 0..10 {
        let lh = if c > 0 { col_h[c - 1] } else { 24 };
        let rh = if c < 9 { col_h[c + 1] } else { 24 };
        let side = if lh < rh { lh } else { rh };
        if side > col_h[c] {
            let wd = side - col_h[c];
            if wd > best_well {
                if best_well > 0 {
                    extra_wells += (best_well * (best_well + 1)) >> 1;
                }
                best_well = wd;
            } else {
                extra_wells += (wd * (wd + 1)) >> 1;
            }
        }
    }
    let clean_well = best_well.min(8);
    if best_well > 8 {
        let ov = best_well - 8;
        extra_wells += (ov * (ov + 1)) >> 1;
    }

    // Garbage access via 1-clock column bitboard!
    let mut gb_rows = 0i32;
    let mut top_gb_y: i32 = -1;
    for ry in 0..top {
        if gb[ry] != 0 {
            gb_rows += 1;
            top_gb_y = ry as i32;
        }
    }
    let mut gb_blocking = 0i32;
    let mut gb_hole_open = 0.0f32;
    if top_gb_y >= 0 {
        let mut ghm = ((!gb[top_gb_y as usize]) & FULL_ROW) as u32;
        if ghm != 0 {
            let shift = (top_gb_y + 1) as u32;
            while ghm != 0 {
                let c = ghm.trailing_zeros() as usize;
                gb_blocking += (cols[c] >> shift).count_ones() as i32;
                ghm &= ghm - 1;
            }
            if gb_blocking == 0 {
                gb_hole_open = 1.0;
            }
        }
    }

    let ts_capped = tspin_slots.min(3);
    let tsd_ready = if has_t_soon { (ts_capped as f32) / 3.0 } else { 0.0 };
    let tst_capped = tst_overhangs.min(4);
    let b2b_lvl = next_b2b.min(12) as f32;
    let b2b_ready = if next_b2b >= 4 { 1.0f32 } else { 0.0f32 };
    let raw_atk = (atk + surge) as f32;
    let b2b_broke = if b2b_before >= 1 && next_b2b == 0 && surge == 0 { 1.0f32 } else { 0.0f32 };
    let tspin_full = if spin_code == 2 { 1.0f32 } else { 0.0f32 };
    let allspin_mini = if spin_code == 1 { 1.0f32 } else { 0.0f32 };
    let quad_clr = if lines >= 4 { 1.0f32 } else { 0.0f32 };
    let wasted_clean = if (1..=3).contains(&lines) && spin_code == 0 && gb_cleared == 0 { 1.0f32 } else { 0.0f32 };
    let combo_len = if next_combo > 0 { next_combo as f32 } else { 0.0f32 };
    let inc_cap = inc_before.min(12.0);
    let inc_atk = raw_atk * inc_cap / 6.0;
    let danger_ds = if max_h_before >= 10 || inc_before >= 4.0 { gb_cleared as f32 } else { 0.0f32 };
    let pc_clr = if is_pc { 1.0f32 } else { 0.0f32 };

    let feats = [
        max_h / 20.0,
        danger_h_sq,
        mean_h / 20.0,
        (closed_holes as f32) / 10.0,
        (open_overhangs as f32) / 8.0,
        (covered as f32) / 15.0,
        (row_trans as f32) / 40.0,
        (col_trans as f32) / 40.0,
        (bump as f32) / 30.0,
        (bump_sq as f32) / 100.0,
        (clean_well as f32) / 8.0,
        (extra_wells as f32) / 20.0,
        (ts_capped as f32) / 3.0,
        tsd_ready,
        (tst_capped as f32) / 4.0,
        (gb_rows as f32) / 15.0,
        (gb_blocking as f32) / 10.0,
        gb_hole_open,
        (gb_cleared as f32) / 4.0,
        raw_atk / 6.0,
        (surge as f32) / 10.0,
        b2b_lvl / 8.0,
        b2b_ready,
        b2b_broke,
        tspin_full,
        allspin_mini,
        quad_clr,
        wasted_clean,
        combo_len / 6.0,
        inc_atk / 6.0,
        danger_ds / 4.0,
        pc_clr,
    ];
    (feats, zhash)
}

/// Apply move onto `b_in` (updating `[u16; 40]` + `[u64; 10]` incrementally when no lines cleared!)
/// and evaluate board_val, step_val, combat, and Zobrist hash.
#[inline]
pub fn apply_and_score(
    b_in: &Board,
    piece: usize,
    rot: usize,
    x: i32,
    y: i32,
    spin_code: u8,
    b2b_before: i32,
    combo_before: i32,
    inc_before: f32,
    max_h_before: i32,
    mult: f64,
    has_t_soon: bool,
    weights: &[f32; N_FEATURES],
) -> EvalOut {
    let mut b = *b_in;
    let xi = (x - MIN_X[piece][rot]) as usize;
    let n = RM_LEN[piece][rot][xi];
    let mut lines = 0i32;
    let mut max_ry = b.top;

    for k in 0..n {
        let ry = (y + RM_DY[piece][rot][xi][k]) as usize;
        let bits = RM_BITS[piece][rot][xi][k];
        let nr = b.rows[ry] | bits;
        b.rows[ry] = nr;
        if nr == FULL_ROW {
            lines += 1;
        }
        if ry + 1 > max_ry {
            max_ry = ry + 1;
        }
        // Incremental column bitboard update (only ~4 bit ORs when lines==0!)
        let mut m = bits as u32;
        let bit = 1u64 << ry;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            b.cols[c] |= bit;
            m &= m - 1;
        }
    }

    let mut gb_cleared = 0i32;
    if lines > 0 {
        let mut dst = 0usize;
        for ry in 0..max_ry {
            let r = b.rows[ry];
            if r == FULL_ROW {
                if b.gb[ry] != 0 {
                    gb_cleared += 1;
                }
            } else {
                b.rows[dst] = r;
                b.gb[dst] = b.gb[ry];
                dst += 1;
            }
        }
        for ry in dst..max_ry {
            b.rows[ry] = 0;
            b.gb[ry] = 0;
        }
        b.rebuild_cols_and_top();
    } else {
        b.top = max_ry;
    }

    let all_above_20 = (y - MIN_Y[piece][rot]) >= 20;
    if all_above_20 && lines == 0 {
        return EvalOut {
            board_after: b,
            board_val: -1e6,
            step_val: -1e6,
            zhash: 0,
            atk: 0,
            surge: 0,
            next_b2b: b2b_before,
            next_combo: -1,
            lines: 0,
            gb_cleared: 0,
            dead: true,
        };
    }

    let is_pc = lines > 0 && b.top == 0;
    let (atk, surge, next_b2b, next_combo) =
        calc_combat(lines, spin_code, b2b_before, combo_before, is_pc, gb_cleared, mult);

    let (f, zhash) = extract_32_features(
        &b, atk, surge, next_b2b, next_combo, lines, gb_cleared,
        is_pc, spin_code, b2b_before, inc_before, max_h_before, has_t_soon,
    );

    // Board-state value (indices 0..=17, 21, 22)
    let board_val = weights[0] * f[0]
        + weights[1] * f[1]
        + weights[2] * f[2]
        + weights[3] * f[3]
        + weights[4] * f[4]
        + weights[5] * f[5]
        + weights[6] * f[6]
        + weights[7] * f[7]
        + weights[8] * f[8]
        + weights[9] * f[9]
        + weights[10] * f[10]
        + weights[11] * f[11]
        + weights[12] * f[12]
        + weights[13] * f[13]
        + weights[14] * f[14]
        + weights[15] * f[15]
        + weights[16] * f[16]
        + weights[17] * f[17]
        + weights[21] * f[21]
        + weights[22] * f[22];

    // Step/action reward value (indices 18, 19, 20, 23..=31)
    let step_val = weights[18] * f[18]
        + weights[19] * f[19]
        + weights[20] * f[20]
        + weights[23] * f[23]
        + weights[24] * f[24]
        + weights[25] * f[25]
        + weights[26] * f[26]
        + weights[27] * f[27]
        + weights[28] * f[28]
        + weights[29] * f[29]
        + weights[30] * f[30]
        + weights[31] * f[31];

    EvalOut {
        board_after: b,
        board_val,
        step_val,
        zhash,
        atk,
        surge,
        next_b2b,
        next_combo,
        lines,
        gb_cleared,
        dead: false,
    }
}
