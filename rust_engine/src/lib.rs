//! C ABI FFI exports for Zero-Copy Python `ctypes` invocation (`tetrio_rust_engine.dll`).

mod engine;
mod search;
mod tables;

use std::cell::RefCell;
use std::slice;

use engine::*;
use search::*;

thread_local! {
    static TL_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new(64));
}

#[no_mangle]
pub extern "C" fn rust_calc_combat(
    lines: i32,
    spin_code: u8,
    current_b2b: i32,
    current_combo: i32,
    is_pc: u8,
    gb_cleared: i32,
    mult: f64,
    out_4: *mut i32,
) {
    let (atk, surge, nb2b, ncmb) = calc_combat(
        lines, spin_code, current_b2b, current_combo, is_pc != 0, gb_cleared, mult,
    );
    unsafe {
        let out = slice::from_raw_parts_mut(out_4, 4);
        out[0] = atk;
        out[1] = surge;
        out[2] = nb2b;
        out[3] = ncmb;
    }
}

#[no_mangle]
pub extern "C" fn rust_gen_reachable(
    rows_ptr: *const u16,
    gb_ptr: *const u16,
    piece: i32,
    can_clutch: u8,
    out_rot: *mut i32,
    out_x: *mut i32,
    out_y: *mut i32,
    out_spin: *mut i32,
) -> i32 {
    unsafe {
        let rows = &*(rows_ptr as *const [u16; 40]);
        let gb = &*(gb_ptr as *const [u16; 40]);
        let b = Board::from_rows_gb(rows, gb);
        TL_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let cnt = gen_reachable_piece(&b, piece as usize, can_clutch != 0, &mut sc.bfs);
            let r_s = slice::from_raw_parts_mut(out_rot, cnt);
            let x_s = slice::from_raw_parts_mut(out_x, cnt);
            let y_s = slice::from_raw_parts_mut(out_y, cnt);
            let s_s = slice::from_raw_parts_mut(out_spin, cnt);
            for i in 0..cnt {
                let mc = sc.bfs.cands[i];
                r_s[i] = mc.rot as i32;
                x_s[i] = mc.x as i32;
                y_s[i] = mc.y as i32;
                s_s[i] = mc.spin as i32;
            }
            cnt as i32
        })
    }
}

#[no_mangle]
pub extern "C" fn rust_eval_afterstate(
    rows_ptr: *const u16,
    gb_ptr: *const u16,
    piece: i32,
    rot: i32,
    x: i32,
    y: i32,
    spin_code: u8,
    b2b_before: i32,
    combo_before: i32,
    inc_before: f32,
    max_h_before: i32,
    mult: f64,
    has_t_soon: u8,
    weights_ptr: *const f32,
    out_vals: *mut f32,   // [2]: board_val, step_val
    out_feats: *mut f32,  // [32]: exact features
    out_zhash: *mut u64,  // [1]
) -> i32 {
    unsafe {
        let rows = &*(rows_ptr as *const [u16; 40]);
        let gb = &*(gb_ptr as *const [u16; 40]);
        let weights = &*(weights_ptr as *const [f32; N_FEATURES]);
        let b = Board::from_rows_gb(rows, gb);
        let ev = apply_and_score(
            &b, piece as usize, rot as usize, x, y, spin_code,
            b2b_before, combo_before, inc_before, max_h_before, mult, has_t_soon != 0, weights,
        );
        let (feats, zh) = extract_32_features(
            &ev.board_after, ev.atk, ev.surge, ev.next_b2b, ev.next_combo, ev.lines, ev.gb_cleared,
            ev.lines > 0 && ev.board_after.top == 0, spin_code, b2b_before, inc_before, max_h_before, has_t_soon != 0,
        );
        let ov = slice::from_raw_parts_mut(out_vals, 2);
        ov[0] = ev.board_val;
        ov[1] = ev.step_val;
        let of = slice::from_raw_parts_mut(out_feats, N_FEATURES);
        of.copy_from_slice(&feats);
        *out_zhash = zh;
        if ev.dead { 1 } else { 0 }
    }
}

#[no_mangle]
pub extern "C" fn rust_beam_search_best_move(
    rows_ptr: *const u16,
    gb_ptr: *const u16,
    cur0: i32,
    held0: i32,
    next_q_ptr: *const i32,
    n_q: i32,
    b2b0: i32,
    combo0: i32,
    inc0: f32,
    mult: f64,
    can_clutch0: u8,
    weights_ptr: *const f32,
    depth: i32,
    beam_w: i32,
    step_gamma: f32,
    out_move: *mut i32,    // [6]: piece, rot, x, y, hold, spin
    out_score: *mut f32,   // [1]
) {
    unsafe {
        let rows = &*(rows_ptr as *const [u16; 40]);
        let gb = &*(gb_ptr as *const [u16; 40]);
        let nq = slice::from_raw_parts(next_q_ptr, n_q as usize);
        let weights = &*(weights_ptr as *const [f32; N_FEATURES]);
        let b0 = Board::from_rows_gb(rows, gb);
        TL_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let (mv, score) = beam_search_best_move(
                &b0, cur0 as usize, held0 as usize, nq, b2b0, combo0, inc0, mult,
                can_clutch0 != 0, weights, depth as usize, beam_w as usize, step_gamma, &mut sc,
            );
            let om = slice::from_raw_parts_mut(out_move, 6);
            om[0] = mv.piece;
            om[1] = mv.rot;
            om[2] = mv.x;
            om[3] = mv.y;
            om[4] = mv.hold;
            om[5] = mv.spin;
            *out_score = score;
        });
    }
}

#[no_mangle]
pub extern "C" fn rust_play_solo_sprint(
    weights_ptr: *const f32,
    seed: i64,
    depth: i32,
    beam_w: i32,
    step_gamma: f32,
    max_pieces: i32,
    out_7: *mut f64,
) {
    unsafe {
        let weights = &*(weights_ptr as *const [f32; N_FEATURES]);
        TL_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let res = play_solo_sprint(
                weights, seed, depth as usize, beam_w as usize, step_gamma, max_pieces as usize, &mut sc,
            );
            let o = slice::from_raw_parts_mut(out_7, 7);
            o.copy_from_slice(&res);
        });
    }
}

#[no_mangle]
pub extern "C" fn rust_eval_population_parallel(
    pop_w_ptr: *const f32,
    n_pop: i32,
    champ_w_ptr: *const f32,
    n_champ: i32,
    match_seeds_ptr: *const i64,
    n_matches: i32,
    solo_seeds_ptr: *const i64,
    n_solo: i32,
    depth: i32,
    beam_w: i32,
    champ_depth: i32,
    champ_bw: i32,
    step_gamma: f32,
    max_pieces_1v1: i32,
    max_pieces_solo: i32,
    out_ptr: *mut f64, // [n_pop, 10]
) {
    unsafe {
        let pop_w = slice::from_raw_parts(pop_w_ptr as *const [f32; N_FEATURES], n_pop as usize);
        let champ_w = slice::from_raw_parts(champ_w_ptr as *const [f32; N_FEATURES], n_champ as usize);
        let m_seeds = slice::from_raw_parts(match_seeds_ptr, n_matches as usize);
        let s_seeds = slice::from_raw_parts(solo_seeds_ptr, n_solo as usize);
        let out = slice::from_raw_parts_mut(out_ptr as *mut [f64; 10], n_pop as usize);
        eval_population_rayon(
            pop_w, champ_w, m_seeds, s_seeds,
            depth as usize, beam_w as usize, champ_depth as usize, champ_bw as usize,
            step_gamma, max_pieces_1v1 as usize, max_pieces_solo as usize, out,
        );
    }
}
