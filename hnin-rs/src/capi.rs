//! C ABI для использования Rust-ядра из Python через ctypes.

use crate::ensemble::{
    available_threads, predict_ensemble_top, select_ensemble, train_ensemble, MemberResult,
};
use crate::net::{act8_i32, ref_tick, HypercubeNet};
use crate::train::{metric_mae, metric_r2, metric_rmse, GaConfig, StreamGaConfig};
use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::c_char;
use std::slice;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_error(msg: impl AsRef<str>) {
    let s = msg.as_ref().replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap()));
}

#[no_mangle]
pub extern "C" fn hnin_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

unsafe fn inp<'a>(ptr: *const i8, len: usize) -> Result<&'a [i8], String> {
    if len == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err("нулевой указатель на вход".into())
    } else {
        Ok(slice::from_raw_parts(ptr, len))
    }
}

unsafe fn inp_u8<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if len == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err("нулевой указатель на коды".into())
    } else {
        Ok(slice::from_raw_parts(ptr, len))
    }
}

unsafe fn inp_f32<'a>(ptr: *const f32, len: usize) -> Result<&'a [f32], String> {
    if len == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err("нулевой указатель на ys".into())
    } else {
        Ok(slice::from_raw_parts(ptr, len))
    }
}

unsafe fn out_mut<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], String> {
    if len == 0 {
        return Ok(slice::from_raw_parts_mut(std::ptr::NonNull::<T>::dangling().as_ptr(), 0));
    }
    if ptr.is_null() {
        return Err("нулевой выходной указатель".into());
    }
    Ok(slice::from_raw_parts_mut(ptr, len))
}

const DEFAULT_BUDGETS: [usize; 4] = [1, 4, 16, 64];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CGaConfig {
    pub pop: usize,
    pub generations: usize,
    pub elite: usize,
    pub tournament: usize,
    pub crossover: f64,
    pub block_cross: i32,
    pub mutation_max: usize,
    pub seed: u64,
    pub screen_size: usize,
    pub eval_size: usize,
    pub promote: usize,
    pub local_top: usize,
    pub local_steps: usize,
    pub local_budgets: *const usize,
    pub local_budgets_len: usize,
    pub immigrants: usize,
    pub patience: i64,
    pub tol: f64,
    pub chunk: usize,
    pub act_floor: f32,
    pub verbose: i32,
}

#[no_mangle]
pub extern "C" fn hnin_default_ga_config() -> CGaConfig {
    let c = GaConfig::default();
    CGaConfig {
        pop: c.pop,
        generations: c.generations,
        elite: c.elite,
        tournament: c.tournament,
        crossover: c.crossover,
        block_cross: if c.block_cross { 1 } else { 0 },
        mutation_max: c.mutation_max,
        seed: c.seed,
        screen_size: c.screen_size,
        eval_size: c.eval_size,
        promote: c.promote,
        local_top: c.local_top,
        local_steps: c.local_steps,
        local_budgets: DEFAULT_BUDGETS.as_ptr(),
        local_budgets_len: DEFAULT_BUDGETS.len(),
        immigrants: c.immigrants,
        patience: c.patience.map(|p| p as i64).unwrap_or(-1),
        tol: c.tol,
        chunk: c.chunk,
        act_floor: c.act_floor,
        verbose: if c.verbose { 1 } else { 0 },
    }
}

unsafe fn ga_from_c(c: &CGaConfig) -> Result<GaConfig, String> {
    if c.local_budgets_len == 0 || c.local_budgets.is_null() {
        return Err("не заданы local_budgets".into());
    }
    let budgets = slice::from_raw_parts(c.local_budgets, c.local_budgets_len).to_vec();
    if budgets.iter().any(|&b| b == 0) {
        return Err("local_budgets должны быть > 0".into());
    }
    Ok(GaConfig {
        pop: c.pop,
        generations: c.generations,
        elite: c.elite,
        tournament: c.tournament,
        crossover: c.crossover,
        block_cross: c.block_cross != 0,
        mutation_max: c.mutation_max,
        seed: c.seed,
        screen_size: c.screen_size,
        eval_size: c.eval_size,
        promote: c.promote,
        local_top: c.local_top,
        local_steps: c.local_steps,
        local_budgets: budgets,
        immigrants: c.immigrants,
        patience: if c.patience < 0 { None } else { Some(c.patience as usize) },
        tol: c.tol,
        chunk: c.chunk,
        act_floor: c.act_floor,
        verbose: c.verbose != 0,
    })
}

#[no_mangle]
pub unsafe extern "C" fn hnin_new(
    d: usize, p: usize, q: usize, period: usize, delay: usize,
    inputs: *const usize, outputs: *const usize, seed: u64,
) -> *mut HypercubeNet {
    let ins = if inputs.is_null() { None } else { Some(slice::from_raw_parts(inputs, p).to_vec()) };
    let outs = if outputs.is_null() { None } else { Some(slice::from_raw_parts(outputs, q).to_vec()) };
    if inputs.is_null() != outputs.is_null() {
        set_error("inputs и outputs задаются вместе");
        return std::ptr::null_mut();
    }
    match HypercubeNet::new(d, p, q, period, delay, ins, outs, seed) {
        Ok(net) => Box::into_raw(Box::new(net)),
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_free(net: *mut HypercubeNet) {
    if !net.is_null() {
        drop(Box::from_raw(net));
    }
}

macro_rules! getter {
    ($name:ident, $field:ident, $ty:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(net: *const HypercubeNet) -> $ty {
            if net.is_null() { 0 } else { (*net).$field }
        }
    };
}
getter!(hnin_d, d, usize);
getter!(hnin_n, n, usize);
getter!(hnin_p, p, usize);
getter!(hnin_q, q, usize);
getter!(hnin_period, period, usize);
getter!(hnin_delay, delay, usize);

#[no_mangle]
pub unsafe extern "C" fn hnin_get_inputs(net: *const HypercubeNet, out: *mut usize) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &*net;
    match out_mut(out, net.p) {
        Ok(o) => { o.copy_from_slice(&net.inputs); 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_get_outputs(net: *const HypercubeNet, out: *mut usize) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &*net;
    match out_mut(out, net.q) {
        Ok(o) => { o.copy_from_slice(&net.outputs); 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_get_codes(net: *const HypercubeNet, out: *mut u8) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &*net;
    match out_mut(out, net.n * net.d) {
        Ok(o) => { o.copy_from_slice(&net.codes); 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_set_codes(net: *mut HypercubeNet, codes: *const u8) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &mut *net;
    let len = net.n * net.d;
    match inp_u8(codes, len).and_then(|c| net.set_masters_from_codes(c).map(|_| ())) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_infer(net: *mut HypercubeNet, v: *const i8, out: *mut i8) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &mut *net;
    let res = inp(v, net.p).and_then(|v| net.infer(v));
    match res.and_then(|y| out_mut(out, net.q).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_periodic(net: *mut HypercubeNet, v: *const i8, count: usize, out: *mut i8) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &mut *net;
    let res = inp(v, net.p).and_then(|v| net.periodic(v, count));
    match res.and_then(|y| out_mut(out, count * net.q).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_stream(
    net: *mut HypercubeNet, vs: *const i8, count: usize, out: *mut i8,
) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &mut *net;
    let res = inp(vs, count * net.p).and_then(|v| net.stream(v));
    match res.and_then(|y| out_mut(out, count * net.q).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_eval_codes_scalar(
    net: *const HypercubeNet, codes: *const u8, b_count: usize,
    vs: *const i8, p_count: usize, out: *mut i8,
) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &*net;
    let res = inp_u8(codes, b_count * net.n * net.d)
        .and_then(|c| inp(vs, p_count).and_then(|v| net.eval_codes_batch_scalar(c, b_count, v)));
    match res.and_then(|y| out_mut(out, b_count * p_count * net.q).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_eval_periodic_codes(
    net: *const HypercubeNet, codes: *const u8, b_count: usize,
    vs: *const i8, p_count: usize, count: usize, out: *mut i8,
) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &*net;
    let res = inp_u8(codes, b_count * net.n * net.d)
        .and_then(|c| inp(vs, p_count * net.p).and_then(|v| {
            net.eval_periodic_codes_batch(c, b_count, v, count)
        }));
    let out_len = b_count * p_count * count * net.q;
    match res.and_then(|y| out_mut(out, out_len).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_bptt_periodic(
    net: *const HypercubeNet, codes: *const u8, vs: *const i8, p_count: usize,
    ys: *const f32, weights: *const f32, count: usize, act_floor: f32,
    loss_out: *mut f64, grad_out: *mut f32,
) -> i32 {
    if net.is_null() || loss_out.is_null() {
        set_error("null pointer"); return -1;
    }
    let net = &*net;
    let res = inp_u8(codes, net.n * net.d).and_then(|c| {
        inp(vs, p_count * net.p).and_then(|v| {
            inp_f32(ys, p_count * count * net.q).and_then(|y| {
                let w = if weights.is_null() {
                    None
                } else {
                    Some(inp_f32(weights, p_count * count * net.q)?)
                };
                net.bptt_periodic_batch(c, v, y, count, act_floor, w)
            })
        })
    });
    match res {
        Ok((loss, grad)) => {
            let g = match out_mut(grad_out, grad.len()) {
                Ok(g) => g,
                Err(e) => { set_error(e); return -1; }
            };
            g.copy_from_slice(&grad);
            *loss_out = loss;
            0
        }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_eval_stream_codes(
    net: *const HypercubeNet, codes: *const u8, b_count: usize,
    vs: *const i8, k_count: usize, out: *mut i8,
) -> i32 {
    if net.is_null() { set_error("net null"); return -1; }
    let net = &*net;
    let res = inp_u8(codes, b_count * net.n * net.d).and_then(|c| {
        inp(vs, k_count * net.p).and_then(|v| net.eval_stream_codes_batch(c, b_count, v))
    });
    let out_len = b_count * k_count * net.q;
    match res.and_then(|y| out_mut(out, out_len).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_bptt_stream(
    net: *const HypercubeNet, codes: *const u8, vs: *const i8, k_count: usize,
    ys: *const f32, act_floor: f32, loss_out: *mut f64, grad_out: *mut f32,
) -> i32 {
    if net.is_null() || loss_out.is_null() {
        set_error("null pointer"); return -1;
    }
    let net = &*net;
    let res = inp_u8(codes, net.n * net.d).and_then(|c| {
        inp(vs, k_count * net.p).and_then(|v| {
            inp_f32(ys, k_count * net.q).and_then(|y| {
                net.bptt_stream_batch(c, v, y, act_floor, None)
            })
        })
    });
    match res {
        Ok((loss, grad)) => {
            let g = match out_mut(grad_out, grad.len()) {
                Ok(g) => g,
                Err(e) => { set_error(e); return -1; }
            };
            g.copy_from_slice(&grad);
            *loss_out = loss;
            0
        }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_rmse_code(
    net: *const HypercubeNet, code: *const u8, vs: *const i8, p_count: usize,
    ys: *const f32, score_out: *mut f64,
) -> i32 {
    if net.is_null() || score_out.is_null() { set_error("null pointer"); return -1; }
    let net = &*net;
    let res = inp_u8(code, net.n * net.d).and_then(|c| {
        inp(vs, p_count).and_then(|v| {
            inp_f32(ys, p_count * net.q).and_then(|y| net.rmse_code(c, v, y))
        })
    });
    match res {
        Ok(s) => { *score_out = s; 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_memetic_ga(
    net: *mut HypercubeNet, vs: *const i8, ys: *const f32, n_samples: usize,
    val_v: *const i8, val_y: *const f32, n_val: usize, cfg: *const CGaConfig,
    score_out: *mut f64, codes_out: *mut u8,
) -> i32 {
    if net.is_null() || cfg.is_null() || score_out.is_null() {
        set_error("null pointer"); return -1;
    }
    let net = &mut *net;
    let result = (|| -> Result<(), String> {
        let c = ga_from_c(&*cfg)?;
        let vs_s = inp(vs, n_samples)?;
        let ys_s = inp_f32(ys, n_samples * net.q)?;
        if val_v.is_null() != val_y.is_null() {
            return Err("val_v и val_y задаются вместе".into());
        }
        let val = if val_v.is_null() {
            None
        } else {
            Some((inp(val_v, n_val)?, inp_f32(val_y, n_val * net.q)?))
        };
        let (score, codes) = net.memetic_ga(vs_s, ys_s, val, &c)?;
        let o = out_mut(codes_out, net.n * net.d)?;
        o.copy_from_slice(&codes);
        *score_out = score;
        Ok(())
    })();
    match result {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_fit(
    net: *mut HypercubeNet, vs: *const i8, ys: *const f32, n_samples: usize,
    epochs: usize, lr: f32, delay: i64, loss_out: *mut f64,
) -> i32 {
    if net.is_null() || loss_out.is_null() { set_error("null pointer"); return -1; }
    let net = &mut *net;
    let res = inp(vs, n_samples * net.p).and_then(|v| {
        inp_f32(ys, n_samples * net.q).and_then(|y| {
            net.fit(v, y, epochs, lr, if delay < 0 { None } else { Some(delay as usize) })
        })
    });
    match res {
        Ok(loss) => { *loss_out = loss; 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_fit_periodic(
    net: *mut HypercubeNet, v: *const i8, ys: *const f32, n_targets: usize,
    epochs: usize, lr: f32, delay: i64, loss_out: *mut f64,
) -> i32 {
    if net.is_null() || loss_out.is_null() { set_error("null pointer"); return -1; }
    let net = &mut *net;
    let res = inp(v, net.p).and_then(|v| {
        inp_f32(ys, n_targets * net.q).and_then(|y| {
            net.fit_periodic(v, y, epochs, lr, if delay < 0 { None } else { Some(delay as usize) })
        })
    });
    match res {
        Ok(loss) => { *loss_out = loss; 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_fit_mode1(
    net: *mut HypercubeNet, vs: *const i8, ys: *const f32, n_samples: usize,
    epochs: usize, lr: f32, cal_v: *const i8, cal_y: *const f32, n_cal: usize,
    loss_out: *mut f64,
) -> i32 {
    if net.is_null() || loss_out.is_null() { set_error("null pointer"); return -1; }
    let net = &mut *net;
    let res = inp(vs, n_samples * net.p).and_then(|v| {
        inp_f32(ys, n_samples * net.q).and_then(|y| {
            let cal = if cal_v.is_null() || cal_y.is_null() {
                None
            } else {
                Some((inp(cal_v, n_cal * net.p)?, inp_f32(cal_y, n_cal * net.q)?))
            };
            net.fit_mode1(v, y, epochs, lr, cal)
        })
    });
    match res {
        Ok(loss) => { *loss_out = loss; 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ste_descent(
    net: *mut HypercubeNet, vs: *const i8, ys: *const f32, n_samples: usize,
    max_steps: usize, top: usize, batch: i64, chunk: usize, seed: u64,
    act_floor: f32, tau: f64, patience: usize, tol: f64, verbose: i32,
    loss_out: *mut f64, moves_out: *mut usize,
) -> i32 {
    if net.is_null() || loss_out.is_null() || moves_out.is_null() {
        set_error("null pointer"); return -1;
    }
    let net = &mut *net;
    let res = inp(vs, n_samples * net.p).and_then(|v| {
        inp_f32(ys, n_samples * net.q).and_then(|y| {
            net.ste_descent(
                v, y, max_steps, top,
                if batch < 0 { None } else { Some(batch as usize) },
                chunk, seed, act_floor, tau, patience, tol, verbose != 0,
            )
        })
    });
    match res {
        Ok((loss, moves)) => { *loss_out = loss; *moves_out = moves; 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_refine_pairs(
    net: *mut HypercubeNet, vs: *const i8, ys: *const f32, n_samples: usize,
    max_moves: usize, chunk: usize, tol: f64,
    loss_out: *mut f64, moves_out: *mut usize,
) -> i32 {
    if net.is_null() || loss_out.is_null() || moves_out.is_null() {
        set_error("null pointer"); return -1;
    }
    let net = &mut *net;
    let res = inp(vs, n_samples * net.p).and_then(|v| {
        inp_f32(ys, n_samples * net.q).and_then(|y| net.refine_pairs(v, y, max_moves, chunk, tol))
    });
    match res {
        Ok((loss, moves)) => { *loss_out = loss; *moves_out = moves.len(); 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ref_tick(
    x: *const i8, u: *const i8, w: *const u8, d: usize, out: *mut i8,
) -> i32 {
    let n = 1usize << d;
    let res = inp(x, n).and_then(|xx| {
        inp(u, n).and_then(|uu| {
            inp_u8(w, n * d).map(|ww| ref_tick(xx, uu, ww, d))
        })
    });
    match res.and_then(|y| out_mut(out, n).map(|o| o.copy_from_slice(&y))) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_act8(
    input: *const i32, len: usize, out: *mut i8,
) -> i32 {
    if len == 0 {
        return 0;
    }
    if input.is_null() || out.is_null() {
        set_error("null pointer");
        return -1;
    }
    let inp = slice::from_raw_parts(input, len);
    let dst = slice::from_raw_parts_mut(out, len);
    for i in 0..len {
        dst[i] = act8_i32(inp[i]);
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CEnsembleConfig {
    pub ga: CGaConfig,
    pub members: usize,
    pub threads: usize,
    pub seed_offset: u64,
    pub max_k: usize,
}

pub struct EnsembleHandle {
    pub net: HypercubeNet,
    pub members: Vec<MemberResult>,
    pub selected_k: usize,
    pub val_rmse: f64,
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_train(
    base_net: *const HypercubeNet, vs: *const i8, ys: *const f32, n_samples: usize,
    val_v: *const i8, val_y: *const f32, n_val: usize, cfg: *const CEnsembleConfig,
) -> *mut EnsembleHandle {
    if base_net.is_null() || cfg.is_null() {
        set_error("null pointer");
        return std::ptr::null_mut();
    }
    let base = &*base_net;
    let c = &*cfg;
    let result = (|| -> Result<EnsembleHandle, String> {
        let ga_cfg = ga_from_c(&c.ga)?;
        let vs_s = inp(vs, n_samples)?;
        let ys_s = inp_f32(ys, n_samples * base.q)?;
        if val_v.is_null() || val_y.is_null() || n_val == 0 {
            return Err("для выбора ансамбля нужна валидационная выборка".into());
        }
        let vv = inp(val_v, n_val)?;
        let vy = inp_f32(val_y, n_val * base.q)?;
        let threads = if c.threads == 0 {
            available_threads()
        } else {
            c.threads
        };
        let members = if c.members == 0 { threads * 2 } else { c.members };
        let net = base.clone();
        let members_res = train_ensemble(
            &net, vs_s, ys_s, Some((vv, vy)), &ga_cfg,
            members, threads, c.seed_offset, ga_cfg.verbose,
        )?;
        let max_k = if c.max_k == 0 { 8 } else { c.max_k };
        let er = select_ensemble(members_res, &net, vv, vy, max_k)?;
        Ok(EnsembleHandle {
            net,
            members: er.members,
            selected_k: er.selected_k,
            val_rmse: er.val_rmse,
        })
    })();
    match result {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => { set_error(e); std::ptr::null_mut() }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_free(h: *mut EnsembleHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_member_count(h: *const EnsembleHandle) -> usize {
    if h.is_null() { 0 } else { (*h).members.len() }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_selected_k(h: *const EnsembleHandle) -> usize {
    if h.is_null() { 0 } else { (*h).selected_k }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_val_rmse(h: *const EnsembleHandle) -> f64 {
    if h.is_null() { f64::NAN } else { (*h).val_rmse }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_member_seed(h: *const EnsembleHandle, idx: usize) -> u64 {
    if h.is_null() { return 0; }
    let h = &*h;
    if idx >= h.members.len() { return 0; }
    h.members[idx].seed
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_member_score(h: *const EnsembleHandle, idx: usize) -> f64 {
    if h.is_null() { return f64::NAN; }
    let h = &*h;
    if idx >= h.members.len() { return f64::NAN; }
    h.members[idx].score
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_member_elapsed(h: *const EnsembleHandle, idx: usize) -> f64 {
    if h.is_null() { return f64::NAN; }
    let h = &*h;
    if idx >= h.members.len() { return f64::NAN; }
    h.members[idx].elapsed_s
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_member_codes(
    h: *const EnsembleHandle, idx: usize, out: *mut u8,
) -> i32 {
    if h.is_null() || out.is_null() {
        set_error("неверный индекс участника ансамбля");
        return -1;
    }
    let h = &*h;
    if idx >= h.members.len() {
        set_error("неверный индекс участника ансамбля");
        return -1;
    }
    let len = h.net.n * h.net.d;
    match out_mut(out, len) {
        Ok(o) => { o.copy_from_slice(&h.members[idx].codes); 0 }
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_predict_top(
    h: *const EnsembleHandle, k: usize, vs: *const i8, p_count: usize, out: *mut i8,
) -> i32 {
    if h.is_null() { set_error("ensemble null"); return -1; }
    let h = &*h;
    let res = inp(vs, p_count).and_then(|v| predict_ensemble_top(&h.members, k, v, &h.net));
    match res.and_then(|y| {
        out_mut(out, p_count * h.net.q).map(|o| {
            for (dst, &src) in o.iter_mut().zip(y.iter()) {
                *dst = src as i8;
            }
        })
    }) {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn hnin_ensemble_best_codes(h: *const EnsembleHandle, out: *mut u8) -> i32 {
    if h.is_null() || out.is_null() { set_error("null pointer"); return -1; }
    hnin_ensemble_member_codes(h, 0, out)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CStreamGaConfig {
    pub pop: usize,
    pub generations: usize,
    pub elite: usize,
    pub mutation_max: usize,
    pub local_top: usize,
    pub local_steps: usize,
    pub immigrants: usize,
    pub seed_offset: u64,
    pub seed_count: usize,
    pub threads: usize,
    pub act_floor: f32,
}

#[no_mangle]
pub unsafe extern "C" fn hnin_stream_ga_seeds(
    net: *const HypercubeNet,
    vs: *const i8, seq_count: usize, seq_len: usize,
    ys: *const f32,
    val_vs: *const i8, val_seq_count: usize,
    val_ys: *const f32,
    weights: *const f32,
    cfg: *const CStreamGaConfig,
    scores_out: *mut f64,
    codes_out: *mut u8,
    elapsed_out: *mut f64,
) -> i32 {
    if net.is_null() || cfg.is_null() || scores_out.is_null() || codes_out.is_null() {
        set_error("null pointer");
        return -1;
    }
    let net = &*net;
    let c = &*cfg;
    let result = (|| -> Result<(), String> {
        let vs_s = inp(vs, seq_count * seq_len * net.p)?;
        let ys_s = inp_f32(ys, seq_count * seq_len * net.q)?;
        let vv_s = inp(val_vs, val_seq_count * seq_len * net.p)?;
        let vy_s = inp_f32(val_ys, val_seq_count * seq_len * net.q)?;
        let w_s = if weights.is_null() {
            None
        } else {
            Some(inp_f32(weights, seq_len * net.q)?)
        };
        let sc = StreamGaConfig {
            pop: c.pop,
            generations: c.generations,
            elite: c.elite,
            mutation_max: c.mutation_max,
            local_top: c.local_top,
            local_steps: c.local_steps,
            immigrants: c.immigrants,
            seed: c.seed_offset,
            act_floor: c.act_floor,
            budgets: vec![1, 2, 4, 8, 16, 32, 64],
        };
        let res = net.stream_ga_seeds(
            vs_s, ys_s, vv_s, vy_s,
            seq_count, val_seq_count, seq_len, &sc,
            c.seed_offset, c.seed_count, c.threads, w_s,
        )?;
        let code_len = net.n * net.d;
        let scores = out_mut(scores_out, res.len())?;
        let codes = out_mut(codes_out, res.len() * code_len)?;
        let mut elapsed = if elapsed_out.is_null() {
            None
        } else {
            Some(out_mut(elapsed_out, res.len())?)
        };
        for (i, r) in res.iter().enumerate() {
            scores[i] = r.score;
            codes[i * code_len..(i + 1) * code_len].copy_from_slice(&r.codes);
            if let Some(e) = elapsed.as_deref_mut() {
                e[i] = r.elapsed_s;
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => 0,
        Err(e) => { set_error(e); -1 }
    }
}

#[allow(dead_code)]
fn _keep_metrics() {
    let _ = (metric_rmse, metric_mae, metric_r2);
}
