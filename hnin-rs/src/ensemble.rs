//! Параллельное обучение ансамбля независимых меметических GA.

use crate::net::HypercubeNet;
use crate::train::{ensemble_predict, metric_rmse, GaConfig};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct MemberResult {
    pub seed: u64,
    pub score: f64,
    pub codes: Vec<u8>,
    pub elapsed_s: f64,
}

pub struct EnsembleResult {
    pub members: Vec<MemberResult>,
    pub best_index: usize,
    pub selected_k: usize,
    pub val_rmse: f64,
}

pub fn available_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Обучает `members` независимых сетей с seed = seed_offset + i, используя
/// `threads` рабочих потоков (по умолчанию все доступные CPU).
pub fn train_ensemble(
    base_net: &HypercubeNet,
    vs: &[i8],
    ys: &[f32],
    val: Option<(&[i8], &[f32])>,
    cfg: &GaConfig,
    members: usize,
    threads: usize,
    seed_offset: u64,
    verbose: bool,
) -> Result<Vec<MemberResult>, String> {
    if members == 0 {
        return Err("members должен быть >= 1".into());
    }
    let n_threads = threads.max(1).min(members);
    let next = AtomicUsize::new(0);
    let (tx, rx) = mpsc::channel::<(usize, Result<MemberResult, String>)>();
    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let tx = tx.clone();
            let next = &next;
            scope.spawn(move || loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= members {
                    break;
                }
                let seed = seed_offset + idx as u64;
                let mut net = base_net.clone();
                let mut c = cfg.clone();
                c.seed = seed;
                c.verbose = verbose;
                let t0 = Instant::now();
                let res = net.memetic_ga(vs, ys, val, &c).map(|(score, codes)| {
                    MemberResult {
                        seed,
                        score,
                        codes,
                        elapsed_s: t0.elapsed().as_secs_f64(),
                    }
                });
                let _ = tx.send((idx, res));
            });
        }
        drop(tx);
    });
    let mut slots: Vec<Option<MemberResult>> = vec![None; members];
    for (idx, res) in rx {
        slots[idx] = Some(res?);
    }
    let mut out = Vec::with_capacity(members);
    for idx in 0..members {
        match slots[idx].take() {
            Some(r) => out.push(r),
            None => return Err(format!("не получен результат для seed-слота {idx}")),
        }
    }
    Ok(out)
}

/// Сортирует участников по validation RMSE и подбирает размер ансамбля k
/// по валидации (усреднение целочисленных выходов с округлением).
pub fn select_ensemble(
    members: Vec<MemberResult>,
    net: &HypercubeNet,
    val_v: &[i8],
    val_y: &[f32],
    max_k: usize,
) -> Result<EnsembleResult, String> {
    let mut members = members;
    members.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal));
    let best_index = 0usize;
    let max_k = max_k.max(1).min(members.len());
    let q = net.q;
    let mut sums = vec![0.0f64; val_v.len() * q];
    let mut best_k = 1usize;
    let mut best_val = f64::INFINITY;
    for k in 1..=max_k {
        let out = net.eval_codes_batch_scalar(&members[k - 1].codes, 1, val_v)?;
        for i in 0..sums.len() {
            sums[i] += out[i] as f64;
        }
        let mut pred = Vec::with_capacity(sums.len());
        for s in &sums {
            let avg = s / k as f64;
            let r = if avg >= 0.0 { (avg + 0.5).floor() } else { (avg - 0.5).ceil() };
            pred.push(r.clamp(-128.0, 127.0));
        }
        let val_y_f64: Vec<f64> = val_y.iter().map(|&v| v as f64).collect();
        let rmse = metric_rmse(&pred, &val_y_f64);
        if rmse < best_val - 1e-12 {
            best_val = rmse;
            best_k = k;
        }
    }
    Ok(EnsembleResult { members, best_index, selected_k: best_k, val_rmse: best_val })
}

pub fn predict_ensemble_top(
    members: &[MemberResult], k: usize, vs: &[i8], net: &HypercubeNet,
) -> Result<Vec<f64>, String> {
    let codes: Vec<Vec<u8>> = members.iter().take(k).map(|m| m.codes.clone()).collect();
    ensemble_predict(&codes, vs, None, net)
}
