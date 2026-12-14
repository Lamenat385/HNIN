//! CLI для HNIN на Rust: selftest, demo, train-sine, train-task1.

use hnin_rs::ensemble::{
    available_threads, predict_ensemble_top, select_ensemble, train_ensemble, MemberResult,
};
use hnin_rs::net::{act8_i32, clip8_i32, place, ref_tick, HypercubeNet};
use hnin_rs::rng::Rng;
use hnin_rs::train::{metric_mae, metric_r2, metric_rmse, GaConfig};
use std::time::Instant;

fn proposed_sine_config() -> GaConfig {
    let mut c = GaConfig::default();
    c.pop = 64;
    c.generations = 1000;
    c.screen_size = 154;
    c.eval_size = 154;
    c.promote = 16;
    c.local_top = 4;
    c.local_steps = 4;
    c.local_budgets = vec![1, 4, 16, 64, 256];
    c.mutation_max = 10;
    c.immigrants = 6;
    c.elite = 6;
    c.patience = None;
    c
}

fn metric_line(net: &HypercubeNet, codes: &[u8], vs: &[i8], ys: &[f64]) -> (f64, f64, f64) {
    let out = net.eval_codes_batch_scalar(codes, 1, vs).expect("eval");
    let pred: Vec<f64> = out.iter().map(|&v| v as f64).collect();
    (metric_rmse(&pred, ys), metric_mae(&pred, ys), metric_r2(&pred, ys))
}

fn print_metrics(label: &str, m: (f64, f64, f64)) {
    println!(
        "{:<26} RMSE {:.3}  MAE {:.3}  R2 {:.4}",
        label, m.0, m.1, m.2
    );
}

fn parse_usize(v: &str) -> usize {
    v.parse().unwrap_or_else(|_| panic!("ожидалось целое, получено {v}"))
}

fn parse_u64(v: &str) -> u64 {
    v.parse().unwrap_or_else(|_| panic!("ожидалось целое, получено {v}"))
}

struct TrainOpts {
    d: usize,
    period: usize,
    threads: usize,
    members: usize,
    seed_offset: u64,
    max_k: usize,
    cfg: GaConfig,
}

fn parse_train_opts(args: &[String], d_default: usize, period_default: usize) -> TrainOpts {
    let threads = available_threads();
    let mut o = TrainOpts {
        d: d_default,
        period: period_default,
        threads,
        members: threads * 2,
        seed_offset: 0,
        max_k: 8,
        cfg: proposed_sine_config(),
    };
    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        let need = |i: usize| -> String {
            args.get(i + 1)
                .unwrap_or_else(|| panic!("нет значения для {key}"))
                .clone()
        };
        match key {
            "--d" => { o.d = parse_usize(&need(i)); i += 2; }
            "--period" => { o.period = parse_usize(&need(i)); i += 2; }
            "--threads" => { o.threads = parse_usize(&need(i)); i += 2; }
            "--members" => { o.members = parse_usize(&need(i)); i += 2; }
            "--seed-offset" => { o.seed_offset = parse_u64(&need(i)); i += 2; }
            "--max-k" => { o.max_k = parse_usize(&need(i)); i += 2; }
            "--pop" => { o.cfg.pop = parse_usize(&need(i)); i += 2; }
            "--generations" => { o.cfg.generations = parse_usize(&need(i)); i += 2; }
            "--screen" => { o.cfg.screen_size = parse_usize(&need(i)); i += 2; }
            "--eval" => { o.cfg.eval_size = parse_usize(&need(i)); i += 2; }
            "--promote" => { o.cfg.promote = parse_usize(&need(i)); i += 2; }
            "--local-top" => { o.cfg.local_top = parse_usize(&need(i)); i += 2; }
            "--local-steps" => { o.cfg.local_steps = parse_usize(&need(i)); i += 2; }
            "--mutation" => { o.cfg.mutation_max = parse_usize(&need(i)); i += 2; }
            "--immigrants" => { o.cfg.immigrants = parse_usize(&need(i)); i += 2; }
            "--elite" => { o.cfg.elite = parse_usize(&need(i)); i += 2; }
            "--patience" => {
                let s = need(i);
                if s == "none" || s == "None" {
                    o.cfg.patience = None;
                } else {
                    o.cfg.patience = Some(parse_usize(&s));
                }
                i += 2;
            }
            "--verbose" => { o.cfg.verbose = true; i += 1; }
            other => panic!("неизвестный аргумент: {other}"),
        }
    }
    o
}

fn build_sine(seed_split: u64) -> (Vec<i8>, Vec<f64>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let v: Vec<i8> = (-128..=127).map(|x| x as i8).collect();
    let y: Vec<f64> = v
        .iter()
        .map(|&vv| {
            let x = vv as f64 / 20.0;
            60.0 * (x.sin() + 0.5 * (2.0 * x).sin() + 0.25 * (3.0 * x).sin())
        })
        .collect();
    let mut perm: Vec<usize> = (0..v.len()).collect();
    Rng::new(seed_split).shuffle(&mut perm);
    let tr = perm[..154].to_vec();
    let va = perm[154..205].to_vec();
    let te = perm[205..].to_vec();
    (v, y, tr, va, te)
}

fn poly_p(x: f64) -> f64 {
    0.5 + 0.6 * x
        + 0.05 * x.powi(2)
        + 0.04 * x.powi(3)
        + 0.002 * x.powi(4)
        + 0.0008 * x.powi(5)
        + 0.0001 * x.powi(6)
        + 0.00003 * x.powi(7)
}

fn build_task1(seed_split: u64) -> (Vec<i8>, Vec<f64>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed_split);
    let n_total = 10_000usize;
    let mut v = Vec::with_capacity(n_total);
    let mut y = Vec::with_capacity(n_total);
    for _ in 0..n_total {
        let x = -5.0 + 10.0 * rng.next_f64();
        let enc = (20.0 * x).round_ties_even().clamp(-128.0, 127.0) as i8;
        v.push(enc);
        y.push(2.0 * poly_p(x));
    }
    let tr: Vec<usize> = (0..6000).collect();
    let va: Vec<usize> = (6000..8000).collect();
    let te: Vec<usize> = (8000..10000).collect();
    (v, y, tr, va, te)
}

fn take_subset(v: &[i8], y: &[f64], idx: &[usize]) -> (Vec<i8>, Vec<f64>) {
    let sv = idx.iter().map(|&i| v[i]).collect();
    let sy = idx.iter().map(|&i| y[i]).collect();
    (sv, sy)
}

fn run_train(args: &[String], kind: &str) {
    let (d_default, period_default) = if kind == "sine" { (4, 4) } else { (3, 3) };
    let opts = parse_train_opts(args, d_default, period_default);
    let (v, y, tr, va, te) = if kind == "sine" {
        build_sine(2026)
    } else {
        build_task1(2026)
    };
    let (tr_v, tr_y): (Vec<i8>, Vec<f64>) = take_subset(&v, &y, &tr);
    let (va_v, va_y): (Vec<i8>, Vec<f64>) = take_subset(&v, &y, &va);
    let (te_v, te_y): (Vec<i8>, Vec<f64>) = take_subset(&v, &y, &te);
    let tr_y_f32: Vec<f32> = tr_y.iter().map(|&v| v.round_ties_even() as f32).collect();
    let va_y_f32: Vec<f32> = va_y.iter().map(|&v| v as f32).collect();
    let net = HypercubeNet::new(
        opts.d, 1, 1, opts.period, opts.period, None, None, 0,
    )
    .expect("инициализация сети");
    let threads_actual = opts.threads.max(1).min(opts.members);
    println!(
        "task={} d={} n={} N=M={} threads={} members={} pop={} generations={}",
        kind, opts.d, net.n, opts.period, threads_actual, opts.members,
        opts.cfg.pop, opts.cfg.generations
    );
    let t0 = Instant::now();
    let members = train_ensemble(
        &net, &tr_v, &tr_y_f32, Some((&va_v, &va_y_f32)), &opts.cfg,
        opts.members, opts.threads, opts.seed_offset, opts.cfg.verbose,
    )
    .expect("ensemble training");
    let wall = t0.elapsed().as_secs_f64();
    let mut sorted = members.clone();
    sorted.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal));
    println!("total wall time {:.2}s", wall);
    for (i, m) in sorted.iter().enumerate() {
        println!(
            "member {:02} seed {:02} val_rmse {:.3} time {:.2}s",
            i, m.seed, m.score, m.elapsed_s
        );
    }
    let er = select_ensemble(members, &net, &va_v, &va_y_f32, opts.max_k)
        .expect("select ensemble");
    let best = &er.members[0];
    println!(
        "\nbest single: seed={} val_rmse={:.3}",
        best.seed, best.score
    );
    print_metrics("best single (train)", metric_line(&net, &best.codes, &tr_v, &tr_y));
    print_metrics("best single (val)", metric_line(&net, &best.codes, &va_v, &va_y));
    print_metrics("best single (test)", metric_line(&net, &best.codes, &te_v, &te_y));
    println!(
        "selected ensemble top_k={} (val_rmse={:.3})",
        er.selected_k, er.val_rmse
    );
    let ens_val = predict_ensemble_top(&er.members, er.selected_k, &va_v, &net).unwrap();
    let ens_val_m = (
        metric_rmse(&ens_val, &va_y),
        metric_mae(&ens_val, &va_y),
        metric_r2(&ens_val, &va_y),
    );
    print_metrics("ensemble (val)", ens_val_m);
    let ens_test = predict_ensemble_top(&er.members, er.selected_k, &te_v, &net).unwrap();
    let ens_test_m = (
        metric_rmse(&ens_test, &te_y),
        metric_mae(&ens_test, &te_y),
        metric_r2(&ens_test, &te_y),
    );
    print_metrics("ensemble (test)", ens_test_m);
    println!("best single codes (rows x d):");
    for j in 0..net.n {
        let row: Vec<String> = (0..opts.d)
            .map(|k| format!("{:2}", best.codes[j * opts.d + k]))
            .collect();
        println!("[{}]", row.join(" "));
    }
    println!(
        "ensemble top-{}: val RMSE {:.3}, test RMSE {:.3}, test MAE {:.3}, test R2 {:.4}",
        er.selected_k, ens_val_m.0, ens_test_m.0, ens_test_m.1, ens_test_m.2
    );
}

fn cmd_demo(args: &[String]) {
    let mut d = 4usize;
    let mut p = 2usize;
    let mut q = 2usize;
    let mut period = 3usize;
    let mut delay = 2usize;
    let mut seed = 0u64;
    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        let val = args.get(i + 1).cloned().unwrap_or_default();
        match key {
            "--d" => d = parse_usize(&val),
            "--p" => p = parse_usize(&val),
            "--q" => q = parse_usize(&val),
            "--N" => period = parse_usize(&val),
            "--M" => delay = parse_usize(&val),
            "--seed" => seed = parse_u64(&val),
            other => panic!("неизвестный аргумент: {other}"),
        }
        i += 2;
    }
    let mut net = HypercubeNet::new(d, p, q, period, delay, None, None, seed).expect("net");
    println!("I = {:?} O = {:?}", net.inputs, net.outputs);
    println!("weight codes =");
    for j in 0..net.n {
        let row: Vec<String> = (0..net.d)
            .map(|k| format!("{:2}", net.codes[j * net.d + k]))
            .collect();
        println!("[{}]", row.join(" "));
    }
    let mut rng = Rng::new(seed);
    let v: Vec<i8> = (0..p)
        .map(|_| (rng.range_usize(201) as i32 - 100) as i8)
        .collect();
    println!("mode 1: {:?}", net.infer(&v).unwrap());
    println!("mode 2: {:?}", net.periodic(&v, 3).unwrap());
    let mut vs = Vec::new();
    for _ in 0..3 {
        for _ in 0..p {
            vs.push((rng.range_usize(201) as i32 - 100) as i8);
        }
    }
    println!("mode 3: {:?}", net.stream(&vs).unwrap());
}

fn selftest() -> Result<(), String> {
    let mut rng = Rng::new(1);
    let net = HypercubeNet::new(3, 2, 2, 2, 2, None, None, 0)?;
    for _ in 0..50 {
        let mut w = vec![0u8; net.n * net.d];
        for x in w.iter_mut() {
            *x = rng.range_usize(16) as u8;
        }
        let x: Vec<i8> = (0..net.n).map(|_| (rng.range_usize(256) as i32 - 128) as i8).collect();
        let u: Vec<i8> = (0..net.n).map(|_| (rng.range_usize(256) as i32 - 128) as i8).collect();
        let mut xt = vec![0i8; net.n];
        let mut s = vec![0i32; net.n];
        let mut got = vec![0i8; net.n];
        net.tick_into(&x, &u, &w, &mut xt, &mut s, &mut got);
        // Сырой s не совпадает с ref_tick по сумме, поэтому сравниваем через тот же клип:
        for v in s.iter_mut() {
            *v = (*v).clamp(-128, 127);
        }
        let got2: Vec<i8> = s.iter().map(|&z| act8_i32(z)).collect();
        let expected = ref_tick(&x, &u, &w, net.d);
        if got2 != expected || got != expected {
            return Err("tick не совпадает с ref_tick".into());
        }
    }
    let vals = [0i32, 1, 7, 8, 63, 64, 127];
    let expected = [0i8, 0, 0, 1, 31, 32, 126];
    for (v, e) in vals.iter().zip(expected.iter()) {
        if act8_i32(*v) != *e {
            return Err("act8 неверна".into());
        }
    }
    for v in [8, 64, 127] {
        if act8_i32(-v) != -act8_i32(v) {
            return Err("act8 не нечётна".into());
        }
    }
    if act8_i32(-128) != -128 {
        return Err("act8(-128) != -128".into());
    }
    // 3. клипинг сообщения и суммы
    let n4 = HypercubeNet::new(2, 1, 1, 1, 1, None, None, 0)?;
    let zero = vec![0i8; 4];
    let mut w = vec![0u8; 4 * 2];
    let x = vec![0i8, 127, -125, 0];
    w[1 * 2 + 0] = 0b1100;
    w[2 * 2 + 1] = 0b1100;
    let mut xt = vec![0i8; 4];
    let mut s = vec![0i32; 4];
    let mut got = vec![0i8; 4];
    n4.tick_into(&x, &zero, &w, &mut xt, &mut s, &mut got);
    if s[0] != -1 || got[0] != 0 {
        return Err("клипинг сообщений неверен".into());
    }
    let x2 = vec![0i8, 127, 127, 0];
    let w0 = vec![0u8; 8];
    n4.tick_into(&x2, &zero, &w0, &mut xt, &mut s, &mut got);
    if s[0] != 254 || got[0] != 126 {
        return Err("клипинг суммы неверен".into());
    }
    // 4. режимы совпадают
    let mut n2 = HypercubeNet::new(3, 1, 1, 2, 2, None, None, 3)?;
    let v = vec![50i8];
    let a = n2.infer(&v)?;
    let b = n2.periodic(&v, 1)?;
    let c = n2.stream(&v)?;
    if a != b || a != c {
        return Err("режимы не совпадают".into());
    }
    // 5. BPTT нулевой на эталонном выходе
    let bits = n2.bits();
    let (loss0, _) = n2.bptt_batch(&bits, &v, &[a[0] as f32], 0.0)?;
    if loss0.abs() > 1e-9 {
        return Err("BPTT loss не ноль на эталоне".into());
    }
    if n2.fit_periodic(&v, &[a[0] as f32], 1, 0.05, None)?.abs() > 1e-9 {
        return Err("fit_periodic не ноль на эталоне".into());
    }
    // 6. аналитический градиент простого такта
    let mut tnet = HypercubeNet::new(1, 1, 1, 1, 1, None, None, 0)?;
    tnet.master.fill(0.0);
    tnet.sync_codes_from_master();
    let bits = tnet.bits();
    let (loss, grad) = tnet.bptt_batch(&bits, &[100], &[0.0], 0.0)?;
    let f = act8_i32(100) as f64;
    if (loss - f * f).abs() > 1e-9 {
        return Err("неверный loss в градиентном тесте".into());
    }
    if grad.len() != tnet.n * tnet.d * 4 {
        return Err("неверная длина градиента".into());
    }
    // 7. обучение достижимой цели
    let mut snet = HypercubeNet::new(2, 1, 1, 2, 2, None, None, 11)?;
    snet.set_masters_from_codes(&vec![0u8; snet.n * snet.d])?;
    let before = snet.bptt_batch(&snet.bits(), &[50], &[126.0], 0.0)?.0;
    let after = snet.fit(&[50], &[126.0], 100, 0.1, Some(2))?;
    if !(after < before) || snet.infer(&[50])?[0] != 126 {
        return Err("fit не достиг цели".into());
    }
    // 8. размещение
    let (ins, outs) = place(2, 2, 3)?;
    let dist = |a: usize, b: usize| (a ^ b).count_ones() as i64;
    let mut best = i64::MIN;
    for i1 in 0..8 {
        for i2 in i1 + 1..8 {
            for o1 in 0..8 {
                if o1 == i1 || o1 == i2 { continue; }
                for o2 in o1 + 1..8 {
                    if o2 == i1 || o2 == i2 { continue; }
                    let f = dist(i1, o1) + dist(i1, o2) + dist(i2, o1) + dist(i2, o2)
                        - dist(i1, i2) - dist(o1, o2);
                    if f > best { best = f; }
                }
            }
        }
    }
    let mut seen = vec![false; 8];
    for &x in ins.iter().chain(outs.iter()) {
        if seen[x] { return Err("place вернул пересечение".into()); }
        seen[x] = true;
    }
    let f = {
        let mut v = 0i64;
        for &i in &ins { for &o in &outs { v += dist(i, o); } }
        for a in 0..ins.len() { for b in a + 1..ins.len() { v -= dist(ins[a], ins[b]); } }
        for a in 0..outs.len() { for b in a + 1..outs.len() { v -= dist(outs[a], outs[b]); } }
        v
    };
    if f != best {
        return Err("place не оптимален".into());
    }
    // 9. memetic_ga синхронизирует коды
    let mut mnet = HypercubeNet::new(2, 1, 1, 2, 2, None, None, 5)?;
    let mv = vec![-60i8, -20, 0, 30, 70];
    let my: Vec<f32> = mv.iter().map(|&v| v as f32 / 8.0).collect();
    let mut cfg = GaConfig::default();
    cfg.pop = 6;
    cfg.generations = 2;
    cfg.screen_size = 4;
    cfg.eval_size = 5;
    cfg.promote = 2;
    cfg.local_top = 1;
    cfg.local_steps = 1;
    cfg.patience = None;
    let (msc, mc) = mnet.memetic_ga(&mv, &my, None, &cfg)?;
    if mnet.weights() != mc.as_slice() || !msc.is_finite() {
        return Err("memetic_ga не синхронизировал коды".into());
    }
    println!(
        "selftest: ok ({} inputs, {} outputs; loss {:.4} -> {:.4}; output {})",
        net.inputs.len(), net.outputs.len(), before, after, snet.infer(&[50])?[0]
    );
    let _ = MemberResult { seed: 0, score: 0.0, codes: vec![], elapsed_s: 0.0 };
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Использование: hnin-rs <selftest|demo|train-sine|train-task1> [опции]");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "selftest" => {
            if let Err(e) = selftest() {
                eprintln!("selftest error: {e}");
                std::process::exit(1);
            }
        }
        "demo" => cmd_demo(&args[2..]),
        "train-sine" => run_train(&args[2..], "sine"),
        "train-task1" => run_train(&args[2..], "task1"),
        other => {
            eprintln!("неизвестная команда: {other}");
            std::process::exit(2);
        }
    }
    let _ = (clip8_i32(0),);
}
