//! Ядро HNIN: точная int8-арифметика, гиперкуб, инференс и размещение.

use crate::rng::Rng;

pub const IMIN: i8 = -128;
pub const IMAX: i8 = 127;
pub const PLACE_LIMIT: u64 = 5_000_000;

#[inline]
pub fn clip8_i32(z: i32) -> i8 {
    z.clamp(IMIN as i32, IMAX as i32) as i8
}

#[inline]
pub fn act8_i32(z: i32) -> i8 {
    let zi = z as i64;
    let q = (zi * zi + 64) / 128;
    let v = if zi < 0 { -q } else { q };
    clip8_i32(v.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

const fn build_msg_lut() -> [[i8; 256]; 16] {
    let mut lut = [[0i8; 256]; 16];
    let mut code = 0usize;
    while code < 16 {
        let sign = if code & 1 != 0 { -1i32 } else { 1i32 };
        let left = code & 2 == 0;
        let mag = ((code >> 2) & 3) as i32;
        let mut idx = 0usize;
        while idx < 256 {
            let x = idx as i32 - 128;
            let pre = if left { x << mag } else { x >> mag };
            let v = sign * pre;
            let clipped = if v < -128 { -128 } else if v > 127 { 127 } else { v };
            lut[code][idx] = clipped as i8;
            idx += 1;
        }
        code += 1;
    }
    lut
}

/// Таблица сообщения: код канала × байт состояния -> int8 сообщение.
pub const MSG_LUT: [[i8; 256]; 16] = build_msg_lut();

/// Таблица клипнутого кода: код канала -> (sign, esign, mag).
pub const CODE_SIGN: [i8; 16] = [
    1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
];
pub const CODE_ESIGN: [i8; 16] = [
    1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1,
];
pub const CODE_MAG: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];

pub fn popcount_xor(a: usize, b: usize) -> i32 {
    (a ^ b).count_ones() as i32
}

pub fn comb_u128(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res = 1u128;
    for i in 0..k {
        res = res * (n - i) as u128 / (i + 1) as u128;
    }
    res
}

fn for_each_comb<F: FnMut(&[usize])>(n: usize, k: usize, f: &mut F) {
    if k == 0 {
        f(&[]);
        return;
    }
    let mut cur = vec![0usize; k];

    fn rec<F: FnMut(&[usize])>(
        start: usize, depth: usize, n: usize, k: usize, cur: &mut [usize], f: &mut F,
    ) {
        if depth == k {
            f(cur);
            return;
        }
        let need = k - depth;
        for v in start..=(n - need) {
            cur[depth] = v;
            rec(v + 1, depth + 1, n, k, cur, f);
        }
    }
    rec(0, 0, n, k, &mut cur, f);
}

/// Точный argmax критерия D_IO - D_I - D_O (лексикографические ничьи).
pub fn place(p: usize, q: usize, d: usize) -> Result<(Vec<usize>, Vec<usize>), String> {
    let n = 1usize << d;
    if p < 1 || q < 1 || p + q > n {
        return Err(format!("нужно p,q >= 1 и p+q <= {n}"));
    }
    let space = comb_u128(n, p).saturating_mul(comb_u128(n - p, q));
    if space > PLACE_LIMIT as u128 {
        return Err(format!(
            "перебор размещений слишком велик ({space}); задайте inputs/outputs вручную"
        ));
    }
    let mut dist = vec![vec![0i32; n]; n];
    for i in 0..n {
        for j in 0..n {
            dist[i][j] = popcount_xor(i, j);
        }
    }
    let mut best: Option<(i64, Vec<usize>, Vec<usize>)> = None;
    let mut i_mark = Vec::with_capacity(p);
    let mut i_cur = Vec::with_capacity(p);
    for_each_comb(n, p, &mut |i2| {
        i_cur.clear();
        i_cur.extend_from_slice(i2);
        i_mark.clear();
        i_mark.resize(n, 0u8);
        for &v in &i_cur {
            i_mark[v] = 1;
        }
        let mut di = 0i64;
        for a in 0..p {
            for b in a + 1..p {
                di += dist[i_cur[a]][i_cur[b]] as i64;
            }
        }
        let rest: Vec<usize> = (0..n).filter(|&v| i_mark[v] == 0).collect();
        for_each_comb(rest.len(), q, &mut |o2| {
            let o_cur: Vec<usize> = o2.iter().map(|&x| rest[x]).collect();
            let mut dio = 0i64;
            for &i in &i_cur {
                for &o in &o_cur {
                    dio += dist[i][o] as i64;
                }
            }
            let mut do_ = 0i64;
            for a in 0..q {
                for b in a + 1..q {
                    do_ += dist[o_cur[a]][o_cur[b]] as i64;
                }
            }
            let f = dio - di - do_;
            if best.as_ref().map(|b| f > b.0).unwrap_or(true) {
                best = Some((f, i_cur.clone(), o_cur));
            }
        });
    });
    let (_, bi, bo) = best.unwrap();
    Ok((bi, bo))
}

/// Точный скалярный эталон одного такта.
pub fn ref_tick(x: &[i8], u: &[i8], w: &[u8], d: usize) -> Vec<i8> {
    let n = 1usize << d;
    let mut xt = vec![0i8; n];
    for i in 0..n {
        xt[i] = clip8_i32(x[i] as i32 + u[i] as i32);
    }
    let mut out = vec![0i8; n];
    for i in 0..n {
        let mut sum = 0i32;
        for k in 0..d {
            let j = i ^ (1usize << k);
            let code = w[j * d + k] as usize;
            let sign = if code & 1 != 0 { -1i32 } else { 1 };
            let left = code & 2 == 0;
            let mag = ((code >> 2) & 3) as i32;
            let xv = xt[j] as i32;
            let pre = if left { xv << mag } else { xv >> mag };
            let a = sign * pre;
            let a = if a < -128 { -128 } else if a > 127 { 127 } else { a };
            sum += a;
        }
        let s = sum.clamp(-128, 127);
        out[i] = act8_i32(s);
    }
    out
}

#[derive(Clone, Debug)]
pub struct HypercubeNet {
    pub d: usize,
    pub n: usize,
    pub p: usize,
    pub q: usize,
    pub period: usize,
    pub delay: usize,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pub codes: Vec<u8>,   // n*d, 0..15
    pub master: Vec<f32>, // n*d*4
    pub adam_m: Vec<f32>,
    pub adam_v: Vec<f32>,
    pub adam_t: u32,
    pub veto: Vec<i32>,
    pub x: Vec<i8>,
}

impl HypercubeNet {
    pub fn new(
        d: usize, p: usize, q: usize, period: usize, delay: usize,
        inputs: Option<Vec<usize>>, outputs: Option<Vec<usize>>, seed: u64,
    ) -> Result<Self, String> {
        if period < 1 || delay < 1 {
            return Err("N и M должны быть >= 1".into());
        }
        if inputs.is_some() != outputs.is_some() {
            return Err("inputs и outputs задаются вместе".into());
        }
        let n = 1usize << d;
        let (ins, outs) = match (inputs, outputs) {
            (Some(i), Some(o)) => (i, o),
            (None, None) => place(p, q, d)?,
            _ => unreachable!(),
        };
        if ins.len() != p || outs.len() != q {
            return Err("неверные размеры inputs/outputs".into());
        }
        {
            let mut seen = vec![false; n];
            for &v in &ins {
                if v >= n || seen[v] {
                    return Err("inputs должны быть непересекающимися вершинами гиперкуба".into());
                }
                seen[v] = true;
            }
            for &v in &outs {
                if v >= n || seen[v] {
                    return Err("inputs/outputs должны быть непересекающимися множествами".into());
                }
                seen[v] = true;
            }
        }
        let mut rng = Rng::new(seed);
        let master: Vec<f32> = (0..n * d * 4).map(|_| (rng.normal() * 0.5) as f32).collect();
        let mut net = Self {
            d, n, p, q, period, delay,
            inputs: ins,
            outputs: outs,
            codes: vec![0; n * d],
            master,
            adam_m: vec![0.0; n * d * 4],
            adam_v: vec![0.0; n * d * 4],
            adam_t: 0,
            veto: vec![0; n * d * 4],
            x: vec![0; n],
        };
        net.sync_codes_from_master();
        Ok(net)
    }

    pub fn sync_codes_from_master(&mut self) {
        for ch in 0..self.n * self.d {
            let mut code = 0u8;
            for b in 0..4 {
                if self.master[ch * 4 + b] > 0.0 {
                    code |= 1u8 << b;
                }
            }
            self.codes[ch] = code;
        }
    }

    pub fn bits(&self) -> Vec<u8> {
        let mut bits = vec![0u8; self.n * self.d * 4];
        for ch in 0..self.n * self.d {
            for b in 0..4 {
                bits[ch * 4 + b] = if self.master[ch * 4 + b] > 0.0 { 1 } else { 0 };
            }
        }
        bits
    }

    pub fn weights(&self) -> &[u8] {
        &self.codes
    }

    pub fn set_masters_from_codes(&mut self, codes: &[u8]) -> Result<Vec<u8>, String> {
        if codes.len() != self.n * self.d {
            return Err(format!(
                "ожидался код ({}, {}), получено {}",
                self.n, self.d, codes.len()
            ));
        }
        for ch in 0..self.n * self.d {
            let c = codes[ch];
            for b in 0..4 {
                self.master[ch * 4 + b] = if c & (1u8 << b) != 0 { 1.0 } else { -1.0 };
            }
            self.codes[ch] = c & 15;
        }
        self.adam_m.fill(0.0);
        self.adam_v.fill(0.0);
        self.adam_t = 0;
        self.veto.fill(0);
        Ok(self.codes.clone())
    }

    pub fn reset(&mut self) {
        self.x.fill(0);
    }

    pub fn make_u(&self, v: &[i8]) -> Result<Vec<i8>, String> {
        if v.len() != self.p {
            return Err(format!("входной вектор должен иметь длину {}", self.p));
        }
        let mut u = vec![0i8; self.n];
        for (idx, &val) in v.iter().enumerate() {
            u[self.inputs[idx]] = val;
        }
        Ok(u)
    }

    /// Один такт без аллокаций: пишет xt, s и следующий x.
    #[inline]
    pub fn tick_into(
        &self, x: &[i8], u: &[i8], codes: &[u8],
        xt: &mut [i8], s: &mut [i32], next: &mut [i8],
    ) {
        let n = self.n;
        let d = self.d;
        for i in 0..n {
            xt[i] = clip8_i32(x[i] as i32 + u[i] as i32);
        }
        s.fill(0);
        for j in 0..n {
            let idx = (xt[j] as i32 + 128) as usize;
            let base = j * d;
            for k in 0..d {
                let c = codes[base + k] as usize;
                let msg = MSG_LUT[c][idx] as i32;
                s[j ^ (1usize << k)] += msg;
            }
        }
        for i in 0..n {
            let z = s[i].clamp(-128, 127);
            next[i] = act8_i32(z);
        }
    }

    pub fn tick_with_codes(&mut self, u: &[i8], codes: &[u8]) {
        let n = self.n;
        let mut xt = vec![0i8; n];
        let mut s = vec![0i32; n];
        let mut next = vec![0i8; n];
        self.tick_into(&self.x, u, codes, &mut xt, &mut s, &mut next);
        self.x.copy_from_slice(&next);
    }

    pub fn infer(&mut self, v: &[i8]) -> Result<Vec<i8>, String> {
        self.reset();
        let u0 = self.make_u(v)?;
        let zero = vec![0i8; self.n];
        let codes = self.codes.clone();
        let n = self.n;
        let mut xt = vec![0i8; n];
        let mut s = vec![0i32; n];
        let mut next = vec![0i8; n];
        for t in 0..self.period {
            let u = if t == 0 { &u0 } else { &zero };
            self.tick_into(&self.x, u, &codes, &mut xt, &mut s, &mut next);
            self.x.copy_from_slice(&next);
        }
        Ok(self.outputs.iter().map(|&i| self.x[i]).collect())
    }

    pub fn periodic(&mut self, v: &[i8], count: usize) -> Result<Vec<i8>, String> {
        self.reset();
        let u0 = self.make_u(v)?;
        let zero = vec![0i8; self.n];
        let codes = self.codes.clone();
        let n = self.n;
        let mut xt = vec![0i8; n];
        let mut s = vec![0i32; n];
        let mut next = vec![0i8; n];
        let mut out = Vec::with_capacity(count * self.q);
        let mut t = 0usize;
        while out.len() < count * self.q {
            if t >= self.delay && (t - self.delay) % self.period == 0 {
                for &o in &self.outputs {
                    out.push(self.x[o]);
                }
            }
            let u = if t == 0 { &u0 } else { &zero };
            self.tick_into(&self.x, u, &codes, &mut xt, &mut s, &mut next);
            self.x.copy_from_slice(&next);
            t += 1;
        }
        Ok(out)
    }

    pub fn stream(&mut self, vs: &[i8]) -> Result<Vec<i8>, String> {
        if self.p == 0 || vs.len() % self.p != 0 {
            return Err("длина потока должна быть кратна p".into());
        }
        let count = vs.len() / self.p;
        self.reset();
        let zero = vec![0i8; self.n];
        let codes = self.codes.clone();
        let n = self.n;
        let mut xt = vec![0i8; n];
        let mut s = vec![0i32; n];
        let mut next = vec![0i8; n];
        let mut out = Vec::with_capacity(count * self.q);
        let mut t = 0usize;
        let mut inputs_cache: Vec<Option<Vec<i8>>> = Vec::new();
        while out.len() < count * self.q {
            if t >= self.delay && (t - self.delay) % self.period == 0 {
                for &o in &self.outputs {
                    out.push(self.x[o]);
                }
            }
            let k = t / self.period;
            let u_owned;
            let u: &[i8] = if t % self.period == 0 && k < count {
                if k >= inputs_cache.len() {
                    inputs_cache.resize_with(k + 1, || None);
                }
                if inputs_cache[k].is_none() {
                    inputs_cache[k] = Some(self.make_u(&vs[k * self.p..(k + 1) * self.p])?);
                }
                u_owned = inputs_cache[k].clone().unwrap();
                &u_owned
            } else {
                &zero
            };
            self.tick_into(&self.x, u, &codes, &mut xt, &mut s, &mut next);
            self.x.copy_from_slice(&next);
            t += 1;
        }
        Ok(out)
    }

    /// Батчевый точный проход режима 1 для скалярного входа (p=1).
    /// codes_batch: B кодов подряд (B*n*d), vs: P входов. Возвращает B*P*q.
    pub fn eval_codes_batch_scalar(&self, codes_batch: &[u8], b_count: usize, vs: &[i8]) -> Result<Vec<i8>, String> {
        if self.p != 1 {
            return Err("eval_codes_batch_scalar рассчитан на p=1".into());
        }
        let code_len = self.n * self.d;
        if codes_batch.len() != b_count * code_len {
            return Err("неверная длина codes_batch".into());
        }
        let p_count = vs.len();
        let n = self.n;
        let d = self.d;
        let q = self.q;
        let mut out = vec![0i8; b_count * p_count * q];
        let mut xt = vec![0i8; n];
        let mut s = vec![0i32; n];
        let mut next = vec![0i8; n];
        let mut x = vec![0i8; n];
        let mut u = vec![0i8; n];
        for b in 0..b_count {
            let codes = &codes_batch[b * code_len..(b + 1) * code_len];
            for (pi, &v) in vs.iter().enumerate() {
                x.fill(0);
                u.fill(0);
                u[self.inputs[0]] = v;
                for _t in 0..self.period {
                    self.tick_into(&x, &u, codes, &mut xt, &mut s, &mut next);
                    x.copy_from_slice(&next);
                    u.fill(0);
                }
                let base = (b * p_count + pi) * q;
                for (oj, &o) in self.outputs.iter().enumerate() {
                    out[base + oj] = x[o];
                }
            }
        }
        let _ = d;
        Ok(out)
    }

    /// Батчевый точный проход режима 2: B кодов, P входов, count выходов на вход.
    /// codes_batch: B*n*d, vs: P*p, результат B*P*count*q.
    pub fn eval_periodic_codes_batch(
        &self, codes_batch: &[u8], b_count: usize, vs: &[i8], count: usize,
    ) -> Result<Vec<i8>, String> {
        let code_len = self.n * self.d;
        if codes_batch.len() != b_count * code_len {
            return Err("неверная длина codes_batch".into());
        }
        if vs.len() % self.p != 0 {
            return Err("длина vs должна быть кратна p".into());
        }
        let p_count = vs.len() / self.p;
        let n = self.n;
        let q = self.q;
        let out_len = b_count * p_count * count * q;
        let mut out = vec![0i8; out_len];
        if out_len == 0 {
            return Ok(out);
        }
        let t_end = self.delay + (count - 1) * self.period;
        let d = self.d;
        let work = b_count * p_count * (t_end + 1) * n * d;
        let threads = if work >= 2_000_000 && b_count > 1 {
            std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
                .min(b_count)
        } else {
            1
        };
        let run_codes = |codes_chunk: &[u8], out_chunk: &mut [i8], bb: usize| {
            let mut xt = vec![0i8; n];
            let mut s = vec![0i32; n];
            let mut next = vec![0i8; n];
            let mut x = vec![0i8; n];
            let mut u = vec![0i8; n];
            let mut zero = vec![0i8; n];
            for b in 0..bb {
                let codes = &codes_chunk[b * code_len..(b + 1) * code_len];
                for pi in 0..p_count {
                    x.fill(0);
                    zero.fill(0);
                    let mut k_out = 0usize;
                    for t in 0..=t_end {
                        if t >= self.delay && (t - self.delay) % self.period == 0 {
                            let base = ((b * p_count + pi) * count + k_out) * q;
                            for (oj, &o) in self.outputs.iter().enumerate() {
                                out_chunk[base + oj] = x[o];
                            }
                            k_out += 1;
                            if k_out >= count {
                                break;
                            }
                        }
                        if t == 0 {
                            u.fill(0);
                            for j in 0..self.p {
                                u[self.inputs[j]] = vs[pi * self.p + j];
                            }
                        } else {
                            u.copy_from_slice(&zero);
                        }
                        self.tick_into(&x, &u, codes, &mut xt, &mut s, &mut next);
                        x.copy_from_slice(&next);
                    }
                }
            }
        };
        if threads <= 1 {
            run_codes(codes_batch, &mut out, b_count);
        } else {
            let chunk_b = (b_count + threads - 1) / threads;
            let out_chunk_len = chunk_b * p_count * count * q;
            std::thread::scope(|scope| {
                let code_chunks = codes_batch.chunks(chunk_b * code_len);
                let out_chunks = out.chunks_mut(out_chunk_len);
                for (cb, ob) in code_chunks.zip(out_chunks) {
                    let bb = cb.len() / code_len;
                    scope.spawn(move || run_codes(cb, ob, bb));
                }
            });
        }
        Ok(out)
    }

    /// Батчевый точный проход режима 3: B кодов на одном входном потоке vs (K*p).
    /// Результат B*K*q; выход y_k читается в момент M+kN.
    pub fn eval_stream_codes_batch(
        &self, codes_batch: &[u8], b_count: usize, vs: &[i8],
    ) -> Result<Vec<i8>, String> {
        let code_len = self.n * self.d;
        if codes_batch.len() != b_count * code_len {
            return Err("неверная длина codes_batch".into());
        }
        if vs.len() % self.p != 0 {
            return Err("длина vs должна быть кратна p".into());
        }
        let k_count = vs.len() / self.p;
        let n = self.n;
        let q = self.q;
        let out_len = b_count * k_count * q;
        let mut out = vec![0i8; out_len];
        if out_len == 0 {
            return Ok(out);
        }
        let t_end = self.delay + (k_count - 1) * self.period;
        let d = self.d;
        let work = b_count * (t_end + 1) * n * d;
        let threads = if work >= 2_000_000 && b_count > 1 {
            std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
                .min(b_count)
        } else {
            1
        };
        let run_codes = |codes_chunk: &[u8], out_chunk: &mut [i8], bb: usize| {
            let mut xt = vec![0i8; n];
            let mut s = vec![0i32; n];
            let mut next = vec![0i8; n];
            let mut x = vec![0i8; n];
            let mut u = vec![0i8; n];
            for b in 0..bb {
                let codes = &codes_chunk[b * code_len..(b + 1) * code_len];
                x.fill(0);
                for t in 0..=t_end {
                    if t >= self.delay && (t - self.delay) % self.period == 0 {
                        let k = (t - self.delay) / self.period;
                        if k < k_count {
                            let base = (b * k_count + k) * q;
                            for (oj, &o) in self.outputs.iter().enumerate() {
                                out_chunk[base + oj] = x[o];
                            }
                        }
                    }
                    if t == t_end {
                        break;
                    }
                    u.fill(0);
                    if t % self.period == 0 {
                        let k = t / self.period;
                        if k < k_count {
                            for j in 0..self.p {
                                u[self.inputs[j]] = vs[k * self.p + j];
                            }
                        }
                    }
                    self.tick_into(&x, &u, codes, &mut xt, &mut s, &mut next);
                    x.copy_from_slice(&next);
                }
            }
        };
        if threads <= 1 {
            run_codes(codes_batch, &mut out, b_count);
        } else {
            let chunk_b = (b_count + threads - 1) / threads;
            let out_chunk_len = chunk_b * k_count * q;
            std::thread::scope(|scope| {
                let code_chunks = codes_batch.chunks(chunk_b * code_len);
                let out_chunks = out.chunks_mut(out_chunk_len);
                for (cb, ob) in code_chunks.zip(out_chunks) {
                    let bb = cb.len() / code_len;
                    scope.spawn(move || run_codes(cb, ob, bb));
                }
            });
        }
        Ok(out)
    }

    /// MSE/q для B кодов на P примерах (p=1, q может быть >1).
    pub fn loss_codes_batch(&self, codes_batch: &[u8], b_count: usize, vs: &[i8], ys: &[f32]) -> Result<Vec<f64>, String> {
        if ys.len() != vs.len() * self.q {
            return Err("неверная длина ys".into());
        }
        let out = self.eval_codes_batch_scalar(codes_batch, b_count, vs)?;
        let p_count = vs.len();
        let q = self.q;
        let denom = (p_count * q) as f64;
        let mut losses = vec![0.0f64; b_count];
        for b in 0..b_count {
            let base_b = b * p_count * q;
            let mut sum = 0.0f64;
            for idx in 0..p_count * q {
                let diff = out[base_b + idx] as f64 - ys[idx] as f64;
                sum += diff * diff;
            }
            losses[b] = sum / denom;
        }
        Ok(losses)
    }

    pub fn loss_code(&self, code: &[u8], vs: &[i8], ys: &[f32]) -> Result<f64, String> {
        Ok(self.loss_codes_batch(code, 1, vs, ys)?[0])
    }

    pub fn rmse_code(&self, code: &[u8], vs: &[i8], ys: &[f32]) -> Result<f64, String> {
        if ys.len() != vs.len() * self.q {
            return Err("неверная длина ys".into());
        }
        let out = self.eval_codes_batch_scalar(code, 1, vs)?;
        let p_count = vs.len();
        let q = self.q;
        let mut sum = 0.0f64;
        for idx in 0..p_count * q {
            let diff = out[idx] as f64 - ys[idx] as f64;
            sum += diff * diff;
        }
        Ok((sum / p_count as f64).sqrt())
    }

    #[inline]
    pub fn code_bits_static(code: &[u8]) -> Vec<u8> {
        let mut bits = vec![0u8; code.len() * 4];
        for (i, &c) in code.iter().enumerate() {
            for b in 0..4 {
                bits[i * 4 + b] = (c >> b) & 1;
            }
        }
        bits
    }
}
