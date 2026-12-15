//! STE-BPTT и дискретные методы обучения: fit*, ste_descent, refine_pairs, memetic_ga.

use crate::net::{act8_i32, clip8_i32, HypercubeNet};
use crate::rng::Rng;

const LN2: f32 = 0.6931471805599453;

#[derive(Clone, Debug)]
pub struct GaConfig {
    pub pop: usize,
    pub generations: usize,
    pub elite: usize,
    pub tournament: usize,
    pub crossover: f64,
    pub block_cross: bool,
    pub mutation_max: usize,
    pub seed: u64,
    pub screen_size: usize,
    pub eval_size: usize,
    pub promote: usize,
    pub local_top: usize,
    pub local_steps: usize,
    pub local_budgets: Vec<usize>,
    pub immigrants: usize,
    pub patience: Option<usize>,
    pub tol: f64,
    pub chunk: usize,
    pub act_floor: f32,
    pub verbose: bool,
}

impl Default for GaConfig {
    fn default() -> Self {
        Self {
            pop: 32,
            generations: 30,
            elite: 4,
            tournament: 3,
            crossover: 0.7,
            block_cross: true,
            mutation_max: 8,
            seed: 0,
            screen_size: 64,
            eval_size: 256,
            promote: 8,
            local_top: 2,
            local_steps: 2,
            local_budgets: vec![1, 4, 16, 64],
            immigrants: 2,
            patience: Some(20),
            tol: 1e-9,
            chunk: 64,
            act_floor: 8.0,
            verbose: false,
        }
    }
}

struct CacheBatch {
    pre: Vec<f32>,
    s: Vec<f32>,
}

struct CacheSingle {
    pre: Vec<f32>,
    s: Vec<f32>,
}

#[inline]
fn round_away(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5).floor() as i64
    } else {
        (x - 0.5).ceil() as i64
    }
}

fn channel_params(bits: &[u8], ch_count: usize) -> (Vec<i8>, Vec<i8>, Vec<i8>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut sgn_i = vec![0i8; ch_count];
    let mut c1_i = vec![0i8; ch_count];
    let mut m_i = vec![0i8; ch_count];
    let mut sgn = vec![0f32; ch_count];
    let mut c1 = vec![0f32; ch_count];
    let mut mf = vec![0f32; ch_count];
    let mut scale = vec![0f32; ch_count];
    for ch in 0..ch_count {
        let c0 = bits[ch * 4] as i32;
        let c1b = bits[ch * 4 + 1] as i32;
        let c2 = bits[ch * 4 + 2] as i32;
        let c3 = bits[ch * 4 + 3] as i32;
        let m = c2 + 2 * c3;
        let sg = 1 - 2 * c0;
        let es = 1 - 2 * c1b;
        sgn_i[ch] = sg as i8;
        c1_i[ch] = c1b as i8;
        m_i[ch] = m as i8;
        sgn[ch] = sg as f32;
        c1[ch] = c1b as f32;
        mf[ch] = m as f32;
        scale[ch] = 2f32.powi(es * m);
    }
    (sgn_i, c1_i, m_i, sgn, c1, mf, scale)
}

impl HypercubeNet {
    /// Батчевый STE-BPTT режима 1 (p=1, произвольный q).
    pub fn bptt_batch(
        &self, bits: &[u8], vs: &[i8], ys: &[f32], act_floor: f32,
    ) -> Result<(f64, Vec<f32>), String> {
        if self.p != 1 {
            return Err("bptt_batch рассчитан на p=1".into());
        }
        if bits.len() != self.n * self.d * 4 {
            return Err("неверная длина bits".into());
        }
        let p_count = vs.len();
        let q = self.q;
        if ys.len() != p_count * q {
            return Err("неверная длина ys".into());
        }
        let n = self.n;
        let d = self.d;
        let ch_count = n * d;
        let (sgn_i, c1_i, m_i, sgn, c1, mf, scale) = channel_params(bits, ch_count);

        let mut x = vec![0i8; p_count * n];
        let mut u = vec![0i8; p_count * n];
        for p in 0..p_count {
            u[p * n + self.inputs[0]] = vs[p];
        }
        let mut caches: Vec<CacheBatch> = Vec::with_capacity(self.period);
        for _tick in 0..self.period {
            let mut xt = vec![0i8; p_count * n];
            for idx in 0..p_count * n {
                xt[idx] = clip8_i32(x[idx] as i32 + u[idx] as i32);
            }
            let mut pre = vec![0f32; p_count * n * d];
            let mut s_acc = vec![0i32; p_count * n];
            for p in 0..p_count {
                let pbase = p * n;
                let pre_base = p * n * d;
                for j in 0..n {
                    let xtj = xt[pbase + j] as i32;
                    let chbase = j * d;
                    for k in 0..d {
                        let ch = chbase + k;
                        let m = m_i[ch] as i32;
                        let pre_i = if c1_i[ch] == 0 { xtj << m } else { xtj >> m };
                        pre[pre_base + ch] = pre_i as f32;
                        let a_i = clip8_i32(sgn_i[ch] as i32 * pre_i);
                        s_acc[pbase + (j ^ (1usize << k))] += a_i as i32;
                    }
                }
            }
            let mut s_cache = vec![0f32; p_count * n];
            let mut next_x = vec![0i8; p_count * n];
            for idx in 0..p_count * n {
                let z = s_acc[idx].clamp(-128, 127);
                s_cache[idx] = z as f32;
                next_x[idx] = act8_i32(z);
            }
            caches.push(CacheBatch { pre, s: s_cache });
            x = next_x;
            u.fill(0);
        }

        let mut out = vec![0f32; p_count * q];
        for p in 0..p_count {
            for oj in 0..q {
                out[p * q + oj] = x[p * n + self.outputs[oj]] as f32;
            }
        }
        let denom = (p_count * q) as f64;
        let mut loss = 0.0f64;
        let mut diff = vec![0f32; p_count * q];
        for idx in 0..p_count * q {
            let df = out[idx] - ys[idx];
            diff[idx] = df;
            loss += (df as f64) * (df as f64);
        }
        loss /= denom;

        let mut gx = vec![0f32; p_count * n];
        for p in 0..p_count {
            for oj in 0..q {
                gx[p * n + self.outputs[oj]] += 2.0 * diff[p * q + oj] / denom as f32;
            }
        }
        let mut grad = vec![0f32; ch_count * 4];
        for cache in caches.iter().rev() {
            let mut gs = vec![0f32; p_count * n];
            for idx in 0..p_count * n {
                let a = cache.s[idx].abs().max(act_floor) / 64.0;
                gs[idx] = gx[idx] * a;
            }
            let mut new_gx = vec![0f32; p_count * n];
            for p in 0..p_count {
                let pbase = p * n;
                let pre_base = p * n * d;
                for j in 0..n {
                    for k in 0..d {
                        let ch = j * d + k;
                        let target = j ^ (1usize << k);
                        let da = gs[pbase + target];
                        if da == 0.0 {
                            continue;
                        }
                        let pr = cache.pre[pre_base + ch];
                        let raw_a = sgn[ch] * pr;
                        let gi = ch * 4;
                        grad[gi] += -2.0 * pr * da;
                        grad[gi + 1] += -2.0 * mf[ch] * LN2 * raw_a * da;
                        grad[gi + 2] += (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                        grad[gi + 3] += 2.0 * (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                        new_gx[pbase + j] += da * sgn[ch] * scale[ch];
                    }
                }
            }
            gx = new_gx;
        }
        Ok((loss, grad))
    }

    /// Батчевый STE-BPTT режима 2: B нет, коды одни; P входов, count выходов.
    /// Возвращает MSE по всем выходам и градиент по 4nd битам (как master).
    pub fn bptt_periodic_batch(
        &self, codes: &[u8], vs: &[i8], ys: &[f32], count: usize, act_floor: f32,
        weights: Option<&[f32]>,
    ) -> Result<(f64, Vec<f32>), String> {
        let ch_count = self.n * self.d;
        if codes.len() != ch_count {
            return Err("неверная длина codes".into());
        }
        if vs.len() % self.p != 0 {
            return Err("длина vs должна быть кратна p".into());
        }
        let p_count = vs.len() / self.p;
        let q = self.q;
        if ys.len() != p_count * count * q {
            return Err("неверная длина ys".into());
        }
        if let Some(w) = weights {
            if w.len() != ys.len() {
                return Err("неверная длина weights".into());
            }
        }
        if count == 0 || p_count == 0 {
            return Err("нужны непустые vs и count".into());
        }
        let n = self.n;
        let d = self.d;
        let bits = HypercubeNet::code_bits_static(codes);
        let (sgn_i, c1_i, m_i, sgn, c1, mf, scale) = channel_params(&bits, ch_count);
        let t_len = self.delay + (count - 1) * self.period;
        // Cache pre/s для каждого примера и такта.
        let mut pre_all = vec![0f32; p_count * t_len * ch_count];
        let mut s_all = vec![0f32; p_count * t_len * n];
        let mut gx = vec![0f32; p_count * (t_len + 1) * n];
        let mut x = vec![0i8; n];
        let mut u = vec![0i8; n];
        let mut xt = vec![0i8; n];
        let mut s_acc = vec![0i32; n];
        let mut next = vec![0i8; n];
        let denom = match weights {
            Some(w) => w.iter().map(|&v| v as f64).sum::<f64>().max(1e-12),
            None => (p_count * count * q) as f64,
        };
        let mut loss = 0.0f64;
        let mut diff_out = vec![0f32; p_count * count * q];
        for pi in 0..p_count {
            x.fill(0);
            for t in 0..=t_len {
                if t >= self.delay && (t - self.delay) % self.period == 0 {
                    let k_out = (t - self.delay) / self.period;
                    if k_out < count {
                        for oj in 0..q {
                            let o = self.outputs[oj];
                            let y_idx = (pi * count + k_out) * q + oj;
                            let wi = weights.map(|w| w[y_idx]).unwrap_or(1.0);
                            if wi == 0.0 {
                                continue;
                            }
                            let diff = x[o] as f32 - ys[y_idx];
                            diff_out[y_idx] = diff;
                            loss += wi as f64 * (diff as f64) * (diff as f64);
                            gx[(pi * (t_len + 1) + t) * n + o] +=
                                2.0 * wi * diff / denom as f32;
                        }
                    }
                }
                if t == t_len {
                    break;
                }
                u.fill(0);
                if t == 0 {
                    for j in 0..self.p {
                        u[self.inputs[j]] = vs[pi * self.p + j];
                    }
                }
                for i in 0..n {
                    xt[i] = clip8_i32(x[i] as i32 + u[i] as i32);
                }
                s_acc.fill(0);
                let pre_base = (pi * t_len + t) * ch_count;
                for j in 0..n {
                    let xtj = xt[j] as i32;
                    for k in 0..d {
                        let ch = j * d + k;
                        let m = m_i[ch] as i32;
                        let pre_i = if c1_i[ch] == 0 { xtj << m } else { xtj >> m };
                        pre_all[pre_base + ch] = pre_i as f32;
                        let a = clip8_i32(sgn_i[ch] as i32 * pre_i);
                        s_acc[j ^ (1usize << k)] += a as i32;
                    }
                }
                let cs_base = (pi * t_len + t) * n;
                for i in 0..n {
                    let z = s_acc[i].clamp(-128, 127);
                    s_all[cs_base + i] = z as f32;
                    next[i] = act8_i32(z);
                }
                x.copy_from_slice(&next);
            }
        }
        loss /= denom;
        let mut grad = vec![0f32; ch_count * 4];
        for pi in 0..p_count {
            for t in (1..=t_len).rev() {
                let cs_base = (pi * t_len + t - 1) * n;
                let pre_base = (pi * t_len + t - 1) * ch_count;
                let gx_t = &gx[(pi * (t_len + 1) + t) * n..(pi * (t_len + 1) + t + 1) * n];
                let mut gs = vec![0f32; n];
                for i in 0..n {
                    let a = s_all[cs_base + i].abs().max(act_floor) / 64.0;
                    gs[i] = gx_t[i] * a;
                }
                let gx_prev_base = (pi * (t_len + 1) + t - 1) * n;
                for j in 0..n {
                    for k in 0..d {
                        let ch = j * d + k;
                        let target = j ^ (1usize << k);
                        let da = gs[target];
                        if da == 0.0 {
                            continue;
                        }
                        let pr = pre_all[pre_base + ch];
                        let raw_a = sgn[ch] * pr;
                        let gi = ch * 4;
                        grad[gi] += -2.0 * pr * da;
                        grad[gi + 1] += -2.0 * mf[ch] * LN2 * raw_a * da;
                        grad[gi + 2] += (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                        grad[gi + 3] += 2.0 * (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                        gx[gx_prev_base + j] += da * sgn[ch] * scale[ch];
                    }
                }
                for j in 0..n {
                    gx[gx_prev_base + j] = gx[gx_prev_base + j].clamp(-1.0e4, 1.0e4);
                }
            }
        }
        for g in grad.iter_mut() {
            *g = g.clamp(-1.0e6, 1.0e6);
        }
        Ok((loss, grad))
    }

    /// Батчевый STE-BPTT режима 3 по кодам (n,d): один поток vs (K*p), цели ys (K*q).
    pub fn bptt_stream_batch(
        &self, codes: &[u8], vs: &[i8], ys: &[f32], act_floor: f32,
        weights: Option<&[f32]>,
    ) -> Result<(f64, Vec<f32>), String> {
        let ch_count = self.n * self.d;
        if codes.len() != ch_count {
            return Err("неверная длина codes".into());
        }
        if vs.len() % self.p != 0 {
            return Err("длина vs должна быть кратна p".into());
        }
        let k_count = vs.len() / self.p;
        let q = self.q;
        if k_count == 0 || ys.len() != k_count * q {
            return Err("неверные длины vs/ys".into());
        }
        if let Some(w) = weights {
            if w.len() != k_count * q {
                return Err("неверная длина weights".into());
            }
        }
        let n = self.n;
        let d = self.d;
        let bits = HypercubeNet::code_bits_static(codes);
        let (sgn_i, c1_i, m_i, sgn, c1, mf, scale) = channel_params(&bits, ch_count);
        let t_len = self.delay + (k_count - 1) * self.period;
        let mut pre_all = vec![0f32; t_len * ch_count];
        let mut s_all = vec![0f32; t_len * n];
        let mut gx = vec![0f32; (t_len + 1) * n];
        let mut x = vec![0i8; n];
        let mut u = vec![0i8; n];
        let mut xt = vec![0i8; n];
        let mut s_acc = vec![0i32; n];
        let mut next = vec![0i8; n];
        let denom = match weights {
            Some(w) => w.iter().map(|&v| v as f64).sum::<f64>().max(1e-12),
            None => (k_count * q) as f64,
        };
        let mut loss = 0.0f64;
        for t in 0..=t_len {
            if t >= self.delay && (t - self.delay) % self.period == 0 {
                let k_out = (t - self.delay) / self.period;
                if k_out < k_count {
                    for oj in 0..q {
                        let o = self.outputs[oj];
                        let y_idx = k_out * q + oj;
                        let wi = weights.map(|w| w[y_idx]).unwrap_or(1.0);
                        if wi == 0.0 {
                            continue;
                        }
                        let diff = x[o] as f32 - ys[y_idx];
                        loss += wi as f64 * (diff as f64) * (diff as f64);
                        gx[t * n + o] += 2.0 * wi * diff / denom as f32;
                    }
                }
            }
            if t == t_len {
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
            for i in 0..n {
                xt[i] = clip8_i32(x[i] as i32 + u[i] as i32);
            }
            s_acc.fill(0);
            let pre_base = t * ch_count;
            for j in 0..n {
                let xtj = xt[j] as i32;
                for kk in 0..d {
                    let ch = j * d + kk;
                    let m = m_i[ch] as i32;
                    let pre_i = if c1_i[ch] == 0 { xtj << m } else { xtj >> m };
                    pre_all[pre_base + ch] = pre_i as f32;
                    let a = clip8_i32(sgn_i[ch] as i32 * pre_i);
                    s_acc[j ^ (1usize << kk)] += a as i32;
                }
            }
            let cs_base = t * n;
            for i in 0..n {
                let z = s_acc[i].clamp(-128, 127);
                s_all[cs_base + i] = z as f32;
                next[i] = act8_i32(z);
            }
            x.copy_from_slice(&next);
        }
        loss /= denom;
        let mut grad = vec![0f32; ch_count * 4];
        for t in (1..=t_len).rev() {
            let cs_base = (t - 1) * n;
            let pre_base = (t - 1) * ch_count;
            let gx_t = &gx[t * n..(t + 1) * n];
            let mut gs = vec![0f32; n];
            for i in 0..n {
                let a = s_all[cs_base + i].abs().max(act_floor) / 64.0;
                gs[i] = gx_t[i] * a;
            }
            let gx_prev_base = (t - 1) * n;
            for j in 0..n {
                for kk in 0..d {
                    let ch = j * d + kk;
                    let target = j ^ (1usize << kk);
                    let da = gs[target];
                    if da == 0.0 {
                        continue;
                    }
                    let pr = pre_all[pre_base + ch];
                    let raw_a = sgn[ch] * pr;
                    let gi = ch * 4;
                    grad[gi] += -2.0 * pr * da;
                    grad[gi + 1] += -2.0 * mf[ch] * LN2 * raw_a * da;
                    grad[gi + 2] += (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                    grad[gi + 3] += 2.0 * (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                    gx[gx_prev_base + j] += da * sgn[ch] * scale[ch];
                }
            }
            for j in 0..n {
                gx[gx_prev_base + j] = gx[gx_prev_base + j].clamp(-1.0e4, 1.0e4);
            }
        }
        for g in grad.iter_mut() {
            *g = g.clamp(-1.0e6, 1.0e6);
        }
        Ok((loss, grad))
    }

    fn forward_sched(&self, u_by: &[Vec<i8>]) -> Result<(Vec<Vec<i8>>, Vec<CacheSingle>), String> {
        let n = self.n;
        let d = self.d;
        let ch_count = n * d;
        let bits = self.bits();
        let (sgn_i, c1_i, m_i, sgn, c1, mf, scale) = channel_params(&bits, ch_count);
        let _ = (sgn, c1, mf, scale);
        let mut x = vec![0i8; n];
        let mut xs = vec![x.clone()];
        let mut caches = Vec::with_capacity(u_by.len());
        for u in u_by {
            if u.len() != n {
                return Err("неверная длина u".into());
            }
            let mut xt = vec![0i8; n];
            for i in 0..n {
                xt[i] = clip8_i32(x[i] as i32 + u[i] as i32);
            }
            let mut pre = vec![0f32; ch_count];
            let mut s_acc = vec![0i32; n];
            for j in 0..n {
                let xtj = xt[j] as i32;
                for k in 0..d {
                    let ch = j * d + k;
                    let m = m_i[ch] as i32;
                    let pre_i = if c1_i[ch] == 0 { xtj << m } else { xtj >> m };
                    pre[ch] = pre_i as f32;
                    let a = clip8_i32(sgn_i[ch] as i32 * pre_i);
                    s_acc[j ^ (1usize << k)] += a as i32;
                }
            }
            let mut s_cache = vec![0f32; n];
            let mut next_x = vec![0i8; n];
            for i in 0..n {
                let z = s_acc[i].clamp(-128, 127);
                s_cache[i] = z as f32;
                next_x[i] = act8_i32(z);
            }
            caches.push(CacheSingle { pre, s: s_cache });
            x = next_x;
            xs.push(x.clone());
        }
        Ok((xs, caches))
    }

    fn loss_sched_data(&self, u_by: &[Vec<i8>], outs: &[(usize, Vec<f32>)]) -> Result<f64, String> {
        if outs.is_empty() {
            return Err("пустое расписание".into());
        }
        let (xs, _) = self.forward_sched(u_by)?;
        let k_out = outs.len();
        let q = self.q;
        let mut total = 0.0f64;
        for (t, y) in outs {
            if *t >= xs.len() || y.len() != q {
                return Err("неверное расписание".into());
            }
            for (oj, &o) in self.outputs.iter().enumerate() {
                let df = xs[*t][o] as f64 - y[oj] as f64;
                total += df * df / (k_out * q) as f64;
            }
        }
        Ok(total)
    }

    pub fn bptt_sched(&self, u_by: &[Vec<i8>], outs: &[(usize, Vec<f32>)]) -> Result<(f64, Vec<f32>), String> {
        if outs.is_empty() {
            return Err("пустое расписание".into());
        }
        let (xs, caches) = self.forward_sched(u_by)?;
        let t_len = u_by.len();
        let k_out = outs.len();
        let q = self.q;
        let n = self.n;
        let d = self.d;
        let ch_count = n * d;
        let mut gx = vec![vec![0f32; n]; t_len + 1];
        let mut loss = 0.0f64;
        for (t, y) in outs {
            if *t > t_len || y.len() != q {
                return Err("неверное расписание".into());
            }
            for (oj, &o) in self.outputs.iter().enumerate() {
                let df = xs[*t][o] as f64 - y[oj] as f64;
                loss += df * df / (k_out * q) as f64;
                gx[*t][o] += (2.0 * df / (k_out * q) as f64) as f32;
            }
        }
        let bits = self.bits();
        let (_sgn_i, _c1_i, _m_i, sgn, c1, mf, scale) = channel_params(&bits, ch_count);
        let mut grad = vec![0f32; ch_count * 4];
        for t in (1..=t_len).rev() {
            let cache = &caches[t - 1];
            let mut g = vec![0f32; n];
            for i in 0..n {
                g[i] = gx[t][i] * cache.s[i].abs() / 64.0;
            }
            for j in 0..n {
                for k in 0..d {
                    let ch = j * d + k;
                    let target = j ^ (1usize << k);
                    let da = g[target];
                    if da == 0.0 {
                        continue;
                    }
                    let pr = cache.pre[ch];
                    let raw_a = sgn[ch] * pr;
                    let gi = ch * 4;
                    grad[gi] += -2.0 * pr * da;
                    grad[gi + 1] += -2.0 * mf[ch] * LN2 * raw_a * da;
                    grad[gi + 2] += (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                    grad[gi + 3] += 2.0 * (1.0 - 2.0 * c1[ch]) * LN2 * raw_a * da;
                    gx[t - 1][j] += da * sgn[ch] * scale[ch];
                }
            }
        }
        Ok((loss, grad))
    }

    pub fn step_bits<F, G>(
        &mut self, grad: &[f32], mut loss_fn: F, mut loss_batch_fn: Option<G>,
        topk: usize, passes: usize,
    ) -> Result<f64, String>
    where
        F: FnMut(&HypercubeNet) -> f64,
        G: FnMut(&HypercubeNet, &[Vec<u8>]) -> Vec<f64>,
    {
        let m_len = self.master.len();
        if grad.len() != m_len {
            return Err("неверная длина grad".into());
        }
        self.adam_t += 1;
        let t = self.adam_t as f64;
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let mut mhat = vec![0f32; m_len];
        let mut rms = vec![0f32; m_len];
        for i in 0..m_len {
            let g = grad[i] as f64;
            let m = b1 * self.adam_m[i] as f64 + (1.0 - b1) * g;
            let v = b2 * self.adam_v[i] as f64 + (1.0 - b2) * g * g;
            self.adam_m[i] = m as f32;
            self.adam_v[i] = v as f32;
            mhat[i] = (m / (1.0 - b1.powf(t))) as f32;
            rms[i] = ((v / (1.0 - b2.powf(t))).sqrt() + 1e-8) as f32;
        }
        let mut base = loss_fn(self);
        for _ in 0..passes {
            let mut idx = Vec::new();
            for ch in 0..self.n * self.d {
                for b in 0..4 {
                    let flat = ch * 4 + b;
                    let bit = self.master[flat] > 0.0;
                    let desired = mhat[flat] < 0.0;
                    if bit != desired && self.veto[flat] <= 0 {
                        idx.push(flat);
                    }
                }
            }
            if idx.is_empty() {
                break;
            }
            idx.sort_unstable_by(|&a, &b| {
                let sa = mhat[a].abs() / rms[a];
                let sb = mhat[b].abs() / rms[b];
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.truncate(topk.max(1));
            let mut best_loss = base;
            let mut best_choice: Option<usize> = None;
            if let Some(ref mut lfn) = loss_batch_fn {
                let cur = self.weights().to_vec();
                let mut cands = Vec::with_capacity(idx.len());
                for &flat in &idx {
                    let mut c = cur.clone();
                    let ch = flat / 4;
                    let b = flat % 4;
                    c[ch] ^= 1u8 << b;
                    cands.push(c);
                }
                let losses = lfn(self, &cands);
                let mut r = 0usize;
                for j in 1..losses.len() {
                    if losses[j] < losses[r] {
                        r = j;
                    }
                }
                if losses[r] < best_loss - 1e-12 {
                    best_loss = losses[r];
                    best_choice = Some(idx[r]);
                }
            } else {
                for &flat in &idx {
                    self.master[flat] = -self.master[flat];
                    self.sync_codes_from_master();
                    let val = loss_fn(self);
                    self.master[flat] = -self.master[flat];
                    self.sync_codes_from_master();
                    if val < best_loss - 1e-12 {
                        best_loss = val;
                        best_choice = Some(flat);
                    }
                }
            }
            if let Some(flat) = best_choice {
                self.master[flat] = -self.master[flat];
                self.adam_m[flat] = 0.0;
                self.adam_v[flat] = 0.0;
                self.sync_codes_from_master();
                base = best_loss;
            } else {
                for &flat in &idx {
                    self.veto[flat] = 5;
                }
                break;
            }
        }
        for v in self.master.iter_mut() {
            *v = if *v > 0.0 { 1.0 } else { -1.0 };
        }
        self.sync_codes_from_master();
        for v in self.veto.iter_mut() {
            *v = (*v - 1).max(0);
        }
        Ok(base)
    }

    pub fn fit(
        &mut self, vs: &[i8], ys: &[f32], epochs: usize, _lr: f32, delay: Option<usize>,
    ) -> Result<f64, String> {
        if vs.len() % self.p != 0 || ys.len() % self.q != 0 {
            return Err("неверная длина vs/ys".into());
        }
        let k_out = vs.len() / self.p;
        if ys.len() / self.q != k_out || k_out == 0 {
            return Err("неверная длина vs/ys".into());
        }
        let m_delay = delay.unwrap_or(self.delay);
        let t_len = m_delay + (k_out - 1) * self.period;
        let zero = vec![0i8; self.n];
        let mut u_by = vec![zero.clone(); t_len];
        for k in 0..k_out {
            u_by[k * self.period] = self.make_u(&vs[k * self.p..(k + 1) * self.p])?;
        }
        let mut outs = Vec::with_capacity(k_out);
        for k in 0..k_out {
            outs.push((m_delay + k * self.period,
                       ys[k * self.q..(k + 1) * self.q].to_vec()));
        }
        let mut loss = 0.0f64;
        for _ in 0..epochs {
            let (_, grad) = self.bptt_sched(&u_by, &outs)?;
            loss = self.step_bits(
                &grad,
                |net| net.loss_sched_data(&u_by, &outs).unwrap_or(f64::INFINITY),
                None::<fn(&HypercubeNet, &[Vec<u8>]) -> Vec<f64>>,
                32, 4,
            )?;
        }
        Ok(loss)
    }

    pub fn fit_periodic(
        &mut self, v: &[i8], ys: &[f32], epochs: usize, _lr: f32, delay: Option<usize>,
    ) -> Result<f64, String> {
        if ys.len() % self.q != 0 {
            return Err("неверная длина ys".into());
        }
        let k_out = ys.len() / self.q;
        if k_out == 0 {
            return Err("нет целей".into());
        }
        let m_delay = delay.unwrap_or(self.delay);
        let t_len = m_delay + (k_out - 1) * self.period;
        let zero = vec![0i8; self.n];
        let mut u_by = vec![zero; t_len];
        u_by[0] = self.make_u(v)?;
        let mut outs = Vec::with_capacity(k_out);
        for k in 0..k_out {
            outs.push((m_delay + k * self.period,
                       ys[k * self.q..(k + 1) * self.q].to_vec()));
        }
        let mut loss = 0.0f64;
        for _ in 0..epochs {
            let (_, grad) = self.bptt_sched(&u_by, &outs)?;
            loss = self.step_bits(
                &grad,
                |net| net.loss_sched_data(&u_by, &outs).unwrap_or(f64::INFINITY),
                None::<fn(&HypercubeNet, &[Vec<u8>]) -> Vec<f64>>,
                32, 4,
            )?;
        }
        Ok(loss)
    }

    pub fn fit_mode1(
        &mut self, vs: &[i8], ys: &[f32], epochs: usize, _lr: f32,
        cal: Option<(&[i8], &[f32])>,
    ) -> Result<f64, String> {
        if self.p != 1 || self.q != 1 {
            return Err("fit_mode1 рассчитан на p=q=1".into());
        }
        if vs.is_empty() || vs.len() != ys.len() {
            return Err("нужны непустые vs/ys одинаковой длины".into());
        }
        let (cal_v, cal_y) = match cal {
            Some((v, y)) => (v.to_vec(), y.to_vec()),
            None => (vs.to_vec(), ys.to_vec()),
        };
        if cal_v.len() != cal_y.len() || cal_v.is_empty() {
            return Err("неверная калибровочная выборка".into());
        }
        let mut loss = 0.0f64;
        for _ in 0..epochs {
            let bits = self.bits();
            let (_, grad) = self.bptt_batch(&bits, vs, ys, 0.0)?;
            let cal_v_ref = &cal_v;
            let cal_y_ref = &cal_y;
            let mut loss_fn = |net: &HypercubeNet| -> f64 {
                net.loss_code(net.weights(), cal_v_ref, cal_y_ref).unwrap_or(f64::INFINITY)
            };
            let mut loss_batch_fn = |net: &HypercubeNet, cands: &[Vec<u8>]| -> Vec<f64> {
                let mut flat = Vec::with_capacity(cands.len() * net.n * net.d);
                for c in cands {
                    flat.extend_from_slice(c);
                }
                net.loss_codes_batch(&flat, cands.len(), cal_v_ref, cal_y_ref)
                    .unwrap_or_else(|_| vec![f64::INFINITY; cands.len()])
            };
            loss = self.step_bits(
                &grad, &mut loss_fn, Some(&mut loss_batch_fn), 32, 4,
            )?;
        }
        Ok(loss)
    }

    pub fn ste_descent(
        &mut self, vs: &[i8], ys: &[f32], max_steps: usize, top: usize,
        batch: Option<usize>, _chunk: usize, seed: u64, act_floor: f32,
        tau_init: f64, patience: usize, tol: f64, verbose: bool,
    ) -> Result<(f64, usize), String> {
        if self.p != 1 {
            return Err("ste_descent рассчитан на p=1".into());
        }
        let p_count = vs.len();
        if ys.len() != p_count * self.q {
            return Err("неверная длина ys".into());
        }
        let mut rng = Rng::new(seed);
        let (gv, gy) = match batch {
            Some(b) if b < p_count => {
                let mut idx: Vec<usize> = (0..p_count).collect();
                rng.shuffle(&mut idx);
                idx.truncate(b);
                let mut gv = Vec::with_capacity(b);
                let mut gy = Vec::with_capacity(b * self.q);
                for &i in &idx {
                    gv.push(vs[i]);
                    gy.extend_from_slice(&ys[i * self.q..(i + 1) * self.q]);
                }
                (gv, gy)
            }
            _ => (vs.to_vec(), ys.to_vec()),
        };
        let mut codes = self.weights().to_vec();
        let mut base = self.loss_code(&codes, vs, ys)?;
        let mut moves = 0usize;
        let mut bad = 0usize;
        let mut tau = tau_init;
        let ch_count = self.n * self.d;
        for _ in 0..max_steps {
            let bits = HypercubeNet::code_bits_static(&codes);
            let (_, grad) = self.bptt_batch(&bits, &gv, &gy, act_floor)?;
            let mut nz = Vec::new();
            for idx in 0..ch_count * 4 {
                let score = grad[idx] * (2.0 * bits[idx] as f32 - 1.0);
                if score > 0.0 {
                    nz.push((idx, score as f64));
                }
            }
            if nz.is_empty() {
                break;
            }
            let mut zz: Vec<(usize, f64)> = nz.into_iter().map(|(idx, sc)| {
                (idx, sc / tau.max(1e-6) + rng.gumbel())
            }).collect();
            zz.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let k = top.min(zz.len());
            let mut cands = Vec::with_capacity(k);
            let mut keys = Vec::with_capacity(k);
            for &(idx, _) in &zz[..k] {
                let mut cc = codes.clone();
                let ch = idx / 4;
                let b = idx % 4;
                cc[ch] ^= 1u8 << b;
                cands.push(cc);
                keys.push(idx);
            }
            let flat_codes = cands.concat();
            let losses = self.loss_codes_batch(&flat_codes, cands.len(), vs, ys)?;
            let mut j = 0usize;
            for i in 1..losses.len() {
                if losses[i] < losses[j] {
                    j = i;
                }
            }
            if losses[j] >= base - tol {
                bad += 1;
                if bad >= patience {
                    break;
                }
                tau = (tau * 0.5).max(0.1);
                continue;
            }
            codes = cands[j].clone();
            base = losses[j];
            moves += 1;
            bad = 0;
            if verbose && moves % 10 == 0 {
                println!("  ste move {moves}: cal {:.4}", base.sqrt());
            }
        }
        self.set_masters_from_codes(&codes)?;
        Ok((base, moves))
    }

    pub fn refine_pairs(
        &mut self, vs: &[i8], ys: &[f32], max_moves: usize, _chunk: usize, tol: f64,
    ) -> Result<(f64, Vec<Vec<(usize, usize, usize)>>), String> {
        if self.p != 1 {
            return Err("refine_pairs рассчитан на p=1".into());
        }
        if ys.len() != vs.len() * self.q {
            return Err("неверная длина ys".into());
        }
        let bits: Vec<(usize, usize, usize)> = (0..self.n)
            .flat_map(|i| (0..self.d).flat_map(move |k| (0..4).map(move |b| (i, k, b))))
            .collect();
        let mut pairs = Vec::new();
        for i in 0..bits.len() {
            for j in i + 1..bits.len() {
                pairs.push((bits[i], bits[j]));
            }
        }
        let mut codes = self.weights().to_vec();
        let mut base = self.loss_code(&codes, vs, ys)?;
        let mut moves = Vec::new();
        for _ in 0..max_moves {
            let mut cands = Vec::with_capacity(bits.len() + pairs.len());
            let mut desc: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(bits.len() + pairs.len());
            for &(i, k, b) in &bits {
                let mut c = codes.clone();
                c[i * self.d + k] ^= 1u8 << b;
                cands.push(c);
                desc.push(vec![(i, k, b)]);
            }
            for &(a, b_pair) in &pairs {
                let mut c = codes.clone();
                let (i1, k1, b1) = a;
                let (i2, k2, b2) = b_pair;
                c[i1 * self.d + k1] ^= 1u8 << b1;
                c[i2 * self.d + k2] ^= 1u8 << b2;
                cands.push(c);
                desc.push(vec![a, b_pair]);
            }
            let flat_codes = cands.concat();
            let losses = self.loss_codes_batch(&flat_codes, cands.len(), vs, ys)?;
            let mut j = 0usize;
            for i in 1..losses.len() {
                if losses[i] < losses[j] {
                    j = i;
                }
            }
            if losses[j] >= base - tol {
                break;
            }
            for &(i, k, b) in &desc[j] {
                codes[i * self.d + k] ^= 1u8 << b;
            }
            base = losses[j];
            moves.push(desc[j].clone());
        }
        self.set_masters_from_codes(&codes)?;
        Ok((base, moves))
    }

    fn tr_refine(
        &self, codes: &[u8], vs: &[i8], ys: &[f32], steps: usize,
        budgets: &[usize], act_floor: f32, tol: f64,
    ) -> Result<Vec<u8>, String> {
        let mut codes = codes.to_vec();
        let mut base = self.loss_code(&codes, vs, ys)?;
        let ch_count = self.n * self.d;
        for _ in 0..steps {
            let bits = HypercubeNet::code_bits_static(&codes);
            let (_, grad) = self.bptt_batch(&bits, vs, ys, act_floor)?;
            let mut score = vec![0f32; ch_count * 4];
            for idx in 0..ch_count * 4 {
                score[idx] = grad[idx] * (2.0 * bits[idx] as f32 - 1.0);
            }
            let mut pos: Vec<usize> = (0..score.len()).filter(|&i| score[i] > 0.0).collect();
            if pos.is_empty() {
                break;
            }
            pos.sort_unstable_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap_or(std::cmp::Ordering::Equal));
            let mut cands: Vec<Vec<u8>> = Vec::new();
            let mut seen: Vec<usize> = Vec::new();
            for &q in budgets {
                let q = q.min(pos.len());
                if q == 0 || seen.contains(&q) {
                    continue;
                }
                seen.push(q);
                let mut cc = codes.clone();
                for &t in &pos[..q] {
                    let ch = t / 4;
                    let b = t % 4;
                    cc[ch] ^= 1u8 << b;
                }
                cands.push(cc);
            }
            let mut gain = vec![0f32; ch_count];
            for ch in 0..ch_count {
                for b in 0..4 {
                    gain[ch] += score[ch * 4 + b].max(0.0);
                }
            }
            let mut best_ch = 0usize;
            for ch in 1..ch_count {
                if gain[ch] > gain[best_ch] {
                    best_ch = ch;
                }
            }
            let mut any = false;
            let mut cc = codes.clone();
            for b in 0..4 {
                if score[best_ch * 4 + b] > 0.0 {
                    cc[best_ch] ^= 1u8 << b;
                    any = true;
                }
            }
            if any {
                cands.push(cc);
            }
            if cands.is_empty() {
                break;
            }
            let flat_codes = cands.concat();
            let losses = self.loss_codes_batch(&flat_codes, cands.len(), vs, ys)?;
            let mut j = 0usize;
            for i in 1..losses.len() {
                if losses[i] < losses[j] {
                    j = i;
                }
            }
            if losses[j] >= base - tol {
                break;
            }
            codes = cands[j].clone();
            base = losses[j];
        }
        Ok(codes)
    }

    fn validate_code(
        &self, code: &[u8], val: Option<(&[i8], &[f32])>,
        ev: &[i8], ey: &[f32],
    ) -> Result<f64, String> {
        match val {
            Some((vv, vy)) => self.rmse_code(code, vv, vy),
            None => self.loss_code(code, ev, ey),
        }
    }

    pub fn memetic_ga(
        &mut self, vs: &[i8], ys: &[f32], val: Option<(&[i8], &[f32])>, cfg: &GaConfig,
    ) -> Result<(f64, Vec<u8>), String> {
        if self.p != 1 {
            return Err("memetic_ga рассчитан на p=1".into());
        }
        if cfg.pop < 2 {
            return Err("нужно pop >= 2".into());
        }
        if vs.is_empty() || ys.len() != vs.len() * self.q {
            return Err("нужны непустые vs и ys одинаковой длины".into());
        }
        let n_total = vs.len();
        let q = self.q;
        if let Some((vv, vy)) = val {
            if vv.is_empty() || vy.len() != vv.len() * q {
                return Err("неверная валидационная выборка".into());
            }
        }
        let mut rng = Rng::new(cfg.seed);
        let mut srng = Rng::new(cfg.seed.wrapping_add(1));
        let ns = cfg.screen_size.max(1).min(n_total);
        let ne = cfg.eval_size.max(1).min(n_total);
        let mut perm_s: Vec<usize> = (0..n_total).collect();
        srng.shuffle(&mut perm_s);
        let s_idx = &perm_s[..ns];
        let mut perm_e: Vec<usize> = (0..n_total).collect();
        srng.shuffle(&mut perm_e);
        let e_idx = &perm_e[..ne];
        let mut sv = Vec::with_capacity(ns);
        let mut sy = Vec::with_capacity(ns * q);
        for &i in s_idx {
            sv.push(vs[i]);
            sy.extend_from_slice(&ys[i * q..(i + 1) * q]);
        }
        let mut ev = Vec::with_capacity(ne);
        let mut ey = Vec::with_capacity(ne * q);
        for &i in e_idx {
            ev.push(vs[i]);
            ey.extend_from_slice(&ys[i * q..(i + 1) * q]);
        }

        let ch_count = self.n * self.d;
        let mut gen_rng = Rng::new(cfg.seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(17));
        let mut codes: Vec<Vec<u8>> = Vec::with_capacity(cfg.pop);
        for _ in 0..cfg.pop {
            codes.push((0..ch_count).map(|_| gen_rng.range_usize(16) as u8).collect());
        }
        codes[0] = self.weights().to_vec();
        if cfg.pop > 1 {
            codes[1] = vec![0u8; ch_count];
        }
        let mut best_codes = codes[0].clone();
        let mut best_score = match val {
            Some((vv, vy)) => self.rmse_code(&best_codes, vv, vy)?,
            None => self.loss_code(&best_codes, &ev, &ey)?,
        };
        let mut no_improve = 0usize;
        let n_elite = cfg.elite.min(cfg.pop - 1);
        let n_imm = cfg.immigrants.min(cfg.pop - n_elite);
        let n_local = cfg.local_top.min(cfg.pop - n_elite);

        let eval_codes_set = |net: &HypercubeNet, set: &[Vec<u8>], vv: &[i8], yy: &[f32]| -> Result<Vec<f64>, String> {
            let flat: Vec<u8> = set.concat();
            net.loss_codes_batch(&flat, set.len(), vv, yy)
        };

        for gen in 0..cfg.generations {
            let losses = eval_codes_set(self, &codes, &sv, &sy)?;
            let mut order: Vec<usize> = (0..cfg.pop).collect();
            order.sort_unstable_by(|&a, &b| losses[a].partial_cmp(&losses[b]).unwrap_or(std::cmp::Ordering::Equal));
            let k_prom = cfg.promote.max(1).min(cfg.pop);
            let prom: Vec<usize> = order[..k_prom].to_vec();
            let prom_codes: Vec<Vec<u8>> = prom.iter().map(|&i| codes[i].clone()).collect();
            let e_losses = eval_codes_set(self, &prom_codes, &ev, &ey)?;
            let mut top_prom = 0usize;
            for i in 1..e_losses.len() {
                if e_losses[i] < e_losses[top_prom] {
                    top_prom = i;
                }
            }
            let mut improved = false;
            let cand_idx = prom[top_prom];
            let sc = self.validate_code(&codes[cand_idx], val, &ev, &ey)?;
            if sc < best_score - 1e-12 {
                best_score = sc;
                best_codes = codes[cand_idx].clone();
                improved = true;
            }

            let best_bits = HypercubeNet::code_bits_static(&codes[order[0]]);
            let (_, grad) = self.bptt_batch(&best_bits, &sv, &sy, cfg.act_floor)?;
            let mut bit_gain = vec![0f32; ch_count * 4];
            for idx in 0..ch_count * 4 {
                bit_gain[idx] = grad[idx] * (2.0 * best_bits[idx] as f32 - 1.0);
            }
            let mut ch_gain = vec![0f32; ch_count];
            for ch in 0..ch_count {
                for b in 0..4 {
                    ch_gain[ch] += bit_gain[ch * 4 + b].max(0.0);
                }
            }
            let mut top_ch: Vec<usize> = (0..ch_count).collect();
            top_ch.sort_unstable_by(|&a, &b| ch_gain[b].partial_cmp(&ch_gain[a]).unwrap_or(std::cmp::Ordering::Equal));
            top_ch.truncate(64usize.max(ch_count / 20).min(ch_count).max(1));

            let tournament = cfg.tournament.max(1);
            let select_parent = |rng: &mut Rng| -> usize {
                let mut best = rng.range_usize(cfg.pop);
                for _ in 1..tournament {
                    let x = rng.range_usize(cfg.pop);
                    if losses[x] < losses[best] {
                        best = x;
                    }
                }
                best
            };

            let mut parents: Vec<Vec<u8>> = order[..n_elite].iter().map(|&i| codes[i].clone()).collect();
            let n_off = cfg.pop - n_elite - n_imm;
            while parents.len() < n_elite + n_off {
                let p1_idx = select_parent(&mut rng);
                let p2_idx = select_parent(&mut rng);
                let mut child = if rng.next_f64() < cfg.crossover {
                    let p1 = &codes[p1_idx];
                    let p2 = &codes[p2_idx];
                    let mut c = vec![0u8; ch_count];
                    if cfg.block_cross {
                        for j in 0..self.n {
                            let take1 = rng.next_f64() < 0.5;
                            for k in 0..self.d {
                                let ch = j * self.d + k;
                                c[ch] = if take1 { p1[ch] } else { p2[ch] };
                            }
                        }
                    } else {
                        for ch in 0..ch_count {
                            c[ch] = if rng.next_f64() < 0.5 { p1[ch] } else { p2[ch] };
                        }
                    }
                    c
                } else {
                    codes[p1_idx].clone()
                };
                let nmut = if cfg.mutation_max > 0 {
                    1 + rng.range_usize(cfg.mutation_max)
                } else {
                    0
                };
                for _ in 0..nmut {
                    let flat = if rng.next_f64() < 0.7 {
                        top_ch[rng.range_usize(top_ch.len())]
                    } else {
                        rng.range_usize(ch_count)
                    };
                    if rng.next_f64() < 0.5 {
                        let b = rng.range_usize(4);
                        child[flat] ^= 1u8 << b;
                    } else {
                        child[flat] = rng.range_usize(16) as u8;
                    }
                }
                parents.push(child);
            }
            for _ in 0..n_imm {
                parents.push((0..ch_count).map(|_| rng.range_usize(16) as u8).collect());
            }
            let mut next_codes = parents;
            next_codes.truncate(cfg.pop);

            let mut local_order: Vec<usize> = (0..prom.len()).collect();
            local_order.sort_unstable_by(|&a, &b| e_losses[a].partial_cmp(&e_losses[b]).unwrap_or(std::cmp::Ordering::Equal));
            local_order.truncate(n_local);
            for (j, &pi) in local_order.iter().enumerate() {
                let idx = prom[pi];
                let refined = self.tr_refine(
                    &codes[idx], &ev, &ey, cfg.local_steps,
                    &cfg.local_budgets, cfg.act_floor, cfg.tol,
                )?;
                let slot = cfg.pop - 1 - j;
                if slot >= n_elite {
                    next_codes[slot] = refined.clone();
                }
                let sc = self.validate_code(&refined, val, &ev, &ey)?;
                if sc < best_score - 1e-12 {
                    best_score = sc;
                    best_codes = refined;
                    improved = true;
                }
            }
            codes = next_codes;
            if improved {
                no_improve = 0;
            } else {
                no_improve += 1;
            }
            if cfg.verbose {
                let min_loss = losses.iter().cloned().fold(f64::INFINITY, f64::min);
                println!("  ga gen {}: screen {:.4}  best {:.4}", gen + 1, min_loss, best_score);
            }
            if let Some(pat) = cfg.patience {
                if no_improve >= pat {
                    break;
                }
            }
        }
        self.set_masters_from_codes(&best_codes)?;
        Ok((best_score, best_codes))
    }
}

#[derive(Clone, Debug)]
pub struct StreamGaConfig {
    pub pop: usize,
    pub generations: usize,
    pub elite: usize,
    pub mutation_max: usize,
    pub local_top: usize,
    pub local_steps: usize,
    pub immigrants: usize,
    pub seed: u64,
    pub act_floor: f32,
    pub budgets: Vec<usize>,
}

impl Default for StreamGaConfig {
    fn default() -> Self {
        Self {
            pop: 64,
            generations: 400,
            elite: 4,
            mutation_max: 4,
            local_top: 1,
            local_steps: 2,
            immigrants: 4,
            seed: 0,
            act_floor: 8.0,
            budgets: vec![1, 2, 4, 8, 16, 32, 64],
        }
    }
}

#[derive(Clone, Debug)]
pub struct StreamSeedResult {
    pub seed: u64,
    pub score: f64,
    pub codes: Vec<u8>,
    pub elapsed_s: f64,
}

impl HypercubeNet {
    /// MSE/q по батчу кодов на нескольких потоковых последовательностях.
    pub fn stream_losses_batch(
        &self, codes_batch: &[u8], b_count: usize,
        vs_all: &[i8], ys_all: &[f32], seq_count: usize, seq_len: usize,
        weights: Option<&[f32]>,
    ) -> Result<Vec<f64>, String> {
        let code_len = self.n * self.d;
        if codes_batch.len() != b_count * code_len {
            return Err("неверная длина codes_batch".into());
        }
        if seq_count == 0 || seq_len == 0 {
            return Err("нужны непустые последовательности".into());
        }
        let p = self.p;
        let q = self.q;
        if vs_all.len() != seq_count * seq_len * p {
            return Err("неверная длина vs_all".into());
        }
        if ys_all.len() != seq_count * seq_len * q {
            return Err("неверная длина ys_all".into());
        }
        let out_stride = seq_len * q;
        if let Some(w) = weights {
            if w.len() != out_stride {
                return Err("неверная длина weights".into());
            }
        }
        let denom = match weights {
            Some(w) => w.iter().map(|&v| v as f64).sum::<f64>().max(1e-12),
            None => out_stride as f64,
        };
        let mut total = vec![0.0f64; b_count];
        let vs_stride = seq_len * p;
        let ys_stride = seq_len * q;
        for s in 0..seq_count {
            let vs_s = &vs_all[s * vs_stride..(s + 1) * vs_stride];
            let ys_s = &ys_all[s * ys_stride..(s + 1) * ys_stride];
            let out = self.eval_stream_codes_batch(codes_batch, b_count, vs_s)?;
            for b in 0..b_count {
                let base = b * out_stride;
                let mut sum = 0.0f64;
                for idx in 0..out_stride {
                    let wi = weights.map(|w| w[idx]).unwrap_or(1.0);
                    if wi == 0.0 {
                        continue;
                    }
                    let diff = out[base + idx] as f64 - ys_s[idx] as f64;
                    sum += wi as f64 * diff * diff;
                }
                total[b] += sum / denom;
            }
        }
        let inv = 1.0 / seq_count as f64;
        for v in total.iter_mut() {
            *v *= inv;
        }
        Ok(total)
    }

    fn refine_stream(
        &self, codes_in: &[u8], vs_all: &[i8], ys_all: &[f32],
        seq_count: usize, seq_len: usize, steps: usize, rng: &mut Rng,
        cfg: &StreamGaConfig, weights: Option<&[f32]>,
    ) -> Result<(Vec<u8>, f64), String> {
        let n = self.n;
        let d = self.d;
        let ch_count = n * d;
        let mut codes = codes_in.to_vec();
        let mut base = self.stream_losses_batch(
            &codes, 1, vs_all, ys_all, seq_count, seq_len, weights,
        )?[0];
        let vs_stride = seq_len * self.p;
        let ys_stride = seq_len * self.q;
        for _ in 0..steps {
            let mut grad_tot = vec![0.0f64; ch_count * 4];
            for s in 0..seq_count {
                let vs_s = &vs_all[s * vs_stride..(s + 1) * vs_stride];
                let ys_s = &ys_all[s * ys_stride..(s + 1) * ys_stride];
                let (_, g) = self.bptt_stream_batch(
                    &codes, vs_s, ys_s, cfg.act_floor, weights,
                )?;
                for i in 0..grad_tot.len() {
                    grad_tot[i] += g[i] as f64;
                }
            }
            let inv = 1.0 / seq_count as f64;
            let bits = HypercubeNet::code_bits_static(&codes);
            let mut score = vec![0.0f64; ch_count * 4];
            for idx in 0..ch_count * 4 {
                score[idx] = grad_tot[idx] * inv * (2.0 * bits[idx] as f64 - 1.0);
            }
            let mut order: Vec<usize> = (0..score.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                score[b].partial_cmp(&score[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let pos: Vec<usize> = order.into_iter().filter(|&i| score[i] > 0.0).collect();
            let mut cands: Vec<Vec<u8>> = Vec::new();
            if !pos.is_empty() {
                let mut seen: Vec<usize> = Vec::new();
                for &b in &cfg.budgets {
                    let q = b.min(pos.len());
                    if q == 0 || seen.contains(&q) {
                        continue;
                    }
                    seen.push(q);
                    let mut cc = codes.clone();
                    for &t in &pos[..q] {
                        let ch = t / 4;
                        let bit = t % 4;
                        cc[ch] ^= 1u8 << bit;
                    }
                    cands.push(cc);
                }
                for &t in pos.iter().take(6) {
                    let mut cc = codes.clone();
                    let ch = t / 4;
                    let bit = t % 4;
                    cc[ch] ^= 1u8 << bit;
                    cands.push(cc);
                }
                let mut ch_score = vec![0.0f64; ch_count];
                for ch in 0..ch_count {
                    for b in 0..4 {
                        ch_score[ch] += score[ch * 4 + b].max(0.0);
                    }
                }
                let mut best_ch = 0usize;
                for ch in 1..ch_count {
                    if ch_score[ch] > ch_score[best_ch] {
                        best_ch = ch;
                    }
                }
                if ch_score[best_ch] > 0.0 {
                    let mut cc = codes.clone();
                    for b in 0..4 {
                        if score[best_ch * 4 + b] > 0.0 {
                            cc[best_ch] ^= 1u8 << b;
                        }
                    }
                    cands.push(cc);
                }
            }
            for _ in 0..3 {
                let mut cc = codes.clone();
                let nmut = 1 + rng.range_usize(4);
                for _ in 0..nmut {
                    let i = rng.range_usize(n);
                    let k = rng.range_usize(d);
                    let ch = i * d + k;
                    if rng.next_f64() < 0.5 {
                        cc[ch] ^= 1u8 << rng.range_usize(4);
                    } else {
                        cc[ch] = rng.range_usize(16) as u8;
                    }
                }
                cands.push(cc);
            }
            let flat: Vec<u8> = cands.concat();
            let losses = self.stream_losses_batch(
                &flat, cands.len(), vs_all, ys_all, seq_count, seq_len, weights,
            )?;
            let mut j = 0usize;
            for i in 1..losses.len() {
                if losses[i] < losses[j] {
                    j = i;
                }
            }
            if losses[j] < base - 1e-9 {
                codes = cands[j].clone();
                base = losses[j];
            } else {
                break;
            }
        }
        Ok((codes, base))
    }

    pub fn stream_ga_seed(
        &self, vs_all: &[i8], ys_all: &[f32],
        val_vs: &[i8], val_ys: &[f32],
        seq_count: usize, val_seq_count: usize, seq_len: usize,
        cfg: &StreamGaConfig, weights: Option<&[f32]>,
    ) -> Result<(f64, Vec<u8>), String> {
        if cfg.pop < 2 {
            return Err("нужно pop >= 2".into());
        }
        let n = self.n;
        let d = self.d;
        let ch_count = n * d;
        let mut rng = Rng::new(cfg.seed);
        let mut codes: Vec<Vec<u8>> = (0..cfg.pop).map(|_| {
            (0..ch_count).map(|_| rng.range_usize(16) as u8).collect()
        }).collect();
        codes[0] = self.weights().to_vec();
        codes[1] = vec![0u8; ch_count];
        let flatten = |set: &[Vec<u8>]| -> Vec<u8> {
            let mut flat = Vec::with_capacity(set.len() * ch_count);
            for c in set {
                flat.extend_from_slice(c);
            }
            flat
        };
        let mut tr_loss = {
            let flat = flatten(&codes);
            self.stream_losses_batch(&flat, cfg.pop, vs_all, ys_all, seq_count, seq_len, weights)?
        };
        let mut va_loss = {
            let flat = flatten(&codes);
            self.stream_losses_batch(&flat, cfg.pop, val_vs, val_ys, val_seq_count, seq_len, weights)?
        };
        let mut best_val = f64::INFINITY;
        let mut best_codes = codes[0].clone();
        let seq_stride_p = seq_len * self.p;
        let seq_stride_q = seq_len * self.q;
        for _gen in 0..cfg.generations {
            let mut order: Vec<usize> = (0..cfg.pop).collect();
            order.sort_unstable_by(|&a, &b| {
                tr_loss[a].partial_cmp(&tr_loss[b]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut vi = 0usize;
            for i in 1..cfg.pop {
                if va_loss[i] < va_loss[vi] {
                    vi = i;
                }
            }
            if va_loss[vi] < best_val - 1e-12 {
                best_val = va_loss[vi];
                best_codes = codes[vi].clone();
            }
            let mut refined: Vec<Vec<u8>> = Vec::new();
            for j in 0..cfg.local_top.min(cfg.pop.saturating_sub(1)) {
                let idx = order[j];
                let (rc, _) = self.refine_stream(
                    &codes[idx], vs_all, ys_all, seq_count, seq_len,
                    cfg.local_steps, &mut rng, cfg, weights,
                )?;
                let rvl = self.stream_losses_batch(
                    &rc, 1, val_vs, val_ys, val_seq_count, seq_len, weights,
                )?[0];
                if rvl < best_val - 1e-12 {
                    best_val = rvl;
                    best_codes = rc.clone();
                }
                refined.push(rc);
            }
            // saliency лучшей по train особи
            let best_train = &codes[order[0]];
            let mut grad_tot = vec![0.0f64; ch_count * 4];
            let mut ok_grad = true;
            for s in 0..seq_count {
                let vs_s = &vs_all[s * seq_stride_p..(s + 1) * seq_stride_p];
                let ys_s = &ys_all[s * seq_stride_q..(s + 1) * seq_stride_q];
                match self.bptt_stream_batch(best_train, vs_s, ys_s, cfg.act_floor, weights) {
                    Ok((_, g)) => {
                        for i in 0..grad_tot.len() {
                            grad_tot[i] += g[i] as f64;
                        }
                    }
                    Err(_) => {
                        ok_grad = false;
                        break;
                    }
                }
            }
            let bits = HypercubeNet::code_bits_static(best_train);
            let mut bit_gain = vec![0.0f64; ch_count * 4];
            if ok_grad {
                for idx in 0..ch_count * 4 {
                    bit_gain[idx] = grad_tot[idx]
                        * (2.0 * bits[idx] as f64 - 1.0);
                }
            }
            let mut ch_gain = vec![0.0f64; ch_count];
            for ch in 0..ch_count {
                for b in 0..4 {
                    ch_gain[ch] += bit_gain[ch * 4 + b].max(0.0);
                }
            }
            let mut top_ch: Vec<usize> = (0..ch_count).collect();
            top_ch.sort_unstable_by(|&a, &b| {
                ch_gain[b].partial_cmp(&ch_gain[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let keep = ch_count.min(64usize.max(ch_count / 20)).max(1);
            top_ch.truncate(keep);

            let n_elite = cfg.elite.min(cfg.pop - 1);
            let n_imm = cfg.immigrants.min(cfg.pop - n_elite);
            let n_off = cfg.pop.saturating_sub(n_elite + n_imm + refined.len());
            let mut next_codes: Vec<Vec<u8>> = Vec::with_capacity(cfg.pop);
            for &i in &order[..n_elite] {
                next_codes.push(codes[i].clone());
            }
            let pick_parent = |rng: &mut Rng, tr_loss: &[f64]| -> usize {
                let mut best = rng.range_usize(cfg.pop);
                for _ in 1..3 {
                    let x = rng.range_usize(cfg.pop);
                    if tr_loss[x] < tr_loss[best] {
                        best = x;
                    }
                }
                best
            };
            while next_codes.len() < n_elite + n_off {
                let p1 = pick_parent(&mut rng, &tr_loss);
                let p2 = pick_parent(&mut rng, &tr_loss);
                let mut child = if rng.next_f64() < 0.7 {
                    let mut c = vec![0u8; ch_count];
                    for neuron in 0..n {
                        let take1 = rng.next_f64() < 0.5;
                        for k in 0..d {
                            let ch = neuron * d + k;
                            c[ch] = if take1 { codes[p1][ch] } else { codes[p2][ch] };
                        }
                    }
                    c
                } else {
                    codes[p1].clone()
                };
                let nmut = if cfg.mutation_max > 0 {
                    1 + rng.range_usize(cfg.mutation_max)
                } else {
                    0
                };
                for _ in 0..nmut {
                    let flat = if rng.next_f64() < 0.7 {
                        top_ch[rng.range_usize(top_ch.len())]
                    } else {
                        rng.range_usize(ch_count)
                    };
                    let i = flat / d;
                    let k = flat % d;
                    let ch = i * d + k;
                    if rng.next_f64() < 0.5 {
                        child[ch] ^= 1u8 << rng.range_usize(4);
                    } else {
                        child[ch] = rng.range_usize(16) as u8;
                    }
                }
                next_codes.push(child);
            }
            for _ in 0..n_imm {
                next_codes.push(
                    (0..ch_count).map(|_| rng.range_usize(16) as u8).collect()
                );
            }
            next_codes.extend(refined);
            while next_codes.len() < cfg.pop {
                next_codes.push(
                    (0..ch_count).map(|_| rng.range_usize(16) as u8).collect()
                );
            }
            next_codes.truncate(cfg.pop);
            codes = next_codes;
            let flat = flatten(&codes);
            tr_loss = self.stream_losses_batch(
                &flat, cfg.pop, vs_all, ys_all, seq_count, seq_len, weights,
            )?;
            va_loss = self.stream_losses_batch(
                &flat, cfg.pop, val_vs, val_ys, val_seq_count, seq_len, weights,
            )?;
        }
        let mut vi = 0usize;
        for i in 1..cfg.pop {
            if va_loss[i] < va_loss[vi] {
                vi = i;
            }
        }
        if va_loss[vi] < best_val - 1e-12 {
            best_val = va_loss[vi];
            best_codes = codes[vi].clone();
        }
        Ok((best_val, best_codes))
    }

    pub fn stream_ga_seeds(
        &self, vs_all: &[i8], ys_all: &[f32],
        val_vs: &[i8], val_ys: &[f32],
        seq_count: usize, val_seq_count: usize, seq_len: usize,
        cfg: &StreamGaConfig, seed_offset: u64, seed_count: usize,
        threads: usize, weights: Option<&[f32]>,
    ) -> Result<Vec<StreamSeedResult>, String> {
        if seed_count == 0 {
            return Err("seed_count должен быть >= 1".into());
        }
        let n_threads = if threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
        } else {
            threads
        }.max(1).min(seed_count);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<StreamSeedResult, String>)>();
        std::thread::scope(|scope| {
            for _ in 0..n_threads {
                let tx = tx.clone();
                let next = &next;
                scope.spawn(move || loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= seed_count {
                        break;
                    }
                    let seed = seed_offset + idx as u64;
                    let mut c = cfg.clone();
                    c.seed = seed;
                    let t0 = std::time::Instant::now();
                    let res = self.stream_ga_seed(
                        vs_all, ys_all, val_vs, val_ys,
                        seq_count, val_seq_count, seq_len, &c, weights,
                    ).map(|(score, codes)| StreamSeedResult {
                        seed,
                        score,
                        codes,
                        elapsed_s: t0.elapsed().as_secs_f64(),
                    });
                    let _ = tx.send((idx, res));
                });
            }
            drop(tx);
        });
        let mut slots: Vec<Option<StreamSeedResult>> = (0..seed_count).map(|_| None).collect();
        for (idx, res) in rx {
            slots[idx] = Some(res?);
        }
        let mut out = Vec::with_capacity(seed_count);
        for idx in 0..seed_count {
            match slots[idx].take() {
                Some(r) => out.push(r),
                None => return Err(format!("не получен результат для seed-слота {idx}")),
            }
        }
        Ok(out)
    }
}

pub fn metric_rmse(pred: &[f64], true_y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&p, &t) in pred.iter().zip(true_y.iter()) {
        let d = p - t;
        sum += d * d;
    }
    (sum / pred.len().max(1) as f64).sqrt()
}

pub fn metric_mae(pred: &[f64], true_y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&p, &t) in pred.iter().zip(true_y.iter()) {
        sum += (p - t).abs();
    }
    sum / pred.len().max(1) as f64
}

pub fn metric_r2(pred: &[f64], true_y: &[f64]) -> f64 {
    let mean = true_y.iter().sum::<f64>() / true_y.len().max(1) as f64;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for (&p, &t) in pred.iter().zip(true_y.iter()) {
        ss_res += (p - t) * (p - t);
        ss_tot += (t - mean) * (t - mean);
    }
    if ss_tot == 0.0 { 1.0 } else { 1.0 - ss_res / ss_tot }
}

pub fn ensemble_predict(codes_list: &[Vec<u8>], vs: &[i8], weights: Option<&[f64]>, net: &HypercubeNet) -> Result<Vec<f64>, String> {
    let q = net.q;
    let m = codes_list.len();
    if m == 0 {
        return Err("пустой ансамбль".into());
    }
    let mut sums = vec![0.0f64; vs.len() * q];
    let mut w_sum = 0.0f64;
    for (mi, codes) in codes_list.iter().enumerate() {
        let w = weights.map(|ws| ws[mi]).unwrap_or(1.0);
        let out = net.eval_codes_batch_scalar(codes, 1, vs)?;
        for i in 0..out.len() {
            sums[i] += w * out[i] as f64;
        }
        w_sum += w;
    }
    let mut res = Vec::with_capacity(sums.len());
    for s in sums {
        let avg = s / w_sum;
        let rounded = round_away(avg).clamp(-128, 127) as i8;
        res.push(rounded as f64);
    }
    Ok(res)
}
