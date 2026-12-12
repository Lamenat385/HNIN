"""HNIN: гиперкубическая нейронная сеть с int8-арифметикой.

Инференс (§1-8) и обучение (§9) по TASK. Зависимость только NumPy.
"""

import argparse
import itertools
import math

import numpy as np

IMIN, IMAX = -128, 127          # диапазон int8
WCODE_MIN, WCODE_MAX = 0, 15    # 4-битный код веса
LN2 = math.log(2.0)
PLACE_LIMIT = 5_000_000  # предел полного перебора размещений


def clip8(z):
    return np.clip(z, IMIN, IMAX).astype(np.int8)


def qround(z):
    """Округление к ближайшему целому, половина — от нуля."""
    z = np.asarray(z, np.float64)
    return np.sign(z) * np.floor(np.abs(z) + 0.5)


def act8(s):
    """Активация x|x|/128 с округлением половины от нуля.

    Результат нечётен на [-127, 127]: act8(-z) = -act8(z).
    """
    z = np.asarray(s, np.int32)
    q = (z * z + 64) // 128
    return clip8(np.sign(z).astype(np.int32) * q)


def decode_weight(code):
    """4-битный код -> (знак, величина сдвига, знак экспоненты).

    b0=1 инвертирует знак сообщения, b1=1 включает сдвиг вправо,
    b2..b3 задают величину сдвига 0..3.
    """
    code = np.asarray(code, np.int32)
    sign = np.where(code & 1, -1, 1).astype(np.int32)
    exp_sign = np.where(code & 2, -1, 1).astype(np.int32)
    mag = (code >> 2) & 3
    return sign, mag.astype(np.int32), exp_sign


def place(p, q, d):
    """Точный argmax критерия D_IO - D_I - D_O. Ничьи: лексикографически первые I, O."""
    n = 1 << d
    if p < 1 or q < 1 or p + q > n:
        raise ValueError(f"нужно p,q >= 1 и p+q <= {n}")
    space = math.comb(n, p) * math.comb(n - p, q)
    if space > PLACE_LIMIT:
        raise ValueError(f"перебор размещений слишком велик ({space}); задайте inputs/outputs вручную")
    dist = [[(i ^ j).bit_count() for j in range(n)] for i in range(n)]

    def dsum(s):
        return sum(dist[a][b] for a, b in itertools.combinations(s, 2))

    best, best_i, best_o = None, None, None
    for I in itertools.combinations(range(n), p):
        rest = [v for v in range(n) if v not in I]
        di = dsum(I)
        for O in itertools.combinations(rest, q):
            f = sum(dist[i][o] for i in I for o in O) - di - dsum(O)
            if best is None or f > best:
                best, best_i, best_o = f, I, O
    return list(best_i), list(best_o)


class HypercubeNet:
    def __init__(self, d, p, q, N=1, M=1, inputs=None, outputs=None, seed=0):
        self.d = d
        self.n = 1 << d
        self.p, self.q = p, q
        self.N, self.M = N, M
        if N < 1 or M < 1:
            raise ValueError("N и M должны быть >= 1")
        if (inputs is None) != (outputs is None):
            raise ValueError("inputs и outputs задаются вместе")
        if inputs is None:
            inputs, outputs = place(p, q, d)
        if len(inputs) != p or len(outputs) != q:
            raise ValueError("неверные размеры inputs/outputs")
        if len(set(inputs)) != p or len(set(outputs)) != q or set(inputs) & set(outputs):
            raise ValueError("inputs/outputs должны быть непересекающимися множествами")
        if any(not 0 <= v < self.n for v in (*inputs, *outputs)):
            raise ValueError("индекс нейрона вне гиперкуба")
        self.inputs, self.outputs = tuple(inputs), tuple(outputs)
        rng = np.random.default_rng(seed)
        # Четыре независимых мастера на канал — по одному на каждый бит кода:
        # master[..., 0] — бит инверсии знака c0;
        # master[..., 1] — бит направления c1;
        # master[..., 2] — младший бит величины c2;
        # master[..., 3] — старший бит величины c3, m = c2 + 2*c3.
        # Бит равен 1, когда мастер положителен.
        self.master = rng.normal(0.0, 0.5, size=(self.n, self.d, 4))
        self._adam_m = np.zeros_like(self.master)
        self._adam_v = np.zeros_like(self.master)
        self._adam_t = 0
        self._veto = np.zeros((self.n, self.d, 4), np.int32)
        self.x = np.zeros(self.n, np.int8)

    def bits(self):
        """Биты кода из мастеров: c0, c1, c2, c3."""
        return (self.master > 0).astype(np.int8)

    def weights(self):
        """4-битный код: b0 — знак, b1 — направление, b2..b3 — величина."""
        b = self.bits()
        code = (b[..., 0] | (b[..., 1] << 1) | (b[..., 2] << 2) | (b[..., 3] << 3))
        return code.astype(np.int8)

    def set_masters_from_codes(self, codes):
        """Поставить мастера в центры кодов: +1 или -1 для каждого бита."""
        codes = np.asarray(codes, np.int8)
        if codes.shape != (self.n, self.d):
            raise ValueError(f"ожидался код {(self.n, self.d)}, получено {codes.shape}")
        self.master[..., 0] = np.where(codes & 1, 1.0, -1.0)
        self.master[..., 1] = np.where(codes & 2, 1.0, -1.0)
        self.master[..., 2] = np.where(codes & 4, 1.0, -1.0)
        self.master[..., 3] = np.where(codes & 8, 1.0, -1.0)
        self._adam_m[:] = 0.0
        self._adam_v[:] = 0.0
        self._adam_t = 0
        self._veto[:] = 0
        return self.weights()

    def _u(self, v):
        v = np.asarray(v)
        if v.size != self.p:
            raise ValueError(f"входной вектор должен иметь длину {self.p}")
        if np.any(v < IMIN) or np.any(v > IMAX):
            raise ValueError(f"вход должен лежать в диапазоне int8 [{IMIN}, {IMAX}]")
        u = np.zeros(self.n, np.int8)
        u[list(self.inputs)] = v.astype(np.int8)
        return u

    def _tick(self, x, u, w):
        """Один такт по снимку x. Возвращает x(t+1), кэш такта и сообщения a."""
        xt = clip8(x.astype(np.int16) + u.astype(np.int16))
        sgn, mag, esign = decode_weight(w)
        xw = xt.astype(np.int32)[:, None]
        pre = np.where(esign > 0, np.left_shift(xw, mag), np.right_shift(xw, mag))
        a = clip8(sgn * pre)  # клипинг после операции веса
        s = np.zeros(self.n, np.int32)
        for k in range(self.d):  # точная сумма сообщений
            s += a[np.arange(self.n) ^ (1 << k), k]
        s = np.clip(s, IMIN, IMAX).astype(np.int32)  # клип после полной суммы, до активации
        return act8(s), (xt, pre, sgn, esign, s), a

    def _run(self, u_by_tick, w=None):
        """Прямой проход; возвращает все состояния x(0..T) и кэш тактов."""
        w = self.weights() if w is None else w
        x = np.zeros(self.n, np.int8)
        xs, caches = [x], []
        for u in u_by_tick:
            x, cache, a = self._tick(x, u, w)
            xs.append(x)
            caches.append(cache)
        return xs, caches, w

    # ---------- инференс ----------

    def reset(self):
        self.x = np.zeros(self.n, np.int8)

    def infer(self, v):
        """Режим 1: один вектор на такте 0, ответ x_O(N)."""
        self.reset()
        u0 = self._u(v)
        w = self.weights()
        for t in range(self.N):
            self.x, _, _ = self._tick(self.x, u0 if t == 0 else np.zeros(self.n, np.int8), w)
        return self.x[list(self.outputs)].copy()

    def periodic(self, v, count):
        """Режим 2: один вход, выходы в M+kN."""
        self.reset()
        w = self.weights()
        zero = np.zeros(self.n, np.int8)
        out = []
        t = 0
        while len(out) < count:
            if t >= self.M and (t - self.M) % self.N == 0:
                out.append(self.x[list(self.outputs)].copy())
            self.x, _, _ = self._tick(self.x, self._u(v) if t == 0 else zero, w)
            t += 1
        return np.array(out)

    def stream(self, vs):
        """Режим 3: входы на тактах kN, выходы в M+kN (на один вход — один выход)."""
        vs = list(vs)
        self.reset()
        w = self.weights()
        zero = np.zeros(self.n, np.int8)
        out, t = [], 0
        while len(out) < len(vs):
            if t >= self.M and (t - self.M) % self.N == 0:
                out.append(self.x[list(self.outputs)].copy())
            k = t // self.N
            u = self._u(vs[k]) if t % self.N == 0 and k < len(vs) else zero
            self.x, _, _ = self._tick(self.x, u, w)
            t += 1
        return np.array(out)

    def eval_codes(self, codes, vs):
        """Быстрый прямой проход: коды (B, n, d), входы vs (P,) → выходы (B, P)."""
        codes = np.asarray(codes, np.int8)
        vs = np.asarray(vs, np.int8)
        if codes.ndim == 2:
            codes = codes[None]
        B, P = codes.shape[0], vs.size
        n, d = self.n, self.d
        sign = np.where(codes & 1, -1, 1).astype(np.int32)
        esign = np.where(codes & 2, -1, 1)
        mag = (codes >> 2) & 3
        x = np.zeros((B, P, n), np.int8)
        u = np.zeros((B, P, n), np.int8)
        u[:, :, list(self.inputs)] = vs[None, :, None]
        for _ in range(self.N):
            xt = clip8(x.astype(np.int16) + u.astype(np.int16))
            s = np.zeros((B, P, n), np.int32)
            for k in range(d):
                j = np.arange(n) ^ (1 << k)
                pre = np.where(
                    esign[:, None, j, k] > 0,
                    np.left_shift(xt[:, :, j].astype(np.int32), mag[:, None, j, k]),
                    np.right_shift(xt[:, :, j].astype(np.int32), mag[:, None, j, k]),
                )
                s += clip8(sign[:, None, j, k] * pre).astype(np.int32)
            x = act8(np.clip(s, IMIN, IMAX).astype(np.int32))
            u[:] = 0
        out = x[:, :, list(self.outputs)]
        return out[:, :, 0] if self.q == 1 else out

    def _forward_batch(self, bits, vs):
        """Прямой проход режима 1 по жёстким битам для батча.

        bits: (n, d, 4), vs: (P,) или (P, p) → выходы (P, q) и кэш тактов.
        Арифметика бит-в-бит совпадает с eval_codes/infer.
        """
        bits = np.asarray(bits, np.int8)
        vs = np.asarray(vs, np.int8)
        if vs.ndim == 1:
            vs = vs[:, None]
        P, n, d = vs.shape[0], self.n, self.d
        c0, c1 = bits[..., 0], bits[..., 1]
        m = bits[..., 2] + 2 * bits[..., 3]
        sgn = 1 - 2 * c0
        esign = 1 - 2 * c1
        scale = np.exp2(esign * m)
        x = np.zeros((P, n), np.int8)
        u = np.zeros((P, n), np.int8)
        u[:, list(self.inputs)] = vs
        caches = []
        for _ in range(self.N):
            xt = clip8(x.astype(np.int16) + u.astype(np.int16))
            pre = np.empty((P, n, d), np.int32)
            a = np.empty((P, n, d), np.int8)
            for k in range(d):
                pre[:, :, k] = np.where(
                    esign[:, k] > 0,
                    np.left_shift(xt.astype(np.int32), m[:, k]),
                    np.right_shift(xt.astype(np.int32), m[:, k]),
                )
                a[:, :, k] = clip8(sgn[:, k] * pre[:, :, k])
            s = np.zeros((P, n), np.int32)
            for k in range(d):
                s += a[:, np.arange(n) ^ (1 << k), k]
            s = np.clip(s, IMIN, IMAX).astype(np.int32)
            x = act8(s)
            caches.append((xt, pre, s, sgn, esign, m, scale))
            u[:] = 0
        out = x[:, list(self.outputs)]
        return (out[:, 0] if self.q == 1 else out), caches

    def _bptt_batch(self, bits, vs, ys, act_floor=0.0):
        """STE-BPTT по батчу режима 1; градиент по битам (n, d, 4).

        act_floor > 0 включает «протекающий» STE активации: в мёртвой зоне
        |s| <= act_floor производная не ноль, иначе нулевой выход становится
        поглощающим состоянием и градиент по всем битам обнуляется.
        """
        out, caches = self._forward_batch(bits, vs)
        if out.ndim == 1:
            out = out[:, None]
        ys = np.asarray(ys, float)
        if ys.ndim == 1:
            ys = ys[:, None]
        P = out.shape[0]
        diff = out.astype(float) - ys
        loss = float(np.mean(np.sum(diff * diff, axis=1))) / self.q
        gx = np.zeros((P, self.n))
        gx[:, list(self.outputs)] += 2.0 * diff / (P * self.q)
        c1 = bits[..., 1]
        grad = np.zeros((self.n, self.d, 4))
        jj = [np.arange(self.n) ^ (1 << k) for k in range(self.d)]
        for xt, pre, s, sgn, esign, m, scale in reversed(caches):
            gs = gx * (np.maximum(np.abs(s), act_floor) / 64.0)
            da = np.empty((P, self.n, self.d))
            for k in range(self.d):
                da[:, :, k] = gs[:, jj[k]]
            raw_a = sgn * pre  # a до клипинга; клип в STE считается тождеством
            grad[..., 0] += -2.0 * np.sum(pre * da, axis=0)
            grad[..., 1] += -2.0 * m * LN2 * np.sum(raw_a * da, axis=0)
            grad[..., 2] += (1 - 2 * c1) * LN2 * np.sum(raw_a * da, axis=0)
            grad[..., 3] += 2.0 * (1 - 2 * c1) * LN2 * np.sum(raw_a * da, axis=0)
            gx = np.sum(da * sgn * scale, axis=2)
        return loss, grad

    def ste_descent(self, vs, ys, max_steps=200, top=16, batch=None, chunk=64,
                    seed=0, act_floor=8.0, tau=1.0, patience=3,
                    tol=1e-9, verbose=False):
        """Спуск по битам: STE-градиент ранжирует, точный line search решает.

        На каждом шаге STE-BPTT даёт выгодность переворота score для каждого
        бита; из top битов с положительным score формируются кандидаты
        (одиночные перевороты), они считаются точной int8-арифметикой, и
        принимается лучший строго улучшающий по калибровке. Биты берутся в
        порядке Gumbel-возмущённого score (tau), что даёт исследование без
        потери точности: решение всё равно принимает line search.

        Шаг по всем битам сразу (как в логит-спуске) здесь не годится:
        одновременный сдвиг переворачивает десятки битов и почти всегда
        ухудшает ошибку, тогда как одиночные перевороты градиент ранжирует
        заметно лучше случайного (измерено).

        Возвращает (loss, число принятых ходов).
        """
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        ys = np.asarray(ys, float)
        if self.q == 1:
            ys = ys.ravel()
        gv, gy = vs, ys
        if batch is not None and batch < len(vs):
            rr0 = np.random.default_rng(seed)
            idx = rr0.permutation(len(vs))[:batch]
            gv = vs[idx] if self.p == 1 else vs[idx]
            gy = ys[idx] if self.q == 1 else ys[idx]
        rr = np.random.default_rng(seed)
        codes = self.weights().copy()
        base = float(self._loss_codes(codes[None], vs, ys)[0])
        moves, bad = 0, 0
        for _ in range(max_steps):
            _, grad = self._bptt_batch(self.bits(), gv, gy,
                                       act_floor=act_floor)
            score = (grad * (2.0 * self.bits() - 1)).ravel()
            nz = np.flatnonzero(score > 0)
            if nz.size == 0:
                break
            zz = score[nz] / max(tau, 1e-6)
            zz = zz + rr.gumbel(size=zz.size)
            k = min(top, nz.size)
            sel = nz[np.argpartition(-zz, k - 1)[:k]]
            cand, keys = [], []
            for t in sel:
                i, kb, b = np.unravel_index(t, (self.n, self.d, 4))
                cc = codes.copy()
                cc[i, kb] ^= (1 << b)
                cand.append(cc)
                keys.append((i, kb, b))
            losses = np.empty(len(cand), float)
            for s in range(0, len(cand), chunk):
                losses[s:s + chunk] = self._loss_codes(
                    np.stack(cand[s:s + chunk]), vs, ys)
            j = int(np.argmin(losses))
            if losses[j] >= base - tol:
                bad += 1
                if bad >= patience:
                    break
                tau = max(0.1, tau * 0.5)
                continue
            i, kb, b = keys[j]
            codes[i, kb] ^= (1 << b)
            base = float(losses[j])
            moves += 1
            bad = 0
            if verbose and moves % 10 == 0:
                print(f"  ste move {moves}: cal {np.sqrt(base):.4f}")
        self.set_masters_from_codes(codes)
        return base, moves

    def refine_channels(self, vs, ys, max_sweeps=16, chunk=1024, tol=1e-9,
                        channels=None, rng=None):
        """Покоординатный спуск по 16 кодам каждого ребра.

        Ход — любая замена кода одного ребра (15 вариантов), а не только
        переворот одного бита: знак, направление и величину ребра обычно
        надо менять совместно. Принимается лучший строго улучшающий ход.

        channels — сколько рёбер проверять за проход (для больших d, где
        полный перебор 15nd кодов дорог); подмножество берётся случайно при
        заданном rng. Возвращает (loss, число ходов).
        """
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        ys = np.asarray(ys, float)
        if self.q == 1:
            ys = ys.ravel()
        codes = self.weights().copy()
        base = float(self._loss_codes(codes[None], vs, ys)[0])
        moves = 0
        for _ in range(max_sweeps):
            if channels is not None and channels < self.n * self.d:
                if rng is None:
                    sel = np.arange(channels)
                else:
                    sel = rng.choice(self.n * self.d, size=channels,
                                     replace=False)
            else:
                sel = np.arange(self.n * self.d)
            cand, keys = [], []
            for t in sel:
                i, k = divmod(int(t), self.d)
                for c in range(16):
                    if c == codes[i, k]:
                        continue
                    cc = codes.copy()
                    cc[i, k] = c
                    cand.append(cc)
                    keys.append((i, k, c))
            if not cand:
                break
            losses = np.empty(len(cand), float)
            for s in range(0, len(cand), chunk):
                losses[s:s + chunk] = self._loss_codes(
                    np.stack(cand[s:s + chunk]), vs, ys)
            j = int(np.argmin(losses))
            if losses[j] >= base - tol:
                break
            i, k, c = keys[j]
            codes[i, k] = c
            base = float(losses[j])
            moves += 1
        self.set_masters_from_codes(codes)
        return base, moves

    def _rmse_codes(self, codes, vs, ys):
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        out = self.eval_codes(codes[None], vs)[0].astype(float)
        ys = np.asarray(ys, float)
        if self.q == 1:
            d = out - ys.ravel()
            return float(np.sqrt(np.mean(d * d)))
        d = out - ys
        return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))

    # ---------- обучение ----------

    def _bptt_sched(self, u_by, outs):
        """Ядро BPTT по явному расписанию входов и выходов."""
        T = len(u_by)
        K = len(outs)
        if K == 0:
            raise ValueError("пустое расписание")
        xs, caches, w = self._run(u_by)

        gx = [np.zeros(self.n) for _ in range(T + 1)]
        loss = 0.0
        for t, y in outs.items():
            diff = xs[t][list(self.outputs)].astype(float) - y
            loss += float(diff @ diff) / (K * self.q)
            g = np.zeros(self.n)
            g[list(self.outputs)] += 2.0 * diff / (K * self.q)
            gx[t] += g

        bits = (self.master > 0).astype(np.int32)
        c0, c1 = bits[..., 0], bits[..., 1]
        c2, c3 = bits[..., 2], bits[..., 3]
        m = c2 + 2 * c3
        sgn = 1 - 2 * c0
        esign = 1 - 2 * c1
        scale = np.exp2(esign * m)  # 2^(+m) или 2^(-m)
        grad = np.zeros_like(self.master)
        zero = np.zeros(self.n, np.int8)
        for t in range(T, 0, -1):
            xt, pre, _, _, s = caches[t - 1]
            g = gx[t] * (np.abs(s) / 64.0)  # STE через округление, f'(s)=2|s|/128
            da = np.zeros((self.n, self.d))
            for k in range(self.d - 1, -1, -1):
                da[np.arange(self.n) ^ (1 << k), k] += g
            raw_a = sgn * pre  # a до клипинга; клип в STE считается тождеством
            # a = sgn * x * 2^((1-2*c1)*m)
            grad[..., 0] += -2.0 * pre * da
            grad[..., 1] += -2.0 * m * LN2 * raw_a * da
            grad[..., 2] += (1 - 2 * c1) * LN2 * raw_a * da
            grad[..., 3] += 2.0 * (1 - 2 * c1) * LN2 * raw_a * da
            gx[t - 1] += (da * sgn * scale).sum(axis=1)
        return loss, grad

    def _bptt(self, vs, ys, M):
        """BPTT для расписания: v_k на такте kN, y_k на такте M+kN."""
        K = len(vs)
        if K == 0:
            raise ValueError("пустое расписание")
        T = M + (K - 1) * self.N
        u_by = [np.zeros(self.n, np.int8) for _ in range(T)]
        for k in range(K):
            u_by[k * self.N] = self._u(vs[k])
        outs = {M + k * self.N: np.asarray(ys[k], float) for k in range(K)}
        return self._bptt_sched(u_by, outs)

    def _adam_mhat(self, grad):
        """Первый момент Adam: сглаженное направление спуска по каждому биту."""
        self._adam_t += 1
        t = self._adam_t
        b1, b2 = 0.9, 0.999
        self._adam_m = b1 * self._adam_m + (1.0 - b1) * grad
        self._adam_v = b2 * self._adam_v + (1.0 - b2) * grad * grad
        mhat = self._adam_m / (1.0 - b1 ** t)
        rms = np.sqrt(self._adam_v / (1.0 - b2 ** t)) + 1e-8
        return mhat, rms

    def _recenter(self):
        """Перецентровка: мастера снова в ±1, биты кода не меняются."""
        self.master[:] = np.where(self.master > 0, 1.0, -1.0)

    def _loss_sched(self, u_by, outs):
        xs, _, _ = self._run(u_by)
        K = len(outs)
        total = 0.0
        for t, y in outs.items():
            diff = xs[t][list(self.outputs)].astype(float) - y
            total += float(diff @ diff) / (K * self.q)
        return total

    def _loss_mode1(self, vs, ys):
        zero = np.zeros(self.n, np.int8)
        total = 0.0
        for v, y in zip(vs, ys):
            xs, _, _ = self._run([self._u(v)] + [zero] * (self.N - 1))
            diff = xs[self.N][list(self.outputs)].astype(float) - np.asarray(y, float)
            total += float(diff @ diff) / self.q
        return total / len(vs)

    def _step_bits(self, grad, loss_fn, loss_batch_fn=None, topk=32, passes=4):
        """Один дискретный шаг квантованного оптимизатора.

        1. Adam-момент даёт сглаженное направление по каждому из 4nd битов.
        2. Кандидаты — биты, где направление расходится с текущим кодом;
           доверительная область ограничивает набор top-k по |шагу Adam|.
        3. Точный line search: бит принимается только если loss падает.
        4. Принятые биты фиксируются, все мастера перецентровываются в ±1.
        """
        mhat, rms = self._adam_mhat(grad)
        desired = mhat < 0  # бит 1, если спуск требует положительного мастера
        base = float(loss_fn())
        for _ in range(passes):
            bits = self.master > 0
            target = (bits != desired) & (self._veto <= 0)
            idx = np.argwhere(target)
            if idx.size == 0:
                break
            score = (np.abs(mhat) / rms)[tuple(idx.T)]
            idx = idx[np.argsort(-score)[:topk]]
            best, best_loss = None, base
            if loss_batch_fn is None:
                for i, k, b in idx:
                    self.master[i, k, b] = -self.master[i, k, b]
                    val = float(loss_fn())
                    self.master[i, k, b] = -self.master[i, k, b]
                    if val < best_loss - 1e-12:
                        best_loss, best = val, (i, k, b)
            else:
                cand = np.repeat(self.weights()[None], len(idx), axis=0)
                rows = np.arange(len(idx))
                ii, kk, bb = idx.T
                cand[rows, ii, kk] ^= (1 << bb).astype(np.int8)
                losses = np.asarray(loss_batch_fn(cand), float)
                r = int(np.argmin(losses))
                if losses[r] < best_loss - 1e-12:
                    best_loss, best = float(losses[r]), tuple(int(x) for x in idx[r])
            if best is None:
                # ни один кандидат не улучшил loss — временно закрываем их
                self._veto[tuple(idx.T)] = 5
                break
            i, k, b = best
            self.master[i, k, b] = -self.master[i, k, b]
            self._adam_m[i, k, b] = 0.0
            self._adam_v[i, k, b] = 0.0
            base = best_loss
        self._recenter()
        self._veto = np.maximum(self._veto - 1, 0)
        return base

    def _loss_codes(self, codes, vs, ys):
        """Loss на калибровочном наборе для пачки кодов."""
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        out = self.eval_codes(codes, vs).astype(float)
        y = np.asarray(ys, float)
        if self.q == 1:
            d = out - y.ravel()[None, :]
        else:
            d = out - y[None, :, :]
        axes = tuple(range(1, d.ndim))
        return np.mean(d * d, axis=axes) / self.q

    def refine_pairs(self, vs, ys, max_moves=8, chunk=256, tol=1e-6):
        """Выход из однобитного локального оптимума: перебор пар битов.

        Однобитный line search не проходит через барьеры, где каждый бит по
        отдельности резко ухудшает loss, а вместе они дают улучшение. Здесь
        на каждой итерации перебираются все одиночные и все парные ходы и
        принимается лучший строго улучшающий. Возвращает (loss, список ходов).
        """
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        ys = np.asarray(ys, float)
        if self.q == 1:
            ys = ys.ravel()
        bits = [(i, k, b) for i in range(self.n) for k in range(self.d)
                for b in range(4)]
        pairs = list(itertools.combinations(bits, 2))
        codes = self.weights().copy()
        base = float(self._loss_codes(codes[None], vs, ys)[0])
        moves = []
        for _ in range(max_moves):
            cand, desc = [], []
            for (i, k, b) in bits:
                c = codes.copy()
                c[i, k] ^= (1 << b)
                cand.append(c)
                desc.append(((i, k, b),))
            for p in pairs:
                c = codes.copy()
                for i, k, b in p:
                    c[i, k] ^= (1 << b)
                cand.append(c)
                desc.append(p)
            losses = np.empty(len(cand), float)
            for s in range(0, len(cand), chunk):
                losses[s:s + chunk] = self._loss_codes(
                    np.stack(cand[s:s + chunk]), vs, ys)
            j = int(np.argmin(losses))
            if losses[j] >= base - tol:
                break
            for i, k, b in desc[j]:
                codes[i, k] ^= (1 << b)
            base = float(losses[j])
            moves.append(desc[j])
        self.set_masters_from_codes(codes)
        return base, moves

    def polish(self, vs, ys, max_moves=20, singles=None, proposals=256,
               kmax=8, seed=0, tol=1e-6, chunk=256):
        """Доводка стартового бассейна точным line search.

        Кандидаты: одиночные биты и мультибитные ходы, сэмплированные из
        окрестности самых перспективных битов по STE-градиенту. Принимается
        только строго улучшающий ход. Возвращает (loss, список ходов).
        """
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        ys = np.asarray(ys, float)
        if self.q == 1:
            ys = ys.ravel()
        rr = np.random.default_rng(seed)
        codes = self.weights().copy()
        base = float(self._loss_codes(codes[None], vs, ys)[0])
        bits = [(i, k, b) for i in range(self.n) for k in range(self.d)
                for b in range(4)]
        _, grad = self._bptt_batch(self.bits(), vs, ys)
        score = np.abs(grad).ravel()
        order = np.argsort(-score)
        pool = order[:max(64, min(len(bits), 8 * proposals))]
        moves = []
        for _ in range(max_moves):
            cand, desc = [], []
            if singles is None or singles >= len(bits):
                sel = np.arange(len(bits))
            else:
                sel = order[:min(len(bits), singles)]
            for t in sel:
                i, k, b = bits[t]
                c = codes.copy()
                c[i, k] ^= (1 << b)
                cand.append(c)
                desc.append(((i, k, b),))
            for _ in range(proposals):
                kk = int(rr.integers(2, kmax + 1))
                kk = min(kk, len(pool))
                idx = rr.choice(pool, size=kk, replace=False)
                c = codes.copy()
                move = []
                for t in idx:
                    i, k, b = bits[t]
                    c[i, k] ^= (1 << b)
                    move.append((i, k, b))
                cand.append(c)
                desc.append(tuple(move))
            losses = np.empty(len(cand), float)
            for s in range(0, len(cand), chunk):
                losses[s:s + chunk] = self._loss_codes(
                    np.stack(cand[s:s + chunk]), vs, ys)
            j = int(np.argmin(losses))
            if losses[j] >= base - tol:
                break
            for i, k, b in desc[j]:
                codes[i, k] ^= (1 << b)
            base = float(losses[j])
            moves.append(desc[j])
        self.set_masters_from_codes(codes)
        return base, moves

    def basin_hop(self, vs, ys, val, rounds=6, kick=4, seed=0, **polish_kw):
        """Итеративный локальный поиск: случайный пинок + polish.

        Стартовый код считается уже отполированным. Каждый раунд делает
        случайный мультибитный пинок, снова полирует и оставляет результат
        только если он лучше по val. Возвращает (val_rmse, codes).
        """
        vs = np.asarray(vs, np.int8)
        if self.p == 1:
            vs = vs.ravel()
        ys = np.asarray(ys, float)
        if self.q == 1:
            ys = ys.ravel()
        val_v = np.asarray(val[0], np.int8)
        val_y = np.asarray(val[1], float)
        rr = np.random.default_rng(seed)
        best = self.weights().copy()
        best_val = self._rmse_codes(best, val_v, val_y)
        bits = [(i, k, b) for i in range(self.n) for k in range(self.d)
                for b in range(4)]
        for r in range(rounds):
            codes = best.copy()
            for _ in range(kick):
                i, k, b = bits[int(rr.integers(len(bits)))]
                codes[i, k] ^= (1 << b)
            self.set_masters_from_codes(codes)
            self.polish(vs, ys, seed=seed + r + 1, **polish_kw)
            cur = self.weights().copy()
            cur_val = self._rmse_codes(cur, val_v, val_y)
            if cur_val < best_val - 1e-12:
                best, best_val = cur, cur_val
        self.set_masters_from_codes(best)
        return best_val, best

    def fit(self, vs, ys, epochs=200, lr=0.1, M=None):
        """STE-BPTT + дискретный line search. vs: входы на тактах kN, ys: цели M+kN."""
        M = self.M if M is None else M
        K = len(vs)
        T = M + (K - 1) * self.N
        u_by = [np.zeros(self.n, np.int8) for _ in range(T)]
        for k in range(K):
            u_by[k * self.N] = self._u(vs[k])
        outs = {M + k * self.N: np.asarray(ys[k], float) for k in range(K)}
        loss = 0.0
        for _ in range(epochs):
            _, grad = self._bptt_sched(u_by, outs)
            loss = self._step_bits(grad, lambda: self._loss_sched(u_by, outs))
        return loss

    def fit_mode1(self, vs, ys, epochs=200, lr=0.1, cal=None):
        """Обучение независимых запросов режима 1: сброс состояния на каждый пример.

        Квантованный line search по битам (_step_bits): Adam-момент задаёт
        направление, top-k — доверительную область, точный line search даёт
        право на переключение. Для батчевого варианта см. ste_descent.
        """
        if not vs:
            raise ValueError("нет обучающих примеров")
        vs_arr = np.array([int(np.asarray(v).ravel()[0]) for v in vs], np.int8)
        ys_arr = np.array([float(np.asarray(y).ravel()[0]) for y in ys], float)
        if cal is None:
            cal_v, cal_y = vs_arr, ys_arr
        else:
            cal_v = np.asarray(cal[0], np.int8).ravel()
            cal_y = np.asarray(cal[1], float).ravel()

        def loss_batch_fn(codes):
            out = self.eval_codes(codes, cal_v)
            if self.q == 1:
                out = out[:, :, None]
            d = out.astype(float) - cal_y[None, :, None]
            return np.mean(d * d, axis=(1, 2)) / self.q

        def loss_fn():
            return float(loss_batch_fn(self.weights()[None])[0])

        loss = 0.0
        for _ in range(epochs):
            grad = np.zeros_like(self.master)
            for v, y in zip(vs, ys):
                _, g = self._bptt([v], [y], self.N)
                grad += g
            loss = self._step_bits(grad / len(vs), loss_fn,
                                   loss_batch_fn=loss_batch_fn)
        return loss

    def fit_periodic(self, v, ys, epochs=200, lr=0.1, M=None):
        """Обучение режима 2: один вход на такте 0, цели на тактах M+kN."""
        if not ys:
            raise ValueError("нет целей")
        M = self.M if M is None else M
        T = M + (len(ys) - 1) * self.N
        u_by = [np.zeros(self.n, np.int8) for _ in range(T)]
        u_by[0] = self._u(v)
        outs = {M + k * self.N: np.asarray(ys[k], float) for k in range(len(ys))}
        loss = 0.0
        for _ in range(epochs):
            _, grad = self._bptt_sched(u_by, outs)
            loss = self._step_bits(grad, lambda: self._loss_sched(u_by, outs))
        return loss


def ref_tick(x, u, w, d):
    """Скалярный эталон такта для самопроверки."""
    n = 1 << d

    def cl(z):
        return max(IMIN, min(IMAX, z))

    xt = [cl(int(x[i]) + int(u[i])) for i in range(n)]
    out = []
    for i in range(n):
        s = 0
        for k in range(d):
            j = i ^ (1 << k)
            code = int(w[j, k])
            sign = -1 if code & 1 else 1
            mag = (code >> 2) & 3
            pre = xt[j] << mag if not code & 2 else xt[j] >> mag
            s += cl(sign * pre)
        s = cl(s)
        q = (s * s + 64) // 128
        out.append(cl(q if s >= 0 else -q))
    return np.array(out, np.int8)


def _selftest():
    rng = np.random.default_rng(1)
    net = HypercubeNet(3, 2, 2, N=2, M=2, seed=0)

    # 1. такт бит-в-бит совпадает со скалярным эталоном
    for _ in range(50):
        w = rng.integers(WCODE_MIN, WCODE_MAX + 1, size=(net.n, net.d)).astype(np.int8)
        x = rng.integers(IMIN, IMAX + 1, size=net.n).astype(np.int8)
        u = rng.integers(IMIN, IMAX + 1, size=net.n).astype(np.int8)
        got, _, _ = net._tick(x, u, w)
        assert np.array_equal(got, ref_tick(x, u, w, net.d))

    # 2. активация: значения, округление половины от нуля, нечётность
    assert act8(np.array([0, 1, 7, 8, 63, 64, 127], np.int32)).tolist() == [0, 0, 0, 1, 31, 32, 126]
    assert act8(np.array([-8, -64, -127], np.int32)).tolist() == [-1, -32, -126]
    z = np.arange(1, IMAX + 1, dtype=np.int32)
    assert np.array_equal(act8(-z).astype(np.int32), -act8(z).astype(np.int32))
    assert act8(np.array([IMIN], np.int32))[0] == IMIN

    # 3. клипинг сообщения и клипинг суммы до активации
    n4 = HypercubeNet(2, 1, 1, N=1, M=1, seed=0)
    z2 = np.zeros(4, np.int8)
    w = np.zeros((4, 2), np.int8)
    # 3a. каждое сообщение клипируется отдельно: 1016 -> 127, -1000 -> -128
    x = np.array([0, IMAX, -125, 0], np.int8)
    w[1, 0] = 0b1100  # sign +, left, mag 3
    w[2, 1] = 0b1100
    got, cache, _ = n4._tick(x, z2, w)
    assert cache[4][0] == -1, cache[4]        # 127 + (-128), а не 1016 - 1000
    assert got[0] == 0
    # 3b. сумма клипируется один раз: 127 + 127 -> 127, затем act -> 126
    x = np.array([0, IMAX, IMAX, 0], np.int8)
    w[:] = 0  # identity
    got, cache, _ = n4._tick(x, z2, w)
    assert cache[4][0] == IMAX, cache[4]
    assert got[0] == 126
    # 3c. внешний вход складывается с состоянием и клипируется до int8
    one = HypercubeNet(1, 1, 1, N=1, M=1, seed=0)
    got, cache, _ = one._tick(np.array([100, 0], np.int8),
                              np.array([100, 0], np.int8),
                              np.zeros((2, 1), np.int8))
    assert cache[0].tolist() == [IMAX, 0]
    assert got.tolist() == [0, 126]

    # 4. режимы дают одинаковый ответ при совпадающих тактах
    n2 = HypercubeNet(3, 1, 1, N=2, M=2, seed=3)
    v = np.array([50], np.int8)
    assert np.array_equal(n2.infer(v), n2.periodic(v, 1)[0])
    assert np.array_equal(n2.infer(v), n2.stream([v])[0])
    assert n2.infer(v).dtype == np.int8 and n2.infer(v).shape == (1,)

    # 5. прямой проход обучения совпадает с инференсом
    assert n2._bptt([v], [n2.infer(v)], n2.N)[0] == 0.0
    assert n2.fit_periodic(v, [n2.infer(v)], epochs=1, lr=0.05) == 0.0

    # 6. аналитический градиент на одном такте: d=1, m=0, знак +
    tnet = HypercubeNet(1, 1, 1, N=1, M=1, seed=0)
    tnet.master[:] = 0.0
    v, y = np.array([100], np.int8), [0]
    loss, g = tnet._bptt([v], [y], 1)
    f = float(act8(np.array([100], np.int32))[0])
    df = 100 / 64.0
    assert abs(loss - f * f) < 1e-9
    j = tnet.outputs[0] ^ 1
    up = 2 * f * df
    assert np.isclose(g[j, 0, 0], -2 * 100 * up)
    assert np.isclose(g[j, 0, 1], 0.0)
    assert np.isclose(g[j, 0, 2], LN2 * 100 * up)
    assert np.isclose(g[j, 0, 3], 2 * LN2 * 100 * up)
    assert np.allclose(g[tnet.outputs[0], 0, :], 0.0)

    # 7. обучение уменьшает ошибку на достижимой цели
    snet = HypercubeNet(2, 1, 1, N=2, M=2, seed=11)
    snet.set_masters_from_codes(np.zeros((snet.n, snet.d), np.int8))
    v, y = np.array([50], np.int8), [126]
    before = snet._bptt([v], [y], snet.N)[0]
    after = snet.fit([v], [y], epochs=100, lr=0.1, M=snet.N)
    assert after < before, (before, after)
    assert int(snet.infer(v)[0]) == 126

    # 8. размещение
    I, O = place(2, 2, 3)
    assert len(set(I) | set(O)) == 4 and not set(I) & set(O)
    dist = [[(i ^ j).bit_count() for j in range(8)] for i in range(8)]
    best = max(
        sum(dist[i][o] for i in I2 for o in O2)
        - sum(dist[a][b] for a, b in itertools.combinations(I2, 2))
        - sum(dist[a][b] for a, b in itertools.combinations(O2, 2))
        for I2 in itertools.combinations(range(8), 2)
        for O2 in itertools.combinations([v for v in range(8) if v not in I2], 2)
    )
    f = (
        sum(dist[i][o] for i in I for o in O)
        - sum(dist[a][b] for a, b in itertools.combinations(I, 2))
        - sum(dist[a][b] for a, b in itertools.combinations(O, 2))
    )
    assert f == best

    # 9. вход вне int8 отвергается явно
    try:
        n2.infer(np.array([1000], np.int16))
    except ValueError:
        pass
    else:
        raise AssertionError("вход вне int8 должен отвергаться")

    print(f"selftest: ok ({len(net.inputs)} inputs, {len(net.outputs)} outputs; "
          f"loss {before:.4f} -> {after:.4f}; output {int(snet.infer(v)[0])})")


def _demo(args):
    net = HypercubeNet(args.d, args.p, args.q, N=args.N, M=args.M, seed=args.seed)
    print("I =", net.inputs, "O =", net.outputs)
    print("weight codes =")
    print(net.weights())
    rng = np.random.default_rng(args.seed)
    v = rng.integers(-100, 101, size=args.p).astype(np.int8)
    print("mode 1:", net.infer(v))
    print("mode 2:", net.periodic(v, 3).tolist())
    vs = rng.integers(-100, 101, size=(3, args.p)).astype(np.int8)
    print("mode 3:", net.stream(vs).tolist())


def _train_demo(args):
    net = HypercubeNet(args.d, args.p, args.q, N=args.N, M=args.N, seed=args.seed)
    net.master[:] = 0.0
    rng = np.random.default_rng(args.seed)
    vs = [rng.integers(-100, 101, size=args.p).astype(np.int8) for _ in range(8)]
    ys = [rng.integers(-100, 101, size=args.q) for _ in vs]
    for epoch in range(1, 201):
        loss = net.fit_mode1(vs, ys, epochs=1, lr=args.lr)
        if epoch % 20 == 0:
            print(f"epoch {epoch:3d}  loss {loss:.3f}")


def main():
    ap = argparse.ArgumentParser(description="HNIN: гиперкубическая int8-сеть")
    sp = ap.add_subparsers(dest="cmd", required=True)
    st = sp.add_parser("selftest")
    st.set_defaults(fn=lambda a: _selftest())
    dm = sp.add_parser("demo")
    dm.add_argument("--d", type=int, default=4)
    dm.add_argument("--p", type=int, default=2)
    dm.add_argument("--q", type=int, default=2)
    dm.add_argument("--N", type=int, default=3)
    dm.add_argument("--M", type=int, default=2)
    dm.add_argument("--seed", type=int, default=0)
    dm.set_defaults(fn=_demo)
    tr = sp.add_parser("train")
    tr.add_argument("--d", type=int, default=3)
    tr.add_argument("--p", type=int, default=1)
    tr.add_argument("--q", type=int, default=1)
    tr.add_argument("--N", type=int, default=3)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--lr", type=float, default=0.05)
    tr.set_defaults(fn=_train_demo)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()