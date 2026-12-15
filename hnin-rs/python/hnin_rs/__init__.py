"""Python-библиотека-обёртка над оптимизированным Rust-ядром HNIN.

Использование:
    from hnin_rs import HypercubeNet

    net = HypercubeNet(d=4, p=1, q=1, N=4, M=4, seed=0)
    y = net.infer(np.array([10], dtype=np.int8))
    score, codes = net.memetic_ga(vs_train, ys_train, val=(vs_val, ys_val))
    ens = net.train_ensemble(vs_train, ys_train, val=(vs_val, ys_val))
    pred = ens.predict(vs_test)

Библиотека загружает `libhnin_rs.so` из `hnin-rs/target/release` или из
переменной окружения `HNIN_RS_LIB`. Для сборки: `cd hnin-rs && cargo build --release`.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import weakref
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

__version__ = "0.1.0"
__all__ = [
    "HypercubeNet",
    "Ensemble",
    "EnsembleMember",
    "GaConfig",
    "StreamSeedResult",
    "build_library",
    "library_path",
    "act8",
    "ref_tick",
]

PI32 = ctypes.POINTER(ctypes.c_int32)
PI8 = ctypes.POINTER(ctypes.c_int8)
PU8 = ctypes.POINTER(ctypes.c_uint8)
PF32 = ctypes.POINTER(ctypes.c_float)
PF64 = ctypes.POINTER(ctypes.c_double)
PSIZE = ctypes.POINTER(ctypes.c_size_t)


class _CGaConfig(ctypes.Structure):
    _fields_ = [
        ("pop", ctypes.c_size_t),
        ("generations", ctypes.c_size_t),
        ("elite", ctypes.c_size_t),
        ("tournament", ctypes.c_size_t),
        ("crossover", ctypes.c_double),
        ("block_cross", ctypes.c_int32),
        ("mutation_max", ctypes.c_size_t),
        ("seed", ctypes.c_uint64),
        ("screen_size", ctypes.c_size_t),
        ("eval_size", ctypes.c_size_t),
        ("promote", ctypes.c_size_t),
        ("local_top", ctypes.c_size_t),
        ("local_steps", ctypes.c_size_t),
        ("local_budgets", PSIZE),
        ("local_budgets_len", ctypes.c_size_t),
        ("immigrants", ctypes.c_size_t),
        ("patience", ctypes.c_int64),
        ("tol", ctypes.c_double),
        ("chunk", ctypes.c_size_t),
        ("act_floor", ctypes.c_float),
        ("verbose", ctypes.c_int32),
    ]


class _CStreamGaConfig(ctypes.Structure):
    _fields_ = [
        ("pop", ctypes.c_size_t),
        ("generations", ctypes.c_size_t),
        ("elite", ctypes.c_size_t),
        ("mutation_max", ctypes.c_size_t),
        ("local_top", ctypes.c_size_t),
        ("local_steps", ctypes.c_size_t),
        ("immigrants", ctypes.c_size_t),
        ("seed_offset", ctypes.c_uint64),
        ("seed_count", ctypes.c_size_t),
        ("threads", ctypes.c_size_t),
        ("act_floor", ctypes.c_float),
    ]


class _CEnsembleConfig(ctypes.Structure):
    _fields_ = [
        ("ga", _CGaConfig),
        ("members", ctypes.c_size_t),
        ("threads", ctypes.c_size_t),
        ("seed_offset", ctypes.c_uint64),
        ("max_k", ctypes.c_size_t),
    ]


def _candidate_library_paths() -> list[pathlib.Path]:
    here = pathlib.Path(__file__).resolve()
    names = ["libhnin_rs.so", "libhnin_rs.dylib", "hnin_rs.dll"]
    paths: list[pathlib.Path] = []
    env = os.environ.get("HNIN_RS_LIB")
    if env:
        paths.append(pathlib.Path(env))
    crate_dir = here.parents[2]  # hnin-rs/
    for name in names:
        paths.append(here.parent / name)
        paths.append(crate_dir / "target" / "release" / name)
        paths.append(crate_dir / "target" / "debug" / name)
    return paths


def library_path() -> pathlib.Path:
    for p in _candidate_library_paths():
        if p.is_file():
            return p
    raise FileNotFoundError(
        "не найден libhnin_rs. Соберите: cd hnin-rs && cargo build --release "
        "или задайте HNIN_RS_LIB"
    )


def build_library() -> pathlib.Path:
    """Собрать release-библиотеку через cargo и вернуть путь к ней."""
    crate = pathlib.Path(__file__).resolve().parents[2]
    subprocess.run(["cargo", "build", "--release"], cwd=str(crate), check=True)
    for p in _candidate_library_paths():
        if p.is_file():
            return p
    raise FileNotFoundError("после сборки библиотека не найдена")


def _load_library() -> ctypes.CDLL:
    try:
        path = library_path()
    except FileNotFoundError:
        if os.environ.get("HNIN_RS_NO_AUTOBUILD", "") in ("1", "true"):
            raise
        path = build_library()
    lib = ctypes.CDLL(str(path))
    _configure(lib)
    return lib


def _configure(lib: ctypes.CDLL) -> None:
    c_size = ctypes.c_size_t
    c_u64 = ctypes.c_uint64
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double
    c_vp = ctypes.c_void_p

    lib.hnin_last_error.restype = ctypes.c_char_p
    lib.hnin_default_ga_config.restype = _CGaConfig
    lib.hnin_default_ga_config.argtypes = []

    def proto(name, restype, *argtypes):
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = list(argtypes)

    proto("hnin_new", c_vp, c_size, c_size, c_size, c_size, c_size, PSIZE, PSIZE, c_u64)
    proto("hnin_free", None, c_vp)
    for name in ("hnin_d", "hnin_n", "hnin_p", "hnin_q", "hnin_period", "hnin_delay"):
        proto(name, c_size, c_vp)
    for name in ("hnin_get_inputs", "hnin_get_outputs"):
        proto(name, c_i32, c_vp, PSIZE)
    proto("hnin_get_codes", c_i32, c_vp, PU8)
    proto("hnin_set_codes", c_i32, c_vp, PU8)
    proto("hnin_infer", c_i32, c_vp, PI8, PI8)
    proto("hnin_periodic", c_i32, c_vp, PI8, c_size, PI8)
    proto("hnin_stream", c_i32, c_vp, PI8, c_size, PI8)
    proto("hnin_eval_codes_scalar", c_i32, c_vp, PU8, c_size, PI8, c_size, PI8)
    proto("hnin_eval_periodic_codes", c_i32, c_vp, PU8, c_size, PI8, c_size, c_size, PI8)
    proto("hnin_bptt_periodic", c_i32, c_vp, PU8, PI8, c_size, PF32, PF32, c_size, c_f32, PF64, PF32)
    proto("hnin_eval_stream_codes", c_i32, c_vp, PU8, c_size, PI8, c_size, PI8)
    proto("hnin_bptt_stream", c_i32, c_vp, PU8, PI8, c_size, PF32, c_f32, PF64, PF32)
    proto("hnin_rmse_code", c_i32, c_vp, PU8, PI8, c_size, PF32, PF64)
    proto("hnin_memetic_ga", c_i32, c_vp, PI8, PF32, c_size, PI8, PF32, c_size,
          ctypes.POINTER(_CGaConfig), PF64, PU8)
    proto("hnin_fit", c_i32, c_vp, PI8, PF32, c_size, c_size, c_f32, c_i64, PF64)
    proto("hnin_fit_periodic", c_i32, c_vp, PI8, PF32, c_size, c_size, c_f32, c_i64, PF64)
    proto("hnin_fit_mode1", c_i32, c_vp, PI8, PF32, c_size, c_size, c_f32,
          PI8, PF32, c_size, PF64)
    proto("hnin_ste_descent", c_i32, c_vp, PI8, PF32, c_size, c_size, c_size,
          c_i64, c_size, c_u64, c_f32, c_f64, c_size, c_f64, c_i32, PF64, PSIZE)
    proto("hnin_refine_pairs", c_i32, c_vp, PI8, PF32, c_size, c_size, c_size,
          c_f64, PF64, PSIZE)
    proto("hnin_ref_tick", c_i32, PI8, PI8, PU8, c_size, PI8)
    proto("hnin_act8", c_i32, PI32, c_size, PI8)
    proto("hnin_ensemble_train", c_vp, c_vp, PI8, PF32, c_size, PI8, PF32, c_size,
          ctypes.POINTER(_CEnsembleConfig))
    proto("hnin_ensemble_free", None, c_vp)
    proto("hnin_ensemble_member_count", c_size, c_vp)
    proto("hnin_ensemble_selected_k", c_size, c_vp)
    proto("hnin_ensemble_val_rmse", c_f64, c_vp)
    proto("hnin_ensemble_member_seed", c_u64, c_vp, c_size)
    proto("hnin_ensemble_member_score", c_f64, c_vp, c_size)
    proto("hnin_ensemble_member_elapsed", c_f64, c_vp, c_size)
    proto("hnin_ensemble_member_codes", c_i32, c_vp, c_size, PU8)
    proto("hnin_ensemble_predict_top", c_i32, c_vp, c_size, PI8, c_size, PI8)
    proto("hnin_ensemble_best_codes", c_i32, c_vp, PU8)
    proto("hnin_stream_ga_seeds", c_i32, c_vp, PI8, c_size, c_size, PF32,
          PI8, c_size, PF32, PF32, ctypes.POINTER(_CStreamGaConfig),
          PF64, PU8, PF64)


_LIB = _load_library()


def _last_error() -> str:
    b = _LIB.hnin_last_error()
    if not b:
        return "unknown Rust error"
    return b.decode("utf-8", "replace")


def _check(status: int) -> None:
    if status != 0:
        raise RuntimeError(_last_error())


def _ptr_i8(a: np.ndarray):
    return a.ctypes.data_as(PI8)


def _ptr_u8(a: np.ndarray):
    return a.ctypes.data_as(PU8)


def _ptr_f32(a: np.ndarray):
    return a.ctypes.data_as(PF32)


def _as_i8(x, name: str = "input") -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name}: ожидается целочисленный массив")
    if arr.size and (int(arr.min()) < -128 or int(arr.max()) > 127):
        raise ValueError(f"{name}: значения должны быть в диапазоне int8 [-128, 127]")
    return np.ascontiguousarray(arr, dtype=np.int8)


def _as_u8_codes(x, name: str = "codes") -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name}: ожидается целочисленный массив кодов")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 15):
        raise ValueError(f"{name}: коды весов должны быть в диапазоне 0..15")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _as_f32(x, name: str = "ys") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return np.ascontiguousarray(arr.ravel(), dtype=np.float32)


def _default_ga_config() -> _CGaConfig:
    return _LIB.hnin_default_ga_config()


def _set_ga_fields(
    cfg: _CGaConfig,
    *,
    pop=32,
    generations=30,
    elite=4,
    tournament=3,
    crossover=0.7,
    block_cross=True,
    mutation_max=8,
    screen_size=64,
    eval_size=256,
    promote=8,
    local_top=2,
    local_steps=2,
    local_budgets=(1, 4, 16, 64),
    immigrants=2,
    patience=20,
    tol=1e-9,
    chunk=64,
    act_floor=8.0,
    verbose=False,
    seed=0,
):
    budgets = (ctypes.c_size_t * len(local_budgets))(*[int(b) for b in local_budgets])
    cfg.pop = int(pop)
    cfg.generations = int(generations)
    cfg.elite = int(elite)
    cfg.tournament = int(tournament)
    cfg.crossover = float(crossover)
    cfg.block_cross = 1 if block_cross else 0
    cfg.mutation_max = int(mutation_max)
    cfg.seed = int(seed)
    cfg.screen_size = int(screen_size)
    cfg.eval_size = int(eval_size)
    cfg.promote = int(promote)
    cfg.local_top = int(local_top)
    cfg.local_steps = int(local_steps)
    cfg.local_budgets = ctypes.cast(budgets, PSIZE)
    cfg.local_budgets_len = len(local_budgets)
    cfg.immigrants = int(immigrants)
    cfg.patience = -1 if patience is None else int(patience)
    cfg.tol = float(tol)
    cfg.chunk = int(chunk)
    cfg.act_floor = float(act_floor)
    cfg.verbose = 1 if verbose else 0
    return budgets  # caller must keep alive during FFI call


class GaConfig:
    """Набор параметров memetic_ga с значениями по умолчанию Rust-реализации."""

    def __init__(
        self, *, pop=32, generations=30, elite=4, tournament=3, crossover=0.7,
        block_cross=True, mutation_max=8, seed=0, screen_size=64, eval_size=256,
        promote=8, local_top=2, local_steps=2, local_budgets=(1, 4, 16, 64),
        immigrants=2, patience=20, tol=1e-9, chunk=64, act_floor=8.0,
        verbose=False,
    ):
        self.__dict__.update(locals())
        del self.__dict__["self"]


@dataclass
class StreamSeedResult:
    seed: int
    score: float
    codes: np.ndarray
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class EnsembleMember:
    index: int
    seed: int
    score: float
    elapsed_s: float
    codes: np.ndarray


class Ensemble:
    """Результат параллельного ансамблевого обучения в Rust."""

    def __init__(self, handle: int, q: int, n: int, d: int):
        self._ptr = handle
        self._q = q
        self.n = n
        self.d = d
        self._finalizer = weakref.finalize(self, _LIB.hnin_ensemble_free, handle)
        count = int(_LIB.hnin_ensemble_member_count(handle))
        self.selected_k = int(_LIB.hnin_ensemble_selected_k(handle))
        self.val_rmse = float(_LIB.hnin_ensemble_val_rmse(handle))
        members = []
        for i in range(count):
            raw = np.empty(n * d, dtype=np.uint8)
            _check(_LIB.hnin_ensemble_member_codes(handle, i, _ptr_u8(raw)))
            members.append(
                EnsembleMember(
                    index=i,
                    seed=int(_LIB.hnin_ensemble_member_seed(handle, i)),
                    score=float(_LIB.hnin_ensemble_member_score(handle, i)),
                    elapsed_s=float(_LIB.hnin_ensemble_member_elapsed(handle, i)),
                    codes=raw.astype(np.int8).reshape(n, d).copy(),
                )
            )
        self.members = members
        self.best = members[0] if members else None

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def predict(self, vs, k: Optional[int] = None) -> np.ndarray:
        """Предсказание ансамбля (усреднение лучших k участников)."""
        if not self._finalizer.alive:
            raise RuntimeError("Ensemble уже закрыт")
        vs_arr = _as_i8(vs, "vs")
        if vs_arr.ndim != 1:
            raise ValueError("vs должен быть одномерным массивом скалярных входов")
        p_count = vs_arr.size
        k_use = self.selected_k if k is None else int(k)
        if k_use < 1 or k_use > len(self.members):
            raise ValueError(f"k должно быть в диапазоне 1..{len(self.members)}")
        out = np.empty(p_count * self._q, dtype=np.int8)
        _check(_LIB.hnin_ensemble_predict_top(
            self._ptr, k_use, _ptr_i8(vs_arr), p_count, _ptr_i8(out)))
        if self._q == 1:
            return out
        return out.reshape(p_count, self._q)


class HypercubeNet:
    """Обёртка над `HypercubeNet` из Rust-ядра."""

    def __init__(
        self, d=3, p=1, q=1, N=1, M=1, inputs=None, outputs=None, seed=0,
    ):
        if (inputs is None) != (outputs is None):
            raise ValueError("inputs и outputs задаются вместе")
        in_arr = out_arr = None
        in_ptr = out_ptr = None
        if inputs is not None:
            in_arr = np.ascontiguousarray(np.asarray(inputs, dtype=np.uint64).ravel())
            out_arr = np.ascontiguousarray(np.asarray(outputs, dtype=np.uint64).ravel())
            in_ptr = in_arr.ctypes.data_as(PSIZE)
            out_ptr = out_arr.ctypes.data_as(PSIZE)
        ptr = _LIB.hnin_new(
            int(d), int(p), int(q), int(N), int(M), in_ptr, out_ptr, int(seed)
        )
        if not ptr:
            raise RuntimeError(_last_error())
        self._ptr = ptr
        self._finalizer = weakref.finalize(self, _LIB.hnin_free, ptr)
        self.d = int(_LIB.hnin_d(ptr))
        self.n = int(_LIB.hnin_n(ptr))
        self.p = int(_LIB.hnin_p(ptr))
        self.q = int(_LIB.hnin_q(ptr))
        self.N = int(_LIB.hnin_period(ptr))
        self.M = int(_LIB.hnin_delay(ptr))
        insc = (ctypes.c_size_t * self.p)()
        outsc = (ctypes.c_size_t * self.q)()
        _check(_LIB.hnin_get_inputs(ptr, insc))
        _check(_LIB.hnin_get_outputs(ptr, outsc))
        self.inputs = tuple(int(x) for x in insc)
        self.outputs = tuple(int(x) for x in outsc)

    def _ensure(self) -> int:
        if not self._finalizer.alive:
            raise RuntimeError("HypercubeNet уже закрыт")
        return self._ptr

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def weights(self) -> np.ndarray:
        ptr = self._ensure()
        raw = np.empty(self.n * self.d, dtype=np.uint8)
        _check(_LIB.hnin_get_codes(ptr, _ptr_u8(raw)))
        return raw.astype(np.int8).reshape(self.n, self.d)

    def bits(self) -> np.ndarray:
        codes = self.weights().astype(np.uint8)
        return ((codes[..., None] >> np.arange(4, dtype=np.uint8)) & 1).astype(np.int8)

    def set_masters_from_codes(self, codes) -> np.ndarray:
        ptr = self._ensure()
        arr = np.asarray(codes)
        if arr.shape != (self.n, self.d):
            raise ValueError(f"ожидался код {(self.n, self.d)}, получено {arr.shape}")
        arr = _as_u8_codes(arr)
        _check(_LIB.hnin_set_codes(ptr, _ptr_u8(arr)))
        return self.weights()

    def infer(self, v) -> np.ndarray:
        ptr = self._ensure()
        va = _as_i8(v, "v").ravel()
        if va.size != self.p:
            raise ValueError(f"входной вектор должен иметь длину {self.p}")
        out = np.empty(self.q, dtype=np.int8)
        _check(_LIB.hnin_infer(ptr, _ptr_i8(va), _ptr_i8(out)))
        return out

    def periodic(self, v, count: int) -> np.ndarray:
        ptr = self._ensure()
        va = _as_i8(v, "v").ravel()
        if va.size != self.p:
            raise ValueError(f"входной вектор должен иметь длину {self.p}")
        if count < 0:
            raise ValueError("count должен быть >= 0")
        out = np.empty(int(count) * self.q, dtype=np.int8)
        _check(_LIB.hnin_periodic(ptr, _ptr_i8(va), int(count), _ptr_i8(out)))
        return out.reshape(int(count), self.q)

    def stream(self, vs) -> np.ndarray:
        ptr = self._ensure()
        arr = _as_i8(vs, "vs")
        if arr.ndim == 1 and self.p == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] != self.p:
            raise ValueError(f"vs должен иметь форму (K, {self.p})")
        count = arr.shape[0]
        flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.int8)
        out = np.empty(count * self.q, dtype=np.int8)
        _check(_LIB.hnin_stream(ptr, _ptr_i8(flat), count, _ptr_i8(out)))
        return out.reshape(count, self.q)

    def eval_codes(self, codes, vs) -> np.ndarray:
        ptr = self._ensure()
        if self.p != 1:
            raise ValueError("eval_codes рассчитан на p=1")
        ca = _as_u8_codes(codes, "codes")
        if ca.ndim == 2:
            ca = ca[None]
        if ca.ndim != 3 or ca.shape[1:] != (self.n, self.d):
            raise ValueError(f"codes должен иметь форму (B, {self.n}, {self.d})")
        va = _as_i8(vs, "vs")
        if va.ndim != 1:
            raise ValueError("vs должен быть одномерным массивом скалярных входов")
        B, P = ca.shape[0], va.size
        flat = np.ascontiguousarray(ca.reshape(-1), dtype=np.uint8)
        out = np.empty(B * P * self.q, dtype=np.int8)
        _check(_LIB.hnin_eval_codes_scalar(ptr, _ptr_u8(flat), B, _ptr_i8(va), P, _ptr_i8(out)))
        if self.q == 1:
            return out.reshape(B, P)
        return out.reshape(B, P, self.q)

    def eval_periodic_codes(self, codes, vs, count: int) -> np.ndarray:
        """Батчевый прямой проход режима 2: коды (B,n,d), входы (P,) или (P,p), count выходов."""
        ptr = self._ensure()
        ca = _as_u8_codes(codes, "codes")
        if ca.ndim == 2:
            ca = ca[None]
        if ca.ndim != 3 or ca.shape[1:] != (self.n, self.d):
            raise ValueError(f"codes должен иметь форму (B, {self.n}, {self.d})")
        va = _as_i8(vs, "vs")
        if self.p == 1 and va.ndim == 1:
            va = va.reshape(-1, 1)
        if va.ndim != 2 or va.shape[1] != self.p:
            raise ValueError(f"vs должен иметь форму (P, {self.p})")
        if count < 0:
            raise ValueError("count должен быть >= 0")
        B, P = ca.shape[0], va.shape[0]
        flat_c = np.ascontiguousarray(ca.reshape(-1), dtype=np.uint8)
        flat_v = np.ascontiguousarray(va.reshape(-1), dtype=np.int8)
        out = np.empty(B * P * int(count) * self.q, dtype=np.int8)
        _check(_LIB.hnin_eval_periodic_codes(
            ptr, _ptr_u8(flat_c), B, _ptr_i8(flat_v), P, int(count), _ptr_i8(out)))
        out = out.reshape(B, P, int(count), self.q)
        if self.q == 1:
            return out[..., 0]
        return out

    def bptt_periodic(self, codes, vs, ys, count: int, act_floor: float = 8.0, weights=None):
        """STE-BPTT режима 2 по кодам (n,d): возвращает (MSE, grad (n,d,4))."""
        ptr = self._ensure()
        ca = _as_u8_codes(codes, "codes")
        if ca.shape != (self.n, self.d):
            raise ValueError(f"codes должен иметь форму ({self.n}, {self.d})")
        va = _as_i8(vs, "vs")
        if self.p == 1 and va.ndim == 1:
            va = va.reshape(-1, 1)
        if va.ndim != 2 or va.shape[1] != self.p:
            raise ValueError(f"vs должен иметь форму (P, {self.p})")
        P = va.shape[0]
        ya = _as_f32(ys, "ys")
        if ya.size != P * int(count) * self.q:
            raise ValueError("неверная форма ys")
        if weights is not None:
            wa = _as_f32(weights, "weights")
            if wa.size != ya.size:
                raise ValueError("неверная форма weights")
            w_ptr = wa.ctypes.data_as(PF32)
        else:
            w_ptr = None
        loss = ctypes.c_double()
        grad = np.empty(self.n * self.d * 4, dtype=np.float32)
        _check(_LIB.hnin_bptt_periodic(
            ptr, _ptr_u8(np.ascontiguousarray(ca.reshape(-1), dtype=np.uint8)),
            _ptr_i8(np.ascontiguousarray(va.reshape(-1), dtype=np.int8)), P,
            _ptr_f32(ya), w_ptr, int(count), float(act_floor),
            ctypes.byref(loss), grad.ctypes.data_as(PF32)))
        return float(loss.value), grad.reshape(self.n, self.d, 4)

    def eval_stream_codes(self, codes, vs) -> np.ndarray:
        """Батчевый точный проход режима 3: коды (B,n,d), поток vs (K,) или (K,p)."""
        ptr = self._ensure()
        ca = _as_u8_codes(codes, "codes")
        if ca.ndim == 2:
            ca = ca[None]
        if ca.ndim != 3 or ca.shape[1:] != (self.n, self.d):
            raise ValueError(f"codes должен иметь форму (B, {self.n}, {self.d})")
        va = _as_i8(vs, "vs")
        if self.p == 1 and va.ndim == 1:
            va = va.reshape(-1, 1)
        if va.ndim != 2 or va.shape[1] != self.p:
            raise ValueError(f"vs должен иметь форму (K, {self.p})")
        B, K = ca.shape[0], va.shape[0]
        flat_c = np.ascontiguousarray(ca.reshape(-1), dtype=np.uint8)
        flat_v = np.ascontiguousarray(va.reshape(-1), dtype=np.int8)
        out = np.empty(B * K * self.q, dtype=np.int8)
        _check(_LIB.hnin_eval_stream_codes(
            ptr, _ptr_u8(flat_c), B, _ptr_i8(flat_v), K, _ptr_i8(out)))
        out = out.reshape(B, K, self.q)
        if self.q == 1:
            return out[..., 0]
        return out

    def bptt_stream(self, codes, vs, ys, act_floor: float = 8.0):
        """STE-BPTT режима 3 по кодам (n,d): возвращает (MSE, grad (n,d,4))."""
        ptr = self._ensure()
        ca = _as_u8_codes(codes, "codes")
        if ca.shape != (self.n, self.d):
            raise ValueError(f"codes должен иметь форму ({self.n}, {self.d})")
        va = _as_i8(vs, "vs")
        if self.p == 1 and va.ndim == 1:
            va = va.reshape(-1, 1)
        if va.ndim != 2 or va.shape[1] != self.p:
            raise ValueError(f"vs должен иметь форму (K, {self.p})")
        K = va.shape[0]
        ya = _as_f32(ys, "ys")
        if ya.size != K * self.q:
            raise ValueError("неверная форма ys")
        loss = ctypes.c_double()
        grad = np.empty(self.n * self.d * 4, dtype=np.float32)
        _check(_LIB.hnin_bptt_stream(
            ptr, _ptr_u8(np.ascontiguousarray(ca.reshape(-1), dtype=np.uint8)),
            _ptr_i8(np.ascontiguousarray(va.reshape(-1), dtype=np.int8)), K,
            _ptr_f32(ya), float(act_floor),
            ctypes.byref(loss), grad.ctypes.data_as(PF32)))
        return float(loss.value), grad.reshape(self.n, self.d, 4)

    def stream_ga_seeds(
        self, vs, ys, val_vs, val_ys, *, pop=64, generations=400,
        elite=4, mutation_max=4, local_top=1, local_steps=2,
        immigrants=4, seed_offset=0, seed_count=40, threads=0,
        act_floor=8.0, weights=None,
    ):
        """Параллельный в Rust перебор seed'ов GA для режима 3 (stream).

        vs: (S, L, p) int8, ys: (S, L, q) float; val_vs/val_ys аналогично.
        weights: необязательные веса выходов формы (L, q) (маска по позициям).
        Возвращает список StreamSeedResult(seed, score, codes, elapsed_s).
        """
        ptr = self._ensure()
        va = _as_i8(vs, "vs")
        if va.ndim == 2 and self.p == 1:
            va = va[:, :, None]
        if va.ndim != 3 or va.shape[2] != self.p:
            raise ValueError(f"vs должен иметь форму (S, L, {self.p})")
        S, L, _ = va.shape
        if S == 0 or L == 0:
            raise ValueError("нужны непустые vs")
        ya = _as_f32(ys, "ys")
        if ya.size != S * L * self.q:
            raise ValueError(f"ys должен иметь размер S*L*{self.q}")
        y_a = np.ascontiguousarray(np.asarray(ys, dtype=np.float32).reshape(S, L, self.q))
        vva = _as_i8(val_vs, "val_vs")
        if vva.ndim == 2 and self.p == 1:
            vva = vva[:, :, None]
        if vva.ndim != 3 or vva.shape[2] != self.p or vva.shape[1] != L:
            raise ValueError(f"val_vs должен иметь форму (SV, {L}, {self.p})")
        SV = vva.shape[0]
        if SV == 0:
            raise ValueError("нужна непустая валидация")
        vya = _as_f32(val_ys, "val_ys")
        if vya.size != SV * L * self.q:
            raise ValueError(f"val_ys должен иметь размер SV*L*{self.q}")
        vy_a = np.ascontiguousarray(np.asarray(val_ys, dtype=np.float32).reshape(SV, L, self.q))
        if weights is None:
            w_ptr = None
        else:
            wa = np.ascontiguousarray(
                np.asarray(weights, dtype=np.float32).reshape(L, self.q)
            )
            w_ptr = wa.ctypes.data_as(PF32)
        cfg = _CStreamGaConfig(
            int(pop), int(generations), int(elite), int(mutation_max),
            int(local_top), int(local_steps), int(immigrants),
            int(seed_offset), int(seed_count), int(threads), float(act_floor),
        )
        scores = np.empty(int(seed_count), dtype=np.float64)
        codes = np.empty(int(seed_count) * self.n * self.d, dtype=np.uint8)
        elapsed = np.empty(int(seed_count), dtype=np.float64)
        _check(_LIB.hnin_stream_ga_seeds(
            ptr,
            _ptr_i8(np.ascontiguousarray(va.reshape(-1), dtype=np.int8)), S, L,
            _ptr_f32(np.ascontiguousarray(y_a.reshape(-1), dtype=np.float32)),
            _ptr_i8(np.ascontiguousarray(vva.reshape(-1), dtype=np.int8)), SV,
            _ptr_f32(np.ascontiguousarray(vy_a.reshape(-1), dtype=np.float32)),
            w_ptr,
            ctypes.byref(cfg),
            scores.ctypes.data_as(PF64), _ptr_u8(codes), elapsed.ctypes.data_as(PF64),
        ))
        codes = codes.reshape(int(seed_count), self.n, self.d).astype(np.int8)
        return [
            StreamSeedResult(int(seed_offset + i), float(scores[i]),
                             codes[i].copy(), float(elapsed[i]))
            for i in range(int(seed_count))
        ]

    def rmse_code(self, codes, vs, ys) -> float:
        ptr = self._ensure()
        ca = _as_u8_codes(codes, "codes").reshape(-1)
        if ca.size != self.n * self.d:
            raise ValueError("неверный размер codes")
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        if ya.size != va.size * self.q:
            raise ValueError("неверный размер ys")
        out = ctypes.c_double()
        _check(_LIB.hnin_rmse_code(ptr, _ptr_u8(ca), _ptr_i8(va), va.size, _ptr_f32(ya), ctypes.byref(out)))
        return float(out.value)

    def memetic_ga(
        self, vs, ys, val=None, pop=32, generations=30, elite=4, tournament=3,
        crossover=0.7, block_cross=True, mutation_max=8, seed=0, screen_size=64,
        eval_size=256, promote=8, local_top=2, local_steps=2,
        local_budgets=(1, 4, 16, 64), immigrants=2, patience=20, tol=1e-9,
        chunk=64, act_floor=8.0, verbose=False,
    ):
        ptr = self._ensure()
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        n = va.size
        if n == 0 or ya.size != n * self.q:
            raise ValueError("нужны непустые vs и ys правильной формы")
        cfg = _default_ga_config()
        _budgets = _set_ga_fields(
            cfg, pop=pop, generations=generations, elite=elite, tournament=tournament,
            crossover=crossover, block_cross=block_cross, mutation_max=mutation_max,
            seed=seed, screen_size=screen_size, eval_size=eval_size, promote=promote,
            local_top=local_top, local_steps=local_steps, local_budgets=local_budgets,
            immigrants=immigrants, patience=patience, tol=tol, chunk=chunk,
            act_floor=act_floor, verbose=verbose,
        )
        if val is None:
            vv_ptr = vy_ptr = None
            n_val = 0
        else:
            vv = _as_i8(val[0], "val_v").ravel()
            vy = _as_f32(val[1], "val_y")
            if vv.size == 0 or vy.size != vv.size * self.q:
                raise ValueError("неверная валидационная выборка")
            vv_ptr, vy_ptr, n_val = _ptr_i8(vv), _ptr_f32(vy), vv.size
        score = ctypes.c_double()
        codes = np.empty(self.n * self.d, dtype=np.uint8)
        _check(_LIB.hnin_memetic_ga(
            ptr, _ptr_i8(va), _ptr_f32(ya), n, vv_ptr, vy_ptr, n_val,
            ctypes.byref(cfg), ctypes.byref(score), _ptr_u8(codes),
        ))
        return float(score.value), codes.astype(np.int8).reshape(self.n, self.d)

    def ste_descent(
        self, vs, ys, max_steps=200, top=16, batch=None, chunk=64, seed=0,
        act_floor=8.0, tau=1.0, patience=3, tol=1e-9, verbose=False,
    ):
        ptr = self._ensure()
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        n = va.size
        if n == 0 or ya.size != n * self.q:
            raise ValueError("нужны непустые vs и ys правильной формы")
        loss = ctypes.c_double()
        moves = ctypes.c_size_t()
        _check(_LIB.hnin_ste_descent(
            ptr, _ptr_i8(va), _ptr_f32(ya), n, int(max_steps), int(top),
            -1 if batch is None else int(batch), int(chunk), int(seed),
            float(act_floor), float(tau), int(patience), float(tol),
            1 if verbose else 0, ctypes.byref(loss), ctypes.byref(moves),
        ))
        return float(loss.value), int(moves.value)

    def refine_pairs(self, vs, ys, max_moves=8, chunk=256, tol=1e-6):
        ptr = self._ensure()
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        n = va.size
        if n == 0 or ya.size != n * self.q:
            raise ValueError("нужны непустые vs и ys правильной формы")
        loss = ctypes.c_double()
        moves = ctypes.c_size_t()
        _check(_LIB.hnin_refine_pairs(
            ptr, _ptr_i8(va), _ptr_f32(ya), n, int(max_moves), int(chunk),
            float(tol), ctypes.byref(loss), ctypes.byref(moves),
        ))
        return float(loss.value), int(moves.value)

    def fit(self, vs, ys, epochs=200, lr=0.1, M=None):
        ptr = self._ensure()
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        n = va.size // self.p
        if n == 0 or va.size % self.p or ya.size != n * self.q:
            raise ValueError("неверная форма vs/ys")
        loss = ctypes.c_double()
        _check(_LIB.hnin_fit(
            ptr, _ptr_i8(va), _ptr_f32(ya), n, int(epochs), float(lr),
            -1 if M is None else int(M), ctypes.byref(loss),
        ))
        return float(loss.value)

    def fit_periodic(self, v, ys, epochs=200, lr=0.1, M=None):
        ptr = self._ensure()
        va = _as_i8(v, "v").ravel()
        if va.size != self.p:
            raise ValueError(f"входной вектор должен иметь длину {self.p}")
        ya = _as_f32(ys, "ys")
        if ya.size == 0 or ya.size % self.q:
            raise ValueError("неверная форма ys")
        n_targets = ya.size // self.q
        loss = ctypes.c_double()
        _check(_LIB.hnin_fit_periodic(
            ptr, _ptr_i8(va), _ptr_f32(ya), n_targets, int(epochs), float(lr),
            -1 if M is None else int(M), ctypes.byref(loss),
        ))
        return float(loss.value)

    def fit_mode1(self, vs, ys, epochs=200, lr=0.1, cal=None):
        ptr = self._ensure()
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        n = va.size
        if n == 0 or ya.size != n * self.q:
            raise ValueError("неверная форма vs/ys")
        if cal is None:
            cv_ptr = cy_ptr = None
            n_cal = 0
        else:
            cv = _as_i8(cal[0], "cal_v").ravel()
            cy = _as_f32(cal[1], "cal_y")
            if cv.size == 0 or cy.size != cv.size * self.q:
                raise ValueError("неверная калибровочная выборка")
            cv_ptr, cy_ptr, n_cal = _ptr_i8(cv), _ptr_f32(cy), cv.size
        loss = ctypes.c_double()
        _check(_LIB.hnin_fit_mode1(
            ptr, _ptr_i8(va), _ptr_f32(ya), n, int(epochs), float(lr),
            cv_ptr, cy_ptr, n_cal, ctypes.byref(loss),
        ))
        return float(loss.value)

    def train_ensemble(
        self, vs, ys, val, members=None, threads=None, max_k=8,
        seed_offset=0, **ga_kwargs,
    ) -> Ensemble:
        ptr = self._ensure()
        if val is None or len(val) != 2:
            raise ValueError("для ансамбля нужна validation-выборка val=(v, y)")
        va = _as_i8(vs, "vs").ravel()
        ya = _as_f32(ys, "ys")
        n = va.size
        if n == 0 or ya.size != n * self.q:
            raise ValueError("нужны непустые vs и ys правильной формы")
        vv = _as_i8(val[0], "val_v").ravel()
        vy = _as_f32(val[1], "val_y")
        if vv.size == 0 or vy.size != vv.size * self.q:
            raise ValueError("неверная валидационная выборка")
        cfg = _default_ga_config()
        _budgets = _set_ga_fields(cfg, **ga_kwargs)
        e_cfg = _CEnsembleConfig()
        e_cfg.ga = cfg
        e_cfg.members = 0 if members is None else int(members)
        e_cfg.threads = 0 if threads is None else int(threads)
        e_cfg.seed_offset = int(seed_offset)
        e_cfg.max_k = int(max_k)
        handle = _LIB.hnin_ensemble_train(
            ptr, _ptr_i8(va), _ptr_f32(ya), n, _ptr_i8(vv), _ptr_f32(vy), vv.size,
            ctypes.byref(e_cfg),
        )
        if not handle:
            raise RuntimeError(_last_error())
        return Ensemble(int(handle), self.q, self.n, self.d)


def act8(s) -> np.ndarray:
    """Точная int8-активация HNIN из Rust-ядра."""
    arr = np.asarray(s)
    shape = arr.shape
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.int32)
    out = np.empty(flat.size, dtype=np.int8)
    _check(_LIB.hnin_act8(
        flat.ctypes.data_as(PI32), flat.size, _ptr_i8(out)
    ))
    return out.reshape(shape)


def ref_tick(x, u, w, d: int) -> np.ndarray:
    """Скалярный эталон одного такта из Rust-ядра."""
    n = 1 << int(d)
    xa = _as_i8(x, "x").ravel()
    ua = _as_i8(u, "u").ravel()
    wa = _as_u8_codes(w, "w").ravel()
    if xa.size != n or ua.size != n or wa.size != n * d:
        raise ValueError("неверные размеры x/u/w")
    out = np.empty(n, dtype=np.int8)
    _check(_LIB.hnin_ref_tick(_ptr_i8(xa), _ptr_i8(ua), _ptr_u8(wa), int(d), _ptr_i8(out)))
    return out
