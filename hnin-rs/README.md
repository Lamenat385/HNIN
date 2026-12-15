# hnin-rs — оптимизированная Rust-реализация HNIN с параллельным ансамблем

Подпапка содержит перенос текущей реализации HNIN на Rust без внешних зависимостей: точная `int8`-арифметика, все три режима инференса, `place`, STE-BPTT, `fit`, `fit_periodic`, `fit_mode1`, `ste_descent`, `refine_pairs`, `memetic_ga`, самопроверка и CLI-эксперименты.

Лицензия — GPL v3, см. `../LICENSE`.

## Сборка

```bash
cd hnin-rs
cargo build --release
```

`.cargo/config.toml` включает `-C target-cpu=native` для использования доступных инструкций CPU (AVX2/AVX-512 и т. п.). В `Cargo.toml` включены `opt-level=3`, `lto="fat"`, `codegen-units=1`.

## Быстрый запуск

```bash
cargo run --release -- selftest
cargo run --release -- demo
```

## Обучение на задачах

### Составная синусоида (`d=4`, `N=M=4`)

```bash
cargo run --release -- train-sine
```

По умолчанию используется конфигурация из Python-эксперимента:

- данные: все 256 входов `v=-128..127`, `x=v/20`, `y=60·(sin x + 0.5·sin 2x + 0.25·sin 3x)`;
- разбиение seed 2026: 154 train / 51 val / 51 test;
- архитектура: `d=4` (`n=16`), `p=q=1`, `N=M=4`, режим 1;
- `memetic_ga`: `pop=64`, `generations=1000`, `screen_size=154`, `eval_size=154`, `promote=16`, `local_top=4`, `local_steps=4`, `local_budgets=(1,4,16,64,256)`, `mutation_max=10`, `immigrants=6`, `elite=6`, `patience=None`;
- ансамбль: по умолчанию `threads = available_parallelism()`, `members = threads * 2`, лучшие `top_k` участников усредняются с округлением, `top_k` выбирается только по валидации.

Основные флаги: `--threads`, `--members`, `--seed-offset`, `--max-k`, `--d`, `--period`, `--pop`, `--generations`, `--screen`, `--eval`, `--promote`, `--local-top`, `--local-steps`, `--mutation`, `--immigrants`, `--elite`, `--patience`, `--verbose`.

### Полином задачи 1 (`d=3`, `N=M=3`)

```bash
cargo run --release -- train-task1
```

Используется тот же ансамблевый алгоритм и разбиение 6000/2000/2000 (`seed=2026`).

## Что оптимизировано

- Таблица сообщений `MSG_LUT[16][256]`: один такт канала — одно чтение LUT вместо сдвига, инверсии знака и клипинга.
- Точная `int8`/`int32` арифметика и совпадение такта со скалярным `ref_tick` проверяются в `selftest`.
- Горячие батчевые проходы работают с переиспользуемыми буферами, без лишних аллокаций на пример; входа/коды лежат плоскими массивами.
- BPTT хранит только необходимые `pre` и `s` для обратного прохода; градиенты и кэши используют `f32` для меньшего объёма памяти.
- Все доступные логические CPU задействуются через `std::thread::scope`: независимые участники ансамбля обучаются параллельно, каждый со своим seed. Память масштабируется произведением числа активных участников на размер батчей (`eval_size`, `promote`) и кэшей BPTT; при необходимости её можно ограничить `--threads`/`--members`.
- Ансамбль выбирает `top_k` по валидации и усредняет целочисленные выходы, что заметно снижает разброс и ошибку на тесте по сравнению с одним запуском.

## Результат прогона на 22 логических CPU

Команда `./target/release/hnin-rs train-sine --max-k 8` (44 независимых участника, 22 рабочих потока):

- суммарное время: `47.6 s` wall, около `14m53s` CPU time;
- лучшая одиночная модель: val RMSE `6.220`, test RMSE `8.912`, MAE `7.419`, `R²=0.9674`;
- выбранный по валидации ансамбль `top_k=6`: val RMSE `4.584`, test RMSE `5.829`, test MAE `4.154`, test `R²=0.9861`.

Для сравнения: Python-реализация прежнего метода давала test RMSE `10.381`, Python `memetic_ga` — `9.835`.

## Python-библиотека-обёртка

Пакет находится в `python/hnin_rs/`, а для удобства импорта из корня репозитория добавлена ссылка `hnin_rs/`. Обёртка использует C ABI (`libhnin_rs.so`) через `ctypes`, без внешних зависимостей кроме NumPy.

```bash
cargo build --release
PYTHONPATH=hnin-rs/python python -c "import hnin_rs; print(hnin_rs.library_path())"
```

Или из корня репозитория просто `python -c "import hnin_rs"`. Пакет также можно установить как библиотеку:

```bash
python -m pip install -e hnin-rs/python
```

Пример использования:

```python
import numpy as np
from hnin_rs import HypercubeNet

net = HypercubeNet(d=4, p=1, q=1, N=4, M=4, seed=0)
y = net.infer(np.array([10], dtype=np.int8))
ys = net.periodic(np.array([10], dtype=np.int8), count=4)
out = net.stream(np.array([[10], [20], [30]], dtype=np.int8))
codes = net.weights()
net.set_masters_from_codes(codes)
score, codes = net.memetic_ga(vs_train, ys_train, val=(vs_val, ys_val))

# Параллельный ансамбль в Rust:
ens = net.train_ensemble(
    vs_train, ys_train, val=(vs_val, ys_val),
    members=22, threads=22, max_k=8,
    pop=64, generations=1000, screen_size=154, eval_size=154,
    promote=16, local_top=4, local_steps=4,
    local_budgets=(1, 4, 16, 64, 256), mutation_max=10,
    immigrants=6, elite=6, patience=None,
)
pred = ens.predict(vs_test)
print(ens.selected_k, ens.val_rmse, [m.score for m in ens.members])
ens.close()
```

`HypercubeNet` экспортирует методы `weights`, `bits`, `set_masters_from_codes`, `infer`, `periodic`, `stream`, `eval_codes`, `eval_periodic_codes`, `eval_stream_codes`, `rmse_code`, `bptt_periodic`, `bptt_stream`, `memetic_ga`, `ste_descent`, `refine_pairs` (возвращает число ходов), `fit`, `fit_periodic`, `fit_mode1` и `train_ensemble`. `eval_periodic_codes` выполняет батчевый точный проход режима 2 для кодов, входов и числа выходов, `eval_stream_codes` — батчевый проход режима 3 по кодам и входному потоку (крупные батчи распараллеливаются по кодам через `std::thread::scope`); `bptt_periodic` и `bptt_stream` — STE-BPTT по кодам для режимов 2 и 3. `stream_ga_seeds` запускает перебор seed'ов меметического GA режима 3 (stream) в нативном Rust-коде с параллельным выполнением по всем доступным CPU (`std::thread::scope`) и возвращает `StreamSeedResult(seed, score, codes, elapsed_s)` для каждого seed'а; необязательный аргумент `weights` формы `(L, q)` задаёт веса позиций выхода в функции ошибки (например, маску прогрева). Если `libhnin_rs.so` не найдена при импорте, обёртка пытается собрать её через `cargo build --release`; путь можно задать переменной `HNIN_RS_LIB`.

## Проверка

```bash
cd hnin-rs
cargo build --release
./target/release/hnin-rs selftest
```

`selftest` проверяет совпадение такта с `ref_tick`, активацию, оба клипинга, согласованность режимов, BPTT, аналитический градиент, обучение достижимой цели, оптимальность `place` и синхронизацию кодов после `memetic_ga`.
