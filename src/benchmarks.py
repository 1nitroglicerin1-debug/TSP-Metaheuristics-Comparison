"""Постановка и проведение сравнительных экспериментов (А, Б, В).

**Эксперимент А — две лиги.** Смешивать в одной таблице чистые метаэвристики
(MMAS, GA, Tabu Search, SA) и гибриды с локальным поиском (MMAS_2OPT, GA_LS,
ILS) нельзя: последние включают 2-opt + Or-opt как часть своего алгоритма
и заведомо выигрывают. Поэтому методы разделены на две лиги.

**Эксперимент Б — равный бюджет времени.** Число итераций у методов разное,
поэтому каждому методу выдаётся одинаковый интервал реального времени
и пишется траектория «лучшая длина от секунд».

**Эксперимент В — профилирование памяти.** Сравниваются теоретический объём
вспомогательных структур, тот же объём плюс общая матрица расстояний
``O(n²)`` float64 и фактический пик, измеренный ``tracemalloc``.

Во всех экспериментах маршрут каждого запуска проходит ``validate_tour``
(строгая перестановка ``0..n-1``): если кроссовер, матрица запретов или
double-bridge возмущение испортят тур, эксперимент упадёт с исключением,
а не запишет красивое, но ложное число.
"""

from __future__ import annotations

import ctypes
import os
import platform
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import numpy as np

from src.aco import ACOConfig, solve_aco
from src.baselines import nearest_neighbor, simulated_annealing
from src.common import RunResult, mean_anytime_curve, summarize_run
from src.ga import GAConfig, solve_ga
from src.ils import ILSConfig, solve_ils
from src.meta_structures import (
    PopulationMatrix,
    SolutionState,
    TabuMatrix,
    estimate_pop_size,
    measure_algorithm_peak,
    pretty_bytes,
)
from src.parser import load_instance, validate_tour
from src.tabu import TabuConfig, solve_tabu

# Зёрна фиксированы: сравнение должно быть воспроизводимым.
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

DATASETS: tuple[str, ...] = ("eil51", "berlin52", "eil76", "kroA100")

# Бюджеты подобраны так, чтобы полный прогон main.py уложился в 1-3 минуты
# (по 5 зёрен на метод, до 7 методов на датасет).
LEAGUE1_BUDGET: dict[str, float] = {
    "eil51": 0.55, "berlin52": 0.60, "eil76": 0.65, "kroA100": 0.85,
}
LEAGUE2_BUDGET: dict[str, float] = {
    "eil51": 0.55, "berlin52": 0.55, "eil76": 0.65, "kroA100": 0.85,
}
# Эксперимент Б: равный бюджет для всех методов внутри одного датасета.
ANYTIME_BUDGET: dict[str, float] = {"berlin52": 0.8, "kroA100": 1.2}

# Эксперимент В: размеры для кривой масштабируемости памяти.
MEMORY_SIZES: tuple[int, ...] = (20, 40, 60, 80, 100, 150, 200)


# --------------------------------------------------------------------------- #
# Описание алгоритма
# --------------------------------------------------------------------------- #
@dataclass
class AlgorithmSpec:
    """Метаданные алгоритма для отчёта и графиков.

    :ivar key: короткое имя ('MMAS', 'GA_LS', ...);
    :ivar label: подпись для графиков;
    :ivar league: 1 — чистые метаэвристики, 2 — гибриды с локальным поиском;
    :ivar build: фабрика, возвращающая функцию ``run(seed) -> RunResult``.
    """

    key: str
    label: str
    league: int
    build: Callable[[np.ndarray, int, float], Callable[[int], RunResult]]


# --------------------------------------------------------------------------- #
# Адаптеры: приводят ACOResult / SAResult к единому контракту RunResult
# --------------------------------------------------------------------------- #
def _monotone(history: list) -> list[tuple[float, float]]:
    """Накопленный минимум по anytime-паре: кривая обязана не ухудшаться."""
    best_so_far = float("inf")
    out: list[tuple[float, float]] = []
    for sec, length in history:
        best_so_far = min(best_so_far, float(length))
        out.append((float(sec), best_so_far))
    return out


def _wrap_aco(method: str, dist: np.ndarray, n: int, seed: int, budget: float) -> RunResult:
    """Обёртка над MMAS / MMAS_2OPT из курсовой.

    ``ACOResult`` не содержит anytime-кривой в нужном формате, поэтому она
    берётся из ``extra['anytime']`` (добавлено при переносе модуля).
    """
    _, nn_length = nearest_neighbor(dist)
    res = solve_aco(dist, method, ACOConfig(seed=seed, time_budget_sec=budget),
                    init_tour_length=nn_length)
    validate_tour(res.best_route, n)

    return RunResult(
        method=method,
        best_route=np.asarray(res.best_route, dtype=np.int64),
        best_length=float(res.best_length),
        history=_monotone(list(res.extra.get("anytime", []))),
        elapsed=float(res.elapsed),
        seed=int(seed),
        meta={
            "iterations": int(res.iterations),
            "ants": int(res.n_ants),
            "ls_calls": int(res.ls_calls),
            "time_budget_sec": budget,
        },
    ).finalize(dist)


def _wrap_sa(dist: np.ndarray, n: int, seed: int, budget: float) -> RunResult:
    """Обёртка над имитацией отжига.

    ``iterations`` заведомо большое: единственным ограничителем должен быть
    бюджет времени, иначе равный бюджет превращается в неравный.
    """
    lazy_estimate = int(np.triu_indices(n, 1)[0].size * 60)
    res = simulated_annealing(
        dist, seed=seed, time_budget_sec=budget,
        iterations=max(10_000_000, lazy_estimate),
    )
    validate_tour(res.best_route, n)

    return RunResult(
        method="SA",
        best_route=np.asarray(res.best_route, dtype=np.int64),
        best_length=float(res.best_length),
        history=_monotone(list(res.anytime)),
        elapsed=float(res.elapsed),
        seed=int(seed),
        meta={"iterations": int(res.iterations), "time_budget_sec": budget},
    ).finalize(dist)


def _wrap_ga(dist: np.ndarray, n: int, seed: int, budget: float, memetic: bool) -> RunResult:
    """Обёртка над GA / GA_LS (реализация с нуля)."""
    cfg = GAConfig(seed=seed, time_budget_sec=budget, use_local_search=memetic)
    return solve_ga(dist, cfg).finalize(dist)


def _wrap_tabu(dist: np.ndarray, n: int, seed: int, budget: float) -> RunResult:
    return solve_tabu(dist, TabuConfig(seed=seed, time_budget_sec=budget)).finalize(dist)


def _wrap_ils(dist: np.ndarray, n: int, seed: int, budget: float) -> RunResult:
    return solve_ils(dist, ILSConfig(seed=seed, time_budget_sec=budget)).finalize(dist)


# Реестр алгоритмов: лига, подпись, фабрика.
ALGORITHMS: tuple[AlgorithmSpec, ...] = (
    AlgorithmSpec(key="MMAS", label="MMAS (муравьиный)", league=1,
                  build=lambda d, n, b: (lambda s: _wrap_aco("MMAS", d, n, s, b))),
    AlgorithmSpec(key="GA", label="GA (генетический)", league=1,
                  build=lambda d, n, b: (lambda s: _wrap_ga(d, n, s, b, False))),
    AlgorithmSpec(key="TABU", label="Tabu Search (табу)", league=1,
                  build=lambda d, n, b: (lambda s: _wrap_tabu(d, n, s, b))),
    AlgorithmSpec(key="SA", label="SA (отжиг)", league=1,
                  build=lambda d, n, b: (lambda s: _wrap_sa(d, n, s, b))),
    AlgorithmSpec(key="MMAS_2OPT", label="MMAS_2OPT (гибрид)", league=2,
                  build=lambda d, n, b: (lambda s: _wrap_aco("MMAS_2OPT", d, n, s, b))),
    AlgorithmSpec(key="GA_LS", label="GA_LS (меметический)", league=2,
                  build=lambda d, n, b: (lambda s: _wrap_ga(d, n, s, b, True))),
    AlgorithmSpec(key="ILS", label="ILS (итеративный 2-opt)", league=2,
                  build=lambda d, n, b: (lambda s: _wrap_ils(d, n, s, b))),
)

LEAGUES: dict[int, str] = {
    1: "Лига 1: чистые метаэвристики (без усиления 2-opt + Or-opt)",
    2: "Лига 2: гибридные и локально-поисковые методы",
}

LEAGUE_COLORS: dict[str, str] = {
    "MMAS": "#4C72B0", "GA": "#DD8452", "TABU": "#55A868", "SA": "#C44E52",
    "MMAS_2OPT": "#8172B3", "GA_LS": "#937860", "ILS": "#DA8BC3",
}


# --------------------------------------------------------------------------- #
# Системная информация
# --------------------------------------------------------------------------- #
def collect_system_info() -> dict:
    """Данные о машине: платформа, процессор, ядра, объём RAM.

    ``psutil`` намеренно не используется: в requirements только numpy
    и matplotlib, поэтому RAM берётся через Win32 API (``ctypes``).
    """
    info: dict = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cpu_logical_cores": os.cpu_count(),
        "cpu_physical_cores": None,
        "ram_total_gb": None,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:  # psutil не входит в requirements — используем только если установлен
        import psutil  # type: ignore

        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 2)
    except Exception:
        pass

    if info["ram_total_gb"] is None:
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                info["ram_total_gb"] = round(stat.ullTotalPhys / 1024 ** 3, 2)
        except (AttributeError, OSError):  # pragma: no cover - не-Windows
            pass
    return info


# --------------------------------------------------------------------------- #
# Эксперимент А: сравнение в двух лигах
# --------------------------------------------------------------------------- #
def run_league_experiment(datasets: tuple[str, ...] = DATASETS,
                          seeds: tuple[int, ...] = SEEDS,
                          budget_scale: float = 1.0,
                          verbose: bool = True) -> dict:
    """Эксперимент А — 5 запусков каждого метода на каждом графе.

    Пик памяти снимается только на первом запуске серии: трассировка
    ``tracemalloc`` замедляет код в разы, а объём структур от зерна ГПСЧ
    не зависит.
    """
    results: dict = {
        "leagues": {str(k): v for k, v in LEAGUES.items()},
        "seeds": list(seeds),
        "datasets": {},
    }

    for name in datasets:
        inst, dist = load_instance(name)
        n = inst.n
        _, nn_length = nearest_neighbor(dist)

        ds: dict = {
            "n": n,
            "optimum": int(inst.optimum),
            "nearest_neighbor_length": round(float(nn_length), 3),
            "nearest_neighbor_deviation_pct": round(
                100.0 * (nn_length / inst.optimum - 1.0), 4),
            "nearest_neighbor_time_sec": 0.0,
            "algorithms": {},
        }

        if verbose:
            print(f"\n[{name}] n={n}  оптимум={inst.optimum}  жадно={nn_length:.0f}")

        for spec in ALGORITHMS:
            budget_map = LEAGUE1_BUDGET if spec.league == 1 else LEAGUE2_BUDGET
            budget = float(budget_map.get(name, 0.8)) * float(budget_scale)
            runner = spec.build(dist, n, budget)

            runs: list[RunResult] = []
            peaks: list[int] = []

            for idx, seed in enumerate(seeds):
                if idx == 0:
                    tracemalloc.start()
                    try:
                        tracemalloc.reset_peak()
                        run = runner(seed)
                        _, peak = tracemalloc.get_traced_memory()
                    finally:
                        tracemalloc.stop()
                    peaks.append(int(peak))
                else:
                    run = runner(seed)
                validate_tour(run.best_route, n)
                runs.append(run)

            summary = summarize_run(runs, float(inst.optimum))
            summary["league"] = spec.league
            summary["label"] = spec.label
            summary["time_budget_sec"] = budget
            summary["peak_memory_bytes"] = int(max(peaks))
            summary["peak_memory_human"] = pretty_bytes(max(peaks))
            summary["meta_first_run"] = runs[0].meta
            ds["algorithms"][spec.key] = summary

            if verbose:
                print(f"  {spec.key:10s} best={summary['best']:8.1f} "
                      f"mean={summary['mean']:8.1f} ±{summary['std']:6.2f}  "
                      f"откл: лучш={summary['best_deviation_pct']:6.2f}% "
                      f"сред={summary['mean_deviation_pct']:6.2f}%  "
                      f"t={summary['mean_time_sec']:5.2f}с  "
                      f"RAM={summary['peak_memory_human']}")

        results["datasets"][name] = ds

    results["acceptance"] = check_acceptance(results)
    return results


# --------------------------------------------------------------------------- #
# Критерий приёмки
# --------------------------------------------------------------------------- #
ACCEPTANCE_RULES: tuple[tuple[str, float], ...] = (
    ("MMAS_2OPT", 2.0),
    ("GA_LS", 2.0),
    ("ILS", 2.0),
    ("TABU", 5.0),
)


def check_acceptance(results: dict) -> dict:
    """Проверяет критерий качества на berlin52 (оптимум 7542).

    Правило сформулировано по **среднему** отклонению, а не по лучшему:
    лучший из пяти запусков почти всегда попадает в оптимум, и проверка
    «лучший ≤ +2%» не отличила бы рабочий гибрид от сломанного.
    """
    ds = results.get("datasets", {}).get("berlin52")
    if not ds:
        return {"checked": False, "reason": "нет данных по berlin52"}

    checks: dict = {}
    all_ok = True
    for key, limit in ACCEPTANCE_RULES:
        algo = ds["algorithms"].get(key)
        if not algo:
            checks[key] = {"present": False, "passed": False}
            all_ok = False
            continue
        mean_dev = float(algo["mean_deviation_pct"])
        passed = mean_dev <= limit + 1e-9
        all_ok = all_ok and passed
        checks[key] = {
            "present": True,
            "limit_pct": limit,
            "mean_deviation_pct": mean_dev,
            "best_deviation_pct": float(algo["best_deviation_pct"]),
            "passed": bool(passed),
        }

    return {
        "checked": True,
        "dataset": "berlin52",
        "optimum": int(ds["optimum"]),
        "criterion": "среднее отклонение по 5 зёрнам, %",
        "rules": checks,
        "all_passed": bool(all_ok),
    }


# --------------------------------------------------------------------------- #
# Эксперимент Б: anytime при равном бюджете времени
# --------------------------------------------------------------------------- #
def run_anytime_experiment(datasets: tuple[str, ...] = ("berlin52", "kroA100"),
                           seeds: tuple[int, ...] = SEEDS,
                           budget_scale: float = 1.0,
                           verbose: bool = True) -> dict:
    """Эксперимент Б — честное anytime-сравнение при равном бюджете времени.

    Кривые усредняются по зёрнам ступенчатой интерполяцией (длина тура между
    улучшениями не меняется), поэтому усреднённая кривая остаётся монотонной.
    """
    out: dict = {"budgets": dict(ANYTIME_BUDGET), "seeds": list(seeds), "datasets": {}}

    for name in datasets:
        inst, dist = load_instance(name)
        n = inst.n
        budget = float(ANYTIME_BUDGET[name]) * float(budget_scale)
        ds: dict = {"n": n, "optimum": int(inst.optimum),
                    "time_budget_sec": budget, "algorithms": {}}

        if verbose:
            print(f"\n[anytime {name}] n={n}  бюджет={budget:.1f}с на метод")

        for spec in ALGORITHMS:
            runner = spec.build(dist, n, budget)
            runs = [runner(seed) for seed in seeds]
            for run in runs:
                validate_tour(run.best_route, n)

            curve = mean_anytime_curve(runs, points=120)
            summary = summarize_run(runs, float(inst.optimum))
            final_mean = float(np.mean([r.best_length for r in runs]))

            ds["algorithms"][spec.key] = {
                "label": spec.label,
                "league": spec.league,
                "curve": curve,
                "final_mean": round(final_mean, 3),
                "final_best": round(float(min(r.best_length for r in runs)), 3),
                "mean_deviation_pct": summary["mean_deviation_pct"],
                "best_deviation_pct": summary["best_deviation_pct"],
                "mean_time_sec": summary["mean_time_sec"],
            }

            if verbose:
                print(f"  {spec.key:10s} mean={final_mean:8.1f}  "
                      f"откл={summary['mean_deviation_pct']:6.2f}%  "
                      f"t={summary['mean_time_sec']:5.2f}с  "
                      f"точек={len(curve['time'])}")

        out["datasets"][name] = ds

    return out


# --------------------------------------------------------------------------- #
# Эксперимент В: профилирование структур и масштабируемость памяти
# --------------------------------------------------------------------------- #
def _synthetic_instance(n: int, seed: int = 42) -> np.ndarray:
    """Синтетический экземпляр TSP (равномерные точки в квадрате).

    Нужен только для эксперимента по памяти: там важна зависимость объёма
    структур от n, а не качество решения. Реальные датасеты TSPLIB
    оканчиваются на n = 100, кривую до n = 200 по ним не построить.
    """
    rng = np.random.default_rng(seed)
    coords = rng.random((int(n), 2)) * 1000.0
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return np.rint(dist).astype(np.float64)


def run_memory_experiment(sizes: tuple[int, ...] = MEMORY_SIZES,
                          verbose: bool = True) -> dict:
    """Эксперимент В — теоретическая и фактическая память от n.

    * ``MMAS`` — матрицы феромона и видимости, ``2 · n² · 8``;
    * ``GA``   — популяция ``P · n`` int32;
    * ``TABU`` — матрица запретов ``n²`` int32;
    * ``ILS``  — два вектора ``n`` int64.

    Пик ``tracemalloc`` снимается на реальном прогоне с крошечным бюджетом:
    так в замер попадают все рабочие массивы, а не только объявленные.
    """
    out: dict = {
        "sizes": [int(s) for s in sizes],
        "note": ("теоретический объём вспомогательных структур; "
                 "tracemalloc — пик реального прогона"),
        "complexity": {"MMAS": "O(n²)", "GA": "O(P·n)",
                       "TABU": "O(n²)", "ILS": "O(n)"},
        "rows": {},
    }

    for n in sizes:
        n = int(n)
        dist = _synthetic_instance(n)
        pop_size = estimate_pop_size(n)
        nn_length = float(nearest_neighbor(dist)[1])
        dist_bytes = n * n * 8

        theory = {
            "MMAS": 2 * n * n * 8,                       # феромон + видимость
            "GA": PopulationMatrix.theoretical_bytes_for(n, pop_size),
            "TABU": TabuMatrix.theoretical_bytes_for(n),
            "ILS": SolutionState.theoretical_bytes_for(n),
        }

        budget = 0.35 if n <= 100 else 0.6
        actual: dict = {}

        peak, _ = measure_algorithm_peak(
            solve_aco, dist, "MMAS",
            ACOConfig(seed=SEEDS[0], iterations=400, time_budget_sec=budget),
            init_tour_length=nn_length)
        actual["MMAS"] = peak

        peak, _ = measure_algorithm_peak(
            solve_ga, dist, GAConfig(seed=SEEDS[0], time_budget_sec=budget))
        actual["GA"] = peak

        peak, _ = measure_algorithm_peak(
            solve_tabu, dist, TabuConfig(seed=SEEDS[0], time_budget_sec=budget))
        actual["TABU"] = peak

        peak, _ = measure_algorithm_peak(
            solve_ils, dist, ILSConfig(seed=SEEDS[0], time_budget_sec=budget))
        actual["ILS"] = peak

        out["rows"][str(n)] = {
            "n": n,
            "pop_size_ga": pop_size,
            "distance_matrix_bytes": dist_bytes,
            "structures": {
                key: {
                    "theoretical_bytes": int(theory[key]),
                    "theoretical_excl_dist": int(theory[key]),
                    "theoretical_incl_dist": int(theory[key] + dist_bytes),
                    "actual_peak_bytes": int(actual[key]),
                    "complexity": out["complexity"][key],
                }
                for key in ("MMAS", "GA", "TABU", "ILS")
            },
        }

        if verbose:
            parts = " ".join(
                f"{k}={pretty_bytes(actual[k])}" for k in ("MMAS", "GA", "TABU", "ILS"))
            print(f"  n={n:4d} P={pop_size:3d}  {parts}")

    return out


# --------------------------------------------------------------------------- #
# Полный прогон
# --------------------------------------------------------------------------- #
def run_all(quick: bool = False, verbose: bool = True) -> dict:
    """Выполняет все три эксперимента и собирает единый отчёт."""
    t_start = time.perf_counter()
    scale = 0.35 if quick else 1.0

    if verbose:
        print("=" * 74)
        print("ЭКСПЕРИМЕНТ А — сравнение в двух лигах (5 зёрен на конфигурацию)")
        print("=" * 74)
    league = run_league_experiment(budget_scale=scale, verbose=verbose)

    if verbose:
        print("\n" + "=" * 74)
        print("ЭКСПЕРИМЕНТ Б — anytime при равном бюджете времени")
        print("=" * 74)
    anytime = run_anytime_experiment(budget_scale=scale, verbose=verbose)

    if verbose:
        print("\n" + "=" * 74)
        print("ЭКСПЕРИМЕНТ В — профилирование памяти и масштабируемость")
        print("=" * 74)
    memory = run_memory_experiment(verbose=verbose)

    total = time.perf_counter() - t_start
    return {
        "meta": {
            "project": "tsp-metaheuristics-practice",
            "topic": ("Сравнительный анализ метаэвристических алгоритмов и структур "
                      "данных для решения задачи коммивояжёра"),
            "seeds": list(SEEDS),
            "runs_per_algorithm": len(SEEDS),
            "total_elapsed_sec": round(total, 2),
            "quick_mode": bool(quick),
        },
        "system": collect_system_info(),
        "experiment_a_leagues": league,
        "experiment_b_anytime": anytime,
        "experiment_c_memory": memory,
    }


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    info = collect_system_info()
    print("Система:", info["processor"], "| RAM:", info["ram_total_gb"], "ГБ")
    print("Память n=20..200:")
    run_memory_experiment(sizes=(20, 40, 60), verbose=True)
