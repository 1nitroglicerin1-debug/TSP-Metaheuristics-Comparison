"""Общие утилиты для всех метаэвристик практики.

Модуль решает три задачи, без которых сравнение алгоритмов было бы
нечестным:

1. **Единый формат результата** (:class:`RunResult`). У ``ACOResult``
   и ``SAResult`` из курсовой разные поля (``elapsed`` против
   ``elapsed``, ``history`` без времени), а для сводных таблиц нужен
   одинаковый контракт. Здесь все алгоритмы возвращают одну и ту же
   структуру и проходят одну и ту же проверку маршрута.
2. **Anytime-кривая** (:class:`AnytimeRecorder`). Классическая история
   «длина по итерациям» бесполезна для честного сравнения: разные
   алгоритмы делают итерации на порядок разной стоимости. Эксперимент Б
   требует зависимость «лучшая длина от реального времени», поэтому
   рекордер пишет пары ``(секунды, длина)`` с накоплением минимума.
3. **Бюджет времени** (:func:`check_time_budget`). Абсолютный контроль
   над временем работы: проверка внутри цикла по ``perf_counter()``,
   а не по числу итераций, иначе прогон невозможно уложить в минуты.

Важная деталь: рекордер пишет **накопленный минимум**, а не текущее
значение. Любой anytime-график обязан быть неубывающим по качеству,
иначе кривая «прыгает» вверх и читается как деградация алгоритма.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from src.parser import route_length, validate_tour


# --------------------------------------------------------------------------- #
# Бюджет времени
# --------------------------------------------------------------------------- #
def check_time_budget(t_start: float, budget: float | None) -> bool:
    """Пора ли останавливаться по времени.

    :param t_start: момент старта (``time.perf_counter()``);
    :param budget: лимит в секундах; ``None`` — без ограничения;
    :return: ``True``, если бюджет исчерпан.
    """
    if budget is None:
        return False
    return (time.perf_counter() - t_start) >= float(budget)


# --------------------------------------------------------------------------- #
# Anytime-рекордер
# --------------------------------------------------------------------------- #
class AnytimeRecorder:
    """Накопитель траектории «лучшая длина от реального времени».

    Пример:
        >>> t0 = time.perf_counter()
        >>> rec = AnytimeRecorder(t0)
        >>> rec.update(9000.0, force=True)
        >>> rec.update(8800.0)
        >>> elapsed, best = rec.curve()
        >>> len(elapsed) == len(best)
        True

    :param t_start: общий момент старта алгоритма;
    :param min_dt: минимальный шаг между записями (сек). Ноль означает
        «писать каждое улучшение» — так кривая максимально подробная,
        но на быстрых алгоритмах даёт тысячи точек. Для графиков
        достаточно 0.01 с.
    """

    __slots__ = ("t_start", "min_dt", "elapsed", "best", "_last_t", "_best")

    def __init__(self, t_start: float | None = None, min_dt: float = 0.0) -> None:
        self.t_start = time.perf_counter() if t_start is None else float(t_start)
        self.min_dt = float(min_dt)
        self.elapsed: list[float] = []
        self.best: list[float] = []
        self._last_t = -1e9
        self._best = float("inf")

    def update(self, value: float, force: bool = False) -> bool:
        """Пробует записать новую точку.

        Запись происходит, только если решение улучшилось (либо ``force``
        для начальной точки). Возвращает ``True`` при записи.
        """
        value = float(value)
        improved = value < self._best - 1e-12
        if not (improved or force or not self.best):
            return False

        if improved:
            self._best = value
        now = time.perf_counter() - self.t_start
        if not force and self.best and (now - self._last_t) < self.min_dt:
            return False

        # Накопленный минимум — curve() обязан быть монотонным.
        self.elapsed.append(round(now, 5))
        self.best.append(round(self._best, 3))
        self._last_t = now
        return True

    def close(self) -> list[tuple[float, float]]:
        """Завершает запись: добавляет финальную точку и возвращает пары."""
        if self.best:
            now = time.perf_counter() - self.t_start
            if now > self.elapsed[-1] + 1e-9:
                self.elapsed.append(round(now, 5))
                self.best.append(round(self._best, 3))
        return list(zip(self.elapsed, self.best))

    def curve(self) -> tuple[list[float], list[float]]:
        """Возвращает две параллельные последовательности: время и длину."""
        return list(self.elapsed), list(self.best)


# --------------------------------------------------------------------------- #
# Единый результат запуска
# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    """Итог одного запуска метаэвристики. Единый контракт для всех алгоритмов.

    :ivar method: имя метода ('GA', 'GA_LS', 'TABU', 'ILS', 'MMAS', ...);
    :ivar best_route: лучший маршрут, гарантированно прошедший validate_tour;
    :ivar best_length: длина маршрута;
    :ivar history: пары (секунды с начала запуска, лучшая длина) — anytime;
    :ivar elapsed: полное время работы, сек;
    :ivar seed: использованное зерно ГПСЧ (для воспроизводимости);
    :ivar meta: гиперпараметры и служебная статистика метода.
    """

    method: str
    best_route: np.ndarray
    best_length: float
    history: list[tuple[float, float]] = field(default_factory=list)
    elapsed: float = 0.0
    seed: int = 0
    meta: dict = field(default_factory=dict)
    validated: bool = False

    def finalize(self, dist: np.ndarray) -> "RunResult":
        """Валидирует маршрут и пересчитывает его длину по матрице расстояний.

        Обязательный шаг для всех методов: если метод вернул не перестановку
        (баг в кроссовере, запретах или возмущении), здесь будет исключение,
        а не тихо занижённая метрика. Длину тоже пересчитываем независимо —
        нельзя доверять инкрементальному счётчику алгоритма.
        """
        n = int(dist.shape[0])
        route = np.asarray(self.best_route, dtype=np.int64).ravel()
        validate_tour(route, n)

        self.best_route = route
        self.best_length = float(route_length(route, dist))
        self.validated = True
        if not self.history:
            self.history = [(round(float(self.elapsed), 5), round(self.best_length, 3))]
        return self

    # --- сериализация -------------------------------------------------- #
    def as_dict(self, drop_route: bool = True) -> dict:
        out = {
            "method": self.method,
            "best_length": round(float(self.best_length), 3),
            "elapsed_sec": round(float(self.elapsed), 4),
            "seed": int(self.seed),
            "validated": bool(self.validated),
            **self.meta,
        }
        if not drop_route:
            out["best_route"] = [int(v) for v in np.asarray(self.best_route).ravel()]
        return out


# --------------------------------------------------------------------------- #
# Статистика по серии запусков
# --------------------------------------------------------------------------- #
def summarize_run(runs: list[RunResult], optimum: float) -> dict:
    """Сводка по серии из нескольких зёрен.

    Считает ``best / mean / std`` длины, отклонения от оптимума в процентах
    (и по лучшему, и по среднему — это разные выводы: первое говорит
    о потенциальной достижимости, второе о надёжности) и тайминги.
    """
    if not runs:
        raise ValueError("Пустая серия запусков")

    lengths = np.array([r.best_length for r in runs], dtype=np.float64)
    times = np.array([r.elapsed for r in runs], dtype=np.float64)
    best = float(lengths.min())
    mean = float(lengths.mean())
    std = float(lengths.std(ddof=0))

    return {
        "runs": len(runs),
        "best": round(best, 3),
        "worst": round(float(lengths.max()), 3),
        "mean": round(mean, 3),
        "std": round(std, 4),
        "best_deviation_pct": round(100.0 * (best / optimum - 1.0), 4),
        "mean_deviation_pct": round(100.0 * (mean / optimum - 1.0), 4),
        "mean_time_sec": round(float(times.mean()), 4),
        "std_time_sec": round(float(times.std(ddof=0)), 4),
        "total_time_sec": round(float(times.sum()), 4),
        "seeds": [int(r.seed) for r in runs],
        "validated_all": all(bool(r.validated) for r in runs),
    }


def mean_anytime_curve(runs: list[RunResult], grid: np.ndarray | None = None,
                       points: int = 120) -> dict:
    """Усреднённая anytime-кривая для наложения на график.

    Разные запуски имеют разное число точек и разные моменты улучшений.
    Чтобы усреднить, траектория каждого запуска интерполируется на общую
    сетку времени: для каждого момента берётся лучшее значение, найденное
    к этому моменту (ступенчатая интерполяция «previous», а не линейная —
    длина маршрута не меняется между улучшениями).

    :param runs: серия запусков с непустыми ``history``;
    :param grid: при необходимости — общая сетка времени (сек);
    :param points: число точек сетки, если она не задана.
    :return: словарь с полями ``time``, ``mean``, ``std``, ``min``.
    """
    if not runs:
        raise ValueError("Пустая серия запусков")

    t_max = max(r.history[-1][0] for r in runs if r.history)
    if grid is None:
        grid = np.linspace(0.0, max(t_max, 1e-6), int(points))

    stacked = []
    for r in runs:
        if not r.history:
            continue
        t = np.array([p[0] for p in r.history], dtype=np.float64)
        v = np.array([p[1] for p in r.history], dtype=np.float64)
        # Ступенчатая экстраполяция: до первой точки — первое значение,
        # после последней — последнее (алгоритм уже остановился).
        stacked.append(np.interp(grid, t, v, left=v[0], right=v[-1]))

    mat = np.vstack(stacked)
    return {
        "time": [round(float(x), 5) for x in grid],
        "mean": [round(float(x), 3) for x in mat.mean(axis=0)],
        "std": [round(float(x), 3) for x in mat.std(axis=0)],
        "min": [round(float(x), 3) for x in mat.min(axis=0)],
    }


def safe_float(value, default: float = float("nan")) -> float:
    """Приводит значение к float, отбрасывая NaN/inf в пользу ``default``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default
