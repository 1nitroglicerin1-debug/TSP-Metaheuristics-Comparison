"""Явные структуры данных метаэвристик с профилированием памяти.

Зачем отдельный модуль. В курсовой структуры данных были подчинены
одному алгоритму (муравьиному): феромонная матрица, маска посещений,
списки кандидатов. Здесь задача другая — сравнить **алгоритмы разного
класса** по потребляемой памяти, поэтому нужен единый интерфейс
профилирования:

* :meth:`theoretical_bytes` — сколько байт структура обязана занимать
  по формуле из теории (размерность × размер элемента, без заголовков
  объектов Python);
* :meth:`actual_nbytes` — сколько на самом деле занято в куче согласно
  ``tracemalloc`` (с заголовками ``ndarray`` и служебными полями).

Отношение ``actual / theoretical`` называется **коэффициентом накладных
расходов**. Именно он показывает, во сколько раз реальная память
превышает «бумажную» оценку — типично 1.05…1.3 для NumPy-массивов
и заметно больше для структур, где кроме данных есть метаданные.

Три структуры покрывают три класса методов:

============================  ==================  ==========================
Класс метода                   Структура           Сложность памяти
============================  ==================  ==========================
Генетический алгоритм          PopulationMatrix    ``O(P · n)`` — int32
Табу-поиск                     TabuMatrix          ``O(n²)`` — int32
Итеративный локальный поиск    SolutionState       ``O(n)`` — int64
============================  ==================  ==========================

Матрица расстояний ``O(n²)`` — общая для всех методов, поэтому при
профилировании она учитывается отдельным слагаемым (см. ``Experiment C``
в :mod:`src.benchmarks`), иначе сравнение было бы нечестным: ``n²``
float64 «съедает» любой выигрыш от экономии на вспомогательных массивах.
"""

from __future__ import annotations

import tracemalloc
from dataclasses import dataclass, field

import numpy as np

from src.parser import route_length, validate_tour


# --------------------------------------------------------------------------- #
# Базовый интерфейс
# --------------------------------------------------------------------------- #
class MemoryProfiled:
    """Общий контракт профилируемой структуры данных.

    Наследники обязаны реализовать :meth:`theoretical_bytes` и
    :meth:`actual_nbytes`; всё остальное (коэффициент накладных
    расходов, словарь для JSON-отчёта) предоставляется здесь.
    """

    name: str = "MemoryProfiled"

    def theoretical_bytes(self) -> int:  # pragma: no cover - абстрактный
        raise NotImplementedError

    def actual_nbytes(self) -> int:      # pragma: no cover - абстрактный
        raise NotImplementedError

    def overhead_ratio(self) -> float:
        """Отношение фактической памяти к теоретической."""
        th = self.theoretical_bytes()
        return float(self.actual_nbytes()) / float(th) if th > 0 else float("nan")

    def as_dict(self) -> dict:
        th = int(self.theoretical_bytes())
        ac = int(self.actual_nbytes())
        return {
            "structure": self.name,
            "theoretical_bytes": th,
            "actual_bytes": ac,
            "overhead_ratio": round(self.overhead_ratio(), 4),
        }


# --------------------------------------------------------------------------- #
# 1. Популяция генетического алгоритма — O(P · n), int32
# --------------------------------------------------------------------------- #
class PopulationMatrix(MemoryProfiled):
    """Популяция из ``P`` перестановок длины ``n`` — целочисленная матрица.

    Хранится как единый C-непрерывный массив ``(P, n)`` типа int32,
    а не как список массивов. Причины:

    * один блок памяти означает один вызов ``tracemalloc``-снимка
      и накладные расходы ``ndarray`` платятся один раз, а не ``P`` раз;
    * операции над поколением (оценка длин, копирование элиты) идут
      по непрерывным строкам — кэш-дружественно;
    * int32 достаточен: индексы городов при ``n < 2^31``.

    Теоретический объём: ``P · n · 4`` байт.
    """

    name = "PopulationMatrix"

    __slots__ = ("n", "pop_size", "chrom")

    def __init__(self, n: int, pop_size: int, fill=None) -> None:
        self.n = int(n)
        self.pop_size = int(pop_size)
        self.chrom = np.empty((self.pop_size, self.n), dtype=np.int32)
        if fill is not None:
            self.chrom[:] = np.asarray(fill, dtype=np.int32)[None, :]

    # --- доступ к особям ---------------------------------------------- #
    def row(self, idx: int, dtype=np.int64) -> np.ndarray:
        """Возвращает особь ``idx`` как массив int64 (рабочий тип для 2-opt)."""
        return self.chrom[int(idx)].astype(dtype, copy=True)

    def set_row(self, idx: int, perm: np.ndarray) -> None:
        self.chrom[int(idx)] = np.asarray(perm, dtype=np.int32)

    def row_lengths(self, dist: np.ndarray) -> np.ndarray:
        """Длины всех маршрутов популяции, векторизованно по строкам матрицы."""
        nxt = np.roll(self.chrom, -1, axis=1)
        return dist[self.chrom, nxt].sum(axis=1).astype(np.float64)

    @staticmethod
    def theoretical_bytes_for(n: int, pop_size: int) -> int:
        return int(n) * int(pop_size) * 4

    def theoretical_bytes(self) -> int:
        return self.theoretical_bytes_for(self.n, self.pop_size)

    def actual_nbytes(self) -> int:
        return int(self.chrom.nbytes)


# --------------------------------------------------------------------------- #
# 2. Матрица запретов табу-поиска — O(n²), int32
# --------------------------------------------------------------------------- #
class TabuMatrix(MemoryProfiled):
    """Матрица сроков запрета ``n × n`` («до какой итерации ребро табу»).

    Альтернатива — хеш-таблица запрещённых ходов — экономичнее по памяти
    при коротком сроке табу, но даёт ``O(1)`` только в среднем и
    не позволяет одной операцией снять устаревшие запреты. Здесь сознательно
    используется полная матрица: она простым сравнением ``tabu_until[i, j]
    > iter`` отвечает на вопрос «ход запрещён?» за одно обращение, а память
    ``O(n²)`` при ``n = 100`` — всего 40 КБ.

    Теоретический объём: ``n · n · 4`` байт.
    """

    name = "TabuMatrix"

    __slots__ = ("n", "tabu_until")

    def __init__(self, n: int) -> None:
        self.n = int(n)
        self.tabu_until = np.zeros((self.n, self.n), dtype=np.int32)

    def is_tabu(self, i: int, j: int, iteration: int) -> bool:
        """Запрещён ли ход, меняющий рёбра ``(i, i+1)`` и ``(j, j+1)``."""
        return bool(self.tabu_until[int(i), int(j)] > int(iteration))

    def forbid(self, i: int, j: int, iteration: int, tenure: int) -> None:
        """Ставит запрет на обратный ход с истечением через ``tenure`` итераций."""
        until = int(iteration) + int(tenure)
        self.tabu_until[int(i), int(j)] = until
        self.tabu_until[int(j), int(i)] = until   # матрица симметрична

    def clear(self) -> None:
        self.tabu_until.fill(0)

    @staticmethod
    def theoretical_bytes_for(n: int) -> int:
        return int(n) * int(n) * 4

    def theoretical_bytes(self) -> int:
        return self.theoretical_bytes_for(self.n)

    def actual_nbytes(self) -> int:
        return int(self.tabu_until.nbytes)


# --------------------------------------------------------------------------- #
# 3. Состояние решения ILS — O(n), int64
# --------------------------------------------------------------------------- #
@dataclass
class SolutionState(MemoryProfiled):
    """Текущее и лучшее решения ILS — два вектора длины ``n``.

    Ключевое отличие класса методов с локальным поиском от популяционных:
    память **линейна по n**, а не квадратична. Метод хранит только сам
    маршрут (``n`` индексов) и ничего не помнит о пройденных состояниях —
    в этом и состоит экономия, за которую платят потерей разнообразия
    поиска (нет популяции, нет матрицы запретов).

    Массив аллоцируется один раз; ``assign`` перезаписывает содержимое
    на месте, поэтому возмущения и принятия решений не создают мусора
    для сборщика.
    """

    n: int
    current: np.ndarray = field(default=None)  # type: ignore[assignment]
    best: np.ndarray = field(default=None)     # type: ignore[assignment]
    name = "SolutionState"

    def __post_init__(self) -> None:
        self.n = int(self.n)
        if self.current is None:
            self.current = np.zeros(self.n, dtype=np.int64)
        if self.best is None:
            self.best = np.zeros(self.n, dtype=np.int64)

    # --- инициализация и обновление ------------------------------------ #
    def init_from(self, route: np.ndarray) -> None:
        validate_tour(route, self.n)
        self.current[:] = np.asarray(route, dtype=np.int64)
        self.best[:] = np.asarray(route, dtype=np.int64)

    def assign_current(self, route: np.ndarray) -> None:
        """Записывает текущее решение на месте (без новой аллокации)."""
        self.current[:] = np.asarray(route, dtype=np.int64)

    def assign_best(self, route: np.ndarray) -> None:
        self.best[:] = np.asarray(route, dtype=np.int64)

    def current_length(self, dist: np.ndarray) -> float:
        return route_length(self.current, dist)

    def best_length(self, dist: np.ndarray) -> float:
        return route_length(self.best, dist)

    # --- профилирование ------------------------------------------------ #
    @staticmethod
    def theoretical_bytes_for(n: int) -> int:
        # 2 вектора по n элементов int64: current + best.
        return 2 * int(n) * 8

    def theoretical_bytes(self) -> int:
        return self.theoretical_bytes_for(self.n)

    def actual_nbytes(self) -> int:
        return int(self.current.nbytes + self.best.nbytes)


# --------------------------------------------------------------------------- #
# Вспомогательные оценки
# --------------------------------------------------------------------------- #
def estimate_pop_size(n: int, ratio: float = 2.4, low: int = 24,
                      high: int = 240) -> int:
    """Эвристика размера популяции.

    Слишком большая популяция на малых ``n`` только замедляет работу
    (оценка поколения дороже выигрыша в разнообразии), слишком малая
    на больших ``n`` сходится в один локальный оптимум. Эмпирически
    приемлемый коридор — ``2.4 · n`` с ограничением ``[24, 240]``.
    """
    return int(min(max(int(round(ratio * int(n))), low), high))


def measure_peak_bytes(build_fn, *args, **kwargs) -> int:
    """Пиковое потребление памяти (байт) при выполнении ``build_fn``.

    ``tracemalloc`` включается до вызова и выключается после, поэтому
    в замер попадают только аллокации самой структуры, а не всего
    интерпретатора. Пик сбрасывается непосредственно перед постройкой,
    чтобы шум импорта модулей не исказил цифру.
    """
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        obj = build_fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    result = int(peak)
    del obj
    return result


def measure_algorithm_peak(run_fn, *args, **kwargs) -> tuple[int, object]:
    """Пик памяти и результат выполнения произвольной функции-решателя.

    Используется в эксперименте по масштабируемости: оборачивается
    вызов самого алгоритма, а не только конструктора структуры.
    Возвращает пару ``(peak_bytes, return_value)``.
    """
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        value = run_fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak), value


def structure_report(structures: dict) -> dict:
    """Серийный отчёт по набору структур для записи в ``metrics.json``."""
    out: dict = {}
    for key, obj in structures.items():
        if isinstance(obj, MemoryProfiled):
            out[key] = obj.as_dict()
    return out


def pretty_bytes(num: int | float) -> str:
    """Человекочитаемый объём памяти (Б / КБ / МБ)."""
    value = float(num)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if abs(value) < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} ТБ"


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    for n in (51, 100, 200):
        print(f"n={n}: Pop(P={estimate_pop_size(n)})="
              f"{pretty_bytes(PopulationMatrix.theoretical_bytes_for(n, estimate_pop_size(n)))}  "
              f"Tabu={pretty_bytes(TabuMatrix.theoretical_bytes_for(n))}  "
              f"ILS={pretty_bytes(SolutionState.theoretical_bytes_for(n))}")
