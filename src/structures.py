"""Явные структуры данных для муравьиных алгоритмов + их профилирование.

Рассматриваются четыре структуры, лежащие в основе ACO для задачи
коммивояжёра, и для каждой приводятся: назначение, тип хранения,
теоретический объём памяти и фактический объём, измеренный через
`sys.getsizeof` / `tracemalloc`.

    1. DistanceMatrix  — матрица расстояний (n x n, float64), O(n^2);
    2. PheromoneMatrix — матрица феромонов (n x n, float64), O(n^2);
    3. VisitedMask     — табу-массив (boolean mask) посещённых вершин, O(n) на муравья;
    4. CandidateLists  — списки k ближайших соседей для каждой вершины, O(n*k).

Все структуры — тонкие обёртки над ndarray: они не копируют данные там,
где это не нужно, и отдают «сырой» массив в векторизованные ядра NumPy.
"""

from __future__ import annotations

import sys
import tracemalloc
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# Размеры в байтах для оценки теоретического объёма памяти.
FLOAT64_SIZE = np.dtype(np.float64).itemsize  # 8
BOOL_SIZE = np.dtype(np.bool_).itemsize        # 1
INT64_SIZE = np.dtype(np.int64).itemsize       # 8


# --------------------------------------------------------------------------- #
# 1. Матрица расстояний
# --------------------------------------------------------------------------- #
class DistanceMatrix:
    """Матрица расстояний (смежности) размера n x n в float64.

    Хранится полная симметричная матрица (не треугольная упаковка):
    для муравьиных алгоритмов важна скорость произвольного доступа
    dist[i, j] из векторизованных выборок, а не экономия памяти.

    Сложность: память O(n^2), доступ O(1).
    """

    __slots__ = ("_data", "n")

    def __init__(self, data: np.ndarray) -> None:
        data = np.ascontiguousarray(data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] != data.shape[1]:
            raise ValueError(f"Ожидалась квадратная матрица, получено {data.shape}")
        if not np.isfinite(data).all():
            raise ValueError("Матрица расстояний содержит NaN/Inf")
        if not np.allclose(np.diag(data), 0.0):
            raise ValueError("Диагональ матрицы расстояний должна быть нулевой")
        self._data = data
        self.n = int(data.shape[0])

    @property
    def data(self) -> np.ndarray:
        """Прямой доступ к ndarray (без копирования)."""
        return self._data

    def theoretical_bytes(self) -> int:
        """Теоретический объём: n * n * sizeof(float64)."""
        return self.n * self.n * FLOAT64_SIZE

    def actual_bytes(self) -> int:
        """Фактический объём буфера ndarray в байтах."""
        return int(self._data.nbytes)

    def as_symmetric_triu_bytes(self) -> int:
        """Оценка объёма при упаковке верхнего треугольника (для сравнения)."""
        return self.n * (self.n - 1) // 2 * FLOAT64_SIZE

    def __getitem__(self, idx):
        return self._data[idx]

    def __array__(self, dtype=None, copy=None):  # noqa: D105
        if dtype is None:
            return self._data
        return self._data.astype(dtype, copy=False)

    def __repr__(self) -> str:  # pragma: no cover
        return f"DistanceMatrix(n={self.n}, bytes={self.actual_bytes()})"


# --------------------------------------------------------------------------- #
# 2. Матрица феромонов
# --------------------------------------------------------------------------- #
class PheromoneMatrix:
    """Матрица уровня феромона tau[i, j] (n x n, float64).

    Инициализируется значением tau0 (по умолчанию 1/(n * L_nn) — эвристика
    MMAS). Хранит полную матрицу, включая диагональ, что позволяет
    обновлять её одной векторизованной операцией без масок.

    Сложность: память O(n^2), обновление O(n^2) за итерацию.
    """

    __slots__ = ("_tau", "n", "tau_min", "tau_max", "tau0")

    def __init__(self, n: int, tau0: float = 1.0) -> None:
        if n <= 0:
            raise ValueError("n должно быть положительным")
        if not np.isfinite(tau0) or tau0 <= 0:
            raise ValueError("tau0 должен быть положительным конечным числом")
        self.n = int(n)
        self.tau0 = float(tau0)
        self._tau = np.full((self.n, self.n), self.tau0, dtype=np.float64)
        # Границы для MMAS (для классического AS не используются).
        self.tau_min = 0.0
        self.tau_max = float("inf")

    # -- доступ ---------------------------------------------------------- #
    @property
    def data(self) -> np.ndarray:
        return self._tau

    def set_bounds(self, tau_min: float, tau_max: float) -> None:
        """Устанавливает границы [tau_min, tau_max] и зажимает текущие значения."""
        if tau_min <= 0 or tau_max < tau_min:
            raise ValueError(f"Некорректные границы феромона: [{tau_min}, {tau_max}]")
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        np.clip(self._tau, self.tau_min, self.tau_max, out=self._tau)

    def clip(self) -> None:
        """Ограничивает феромон коридором [tau_min, tau_max] (MMAS)."""
        np.clip(self._tau, self.tau_min, self.tau_max, out=self._tau)

    def evaporate(self, rho: float) -> None:
        """Испарение: tau <- (1 - rho) * tau, одна векторизованная операция."""
        self._tau *= (1.0 - rho)

    def deposit(self, routes: np.ndarray, weights: np.ndarray) -> None:
        """Отложение феромона на рёбрах набора маршрутов.

        routes  — массив (m, n) индексов вершин,
        weights — массив (m,) количество феромона на маршрут.
        Используется np.add.at, корректно обрабатывающий повторы рёбер.
        """
        if routes.size == 0:
            return
        src = routes.reshape(-1)
        dst = np.roll(routes, -1, axis=1).reshape(-1)
        w = np.repeat(np.asarray(weights, dtype=np.float64), routes.shape[1])
        np.add.at(self._tau, (src, dst), w)
        np.add.at(self._tau, (dst, src), w)

    def reset(self, value: float | None = None) -> None:
        self._tau.fill(self.tau0 if value is None else float(value))

    def theoretical_bytes(self) -> int:
        return self.n * self.n * FLOAT64_SIZE

    def actual_bytes(self) -> int:
        return int(self._tau.nbytes)

    def __repr__(self) -> str:  # pragma: no cover
        return (f"PheromoneMatrix(n={self.n}, bytes={self.actual_bytes()}, "
                f"range=[{float(self._tau.min()):.3e}, {float(self._tau.max()):.3e}])")


# --------------------------------------------------------------------------- #
# 3. Табу-массив (boolean mask) посещённых вершин
# --------------------------------------------------------------------------- #
class VisitedMask:
    """Табу-массив посещённых вершин — булева маска длины n.

    Для колонии из m муравьёв маска хранится как матрица (m, n) типа bool:
    это O(n) на муравья и переводит проверку «вершина уже в маршруте» в
    O(1) без хеширования множеств.
    """

    __slots__ = ("_mask", "m", "n")

    def __init__(self, n: int, m: int = 1) -> None:
        if n <= 0 or m <= 0:
            raise ValueError("n и m должны быть положительными")
        self.n = int(n)
        self.m = int(m)
        self._mask = np.zeros((self.m, self.n), dtype=np.bool_)

    @property
    def data(self) -> np.ndarray:
        return self._mask

    def reset(self) -> None:
        self._mask.fill(False)

    def visit(self, ant: int, city: int) -> None:
        self._mask[ant, city] = True

    def is_visited(self, ant: int, city: int) -> bool:
        return bool(self._mask[ant, city])

    def visited_count(self, ant: int) -> int:
        return int(np.count_nonzero(self._mask[ant]))

    def theoretical_bytes(self) -> int:
        return self.m * self.n * BOOL_SIZE

    def actual_bytes(self) -> int:
        return int(self._mask.nbytes)

    def __repr__(self) -> str:  # pragma: no cover
        return f"VisitedMask(m={self.m}, n={self.n}, bytes={self.actual_bytes()})"


# --------------------------------------------------------------------------- #
# 4. Списки кандидатов
# --------------------------------------------------------------------------- #
class CandidateLists:
    """Списки k ближайших соседей для каждой вершины.

    Структура: массив (n, k) индексов int64, отсортированный по возрастанию
    расстояния. Используется в MMAS-CL для ограничения выбора следующего
    города «жадным» подмножеством, что на порядок сокращает объём работы
    на итерации при сохранении качества.

    Сложность: построение O(n^2 + n*k*log k), память O(n*k),
    выборка кандидатов для вершины — O(1).
    """

    __slots__ = ("_lists", "n", "k", "dist")

    def __init__(self, dist: np.ndarray, k: int = 10) -> None:
        dist = np.asarray(dist, dtype=np.float64)
        n = int(dist.shape[0])
        if dist.shape != (n, n):
            raise ValueError("Ожидалась квадратная матрица расстояний")
        k = int(max(1, min(k, n - 1)))
        self.n = n
        self.k = k
        self.dist = dist

        # argpartition по строкам: O(n^2) + O(n * k), затем сортировка k значений.
        # Диагональ исключается из выбора: город не является соседом сам себе.
        work = dist.copy()
        np.fill_diagonal(work, np.inf)
        # argpartition по строкам: O(n^2) + O(n * k), затем сортировка k значений.
        part = np.argpartition(work, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        order = np.argsort(work[rows, part], axis=1)
        self._lists = np.ascontiguousarray(part[rows, order], dtype=np.int64)

    @property
    def data(self) -> np.ndarray:
        return self._lists

    def neighbors_of(self, city: int) -> np.ndarray:
        return self._lists[city]

    def theoretical_bytes(self) -> int:
        return self.n * self.k * INT64_SIZE

    def actual_bytes(self) -> int:
        return int(self._lists.nbytes)

    def verify(self) -> bool:
        """Проверка корректности: кандидаты отсортированы и не содержат саму вершину."""
        for i in range(self.n):
            row = self._lists[i]
            if i in row:
                return False
            d = self.dist[i, row]
            if np.any(np.diff(d) < 0):
                return False
        return True

    def __repr__(self) -> str:  # pragma: no cover
        return f"CandidateLists(n={self.n}, k={self.k}, bytes={self.actual_bytes()})"


# --------------------------------------------------------------------------- #
# Профилирование памяти
# --------------------------------------------------------------------------- #
def measure_peak_bytes(build_fn, *args, **kwargs) -> int:
    """Пиковый объём памяти (байт) при выполнении build_fn под tracemalloc."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        obj = build_fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del obj
    return int(peak)


@dataclass
class StructureProfile:
    """Результат профилирования набора структур для одного n."""

    n: int
    k: int
    theoretical_total: int
    actual_total: int
    per_structure: dict = field(default_factory=dict)

    @property
    def overhead_ratio(self) -> float:
        """Отношение факт/теория (близко к 1.0 => накладных расходов нет)."""
        return self.actual_total / self.theoretical_total if self.theoretical_total else 0.0

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "k": self.k,
            "theoretical_bytes": self.theoretical_total,
            "actual_bytes": self.actual_total,
            "overhead_ratio": round(self.overhead_ratio, 4),
            "per_structure": self.per_structure,
        }


def profile_structures(dist: np.ndarray, k: int = 10) -> StructureProfile:
    """Профилирует все четыре структуры для готовой матрицы расстояний.

    Теоретическая память считается по формулам:
        DistMatrix  = n^2 * 8
        Pheromone   = n^2 * 8
        VisitedMask = n * 1            (на одного муравья)
        Candidates  = n * k * 8
    """
    n = int(dist.shape[0])
    dmat = DistanceMatrix(dist)
    pher = PheromoneMatrix(n, tau0=1.0)
    mask = VisitedMask(n, m=1)
    cand = CandidateLists(dist, k=k)

    theoretical = {
        "distance_matrix": dmat.theoretical_bytes(),
        "pheromone_matrix": pher.theoretical_bytes(),
        "visited_mask": mask.theoretical_bytes(),
        "candidate_lists": cand.theoretical_bytes(),
    }
    actual = {
        "distance_matrix": dmat.actual_bytes(),
        "pheromone_matrix": pher.actual_bytes(),
        "visited_mask": mask.actual_bytes(),
        "candidate_lists": cand.actual_bytes(),
    }
    per_structure = {
        name: {
            "theoretical_bytes": theoretical[name],
            "actual_bytes": actual[name],
            "ratio": round(actual[name] / theoretical[name], 4) if theoretical[name] else 0.0,
        }
        for name in theoretical
    }
    # total_both = объём только буферов (без питона-обёрток)
    return StructureProfile(
        n=n,
        k=cand.k,
        theoretical_total=sum(theoretical.values()),
        actual_total=sum(actual.values()),
        per_structure=per_structure,
    )


def measure_peak_matrix_memory(n: int, k: int = 10, seed: int = 42) -> dict:
    """Синтетический эксперимент: пик tracemalloc при построении структур для n.

    Возвращает теоретический и фактический пик в байтах. Случайные координаты
    генерируются фиксированным seed — эксперимент воспроизводим.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1000.0, size=(n, 2))

    def build() -> dict:
        from src.parser import build_distance_matrix

        dist = build_distance_matrix(coords)
        return {
            "distance_matrix": DistanceMatrix(dist),
            "pheromone_matrix": PheromoneMatrix(n, tau0=1.0),
            "visited_mask": VisitedMask(n, m=1),
            "candidate_lists": CandidateLists(dist, k=k),
        }

    # tracemalloc не видит память NumPy-буферов, аллоцированных до start(),
    # поэтому стартуем до построения и смотрим пик.
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        objs = build()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Суммарный объём буферов — независимая от tracemalloc проверка.
    buffer_bytes = sum(
        obj.actual_bytes() for obj in objs.values()
    )
    theoretical = (
        n * n * FLOAT64_SIZE * 2   # расстояния + феромоны
        + n * BOOL_SIZE            # табу-маска одного муравья
        + n * k * INT64_SIZE       # списки кандидатов
    )
    del objs
    return {
        "n": n,
        "k": k,
        "theoretical_bytes": int(theoretical),
        "buffer_bytes": int(buffer_bytes),
        "tracemalloc_peak_bytes": int(peak),
    }


def pretty_bytes(num: int | float) -> str:
    """Человекочитаемый размер: 1 234 567 -> '1.18 МБ'."""
    num = float(num)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if abs(num) < 1024.0:
            return f"{num:.2f} {unit}"
        num /= 1024.0
    return f"{num:.2f} ТБ"


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    from src.parser import load_instance

    inst, dist = load_instance("berlin52")
    prof = profile_structures(dist, k=10)
    print(prof.as_dict())
    print("Кандидаты корректны:", CandidateLists(dist, k=10).verify())
    for n in (20, 100, 200):
        print(measure_peak_matrix_memory(n, k=10))
    print("sizeof(list of 1000 ints:", sys.getsizeof(list(range(1000))))
