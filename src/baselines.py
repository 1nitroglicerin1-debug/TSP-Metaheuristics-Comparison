"""Базовые (эталонные) алгоритмы для сравнения с муравьиными.

    * Nearest Neighbor (NN)   — жадный детерминированный алгоритм, O(n^2);
    * Simulated Annealing (SA) — имитация отжига с 2-opt-соседством,
                                 стохастический, O(T * n) операций.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.aco import local_search, two_opt
from src.parser import route_length, validate_tour


# --------------------------------------------------------------------------- #
# Жадный алгоритм
# --------------------------------------------------------------------------- #
def nearest_neighbor(dist: np.ndarray, start: int = 0) -> tuple[np.ndarray, float]:
    """Nearest Neighbor: из текущего города идём в ближайший непосещённый.

    Сложность O(n^2) по времени и O(n) по дополнительной памяти.
    Результат детерминирован при фиксированном start.
    """
    dist = np.asarray(dist, dtype=np.float64)
    n = int(dist.shape[0])
    visited = np.zeros(n, dtype=bool)
    route = np.empty(n, dtype=np.int64)

    cur = int(start) % n
    route[0] = cur
    visited[cur] = True

    for step in range(1, n):
        row = dist[cur].copy()
        row[visited] = np.inf
        nxt = int(np.argmin(row))
        route[step] = nxt
        visited[nxt] = True
        cur = nxt

    return route, route_length(route, dist)


def nearest_neighbor_best(dist: np.ndarray) -> tuple[np.ndarray, float]:
    """NN со всеми возможными стартовыми городами — берём лучший.

    Сложность O(n^3) по времени, служит верхней границей качества жадного
    подхода и стартовым решением для имитации отжига.
    """
    n = int(dist.shape[0])
    best_route, best_len = None, float("inf")
    for s in range(n):
        route, length = nearest_neighbor(dist, start=s)
        if length < best_len:
            best_route, best_len = route, length
    return best_route, best_len


# --------------------------------------------------------------------------- #
# Имитация отжига
# --------------------------------------------------------------------------- #
@dataclass
class SAResult:
    best_route: np.ndarray
    best_length: float
    history: list[float]
    elapsed: float
    elapsed: float
    iterations: int
    anytime: list[tuple[float, float]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "method": "SA",
            "best_length": round(float(self.best_length), 3),
            "iterations": self.iterations,
            "elapsed_sec": round(self.elapsed, 4),
        }


def simulated_annealing(
    dist: np.ndarray,
    seed: int = 42,
    iterations: int = 60000,
    t0: float | None = None,
    t_end: float = 1e-3,
    cooling: str = "geometric",
    init_route: np.ndarray | None = None,
    polish: bool = True,
    time_budget_sec: float | None = None,
) -> SAResult:
    """Имитация отжига с соседством типа «реверс сегмента» (2-opt move).

    :param t0: начальная температура; по умолчанию 5% от средней длины ребра
    :param cooling: 'geometric' (T *= 0.999) или 'linear'
    :param init_route: стартовый маршрут (по умолчанию NN-эвристика)
    :param polish: финальная зачистка 2-opt до локального оптимума
    """
    dist = np.asarray(dist, dtype=np.float64)
    n = int(dist.shape[0])
    rng = np.random.default_rng(seed)

    if init_route is None:
        route, cur_len = nearest_neighbor(dist)
    else:
        route = np.asarray(init_route, dtype=np.int64).copy()
        cur_len = route_length(route, dist)

    validate_tour(route, n)
    best_route, best_len = route.copy(), cur_len

    if t0 is None:
        t0 = 0.05 * float(dist[dist > 0].mean())
    temp = float(t0)
    if cooling == "geometric":
        decay = (t_end / temp) ** (1.0 / max(iterations, 1))
    else:
        decay = None

    # Практика: при заданном бюджете времени число итераций неизвестно заранее,
    # поэтому температура охлаждается по доле исчерпанного времени, а не по
    # номеру итерации. Иначе отжиг «выгорает» за доли секунды и равный бюджет
    # времени превращается в неравный.
    history: list[float] = []
    anytime: list[tuple[float, float]] = []
    t_start = time.perf_counter()
    it_done = 0

    use_time_cooling = time_budget_sec is not None and time_budget_sec > 0
    t0_value = float(temp)

    for it in range(iterations):
        now = time.perf_counter()
        frac = (now - t_start) / time_budget_sec if use_time_cooling else it / max(iterations, 1)
        if use_time_cooling and frac >= 1.0:
            break

        # Температура как функция прогресса: геометрический или линейный закон
        # в обоих режимах (по времени / по итерациям).
        if decay is not None:
            temp = max(t0_value * (float(decay) ** (frac * max(iterations, 1))), 1e-12)
        else:
            temp = max(t0_value + (t_end - t0_value) * frac, 1e-12)

        # случайный разворот сегмента [i+1 .. j]
        i = int(rng.integers(0, n - 2))
        j = int(rng.integers(i + 2, n))
        if i == 0 and j == n - 1:
            continue

        a, b = route[i], route[i + 1]
        c, d = route[j], route[(j + 1) % n]
        delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]

        if delta < 0 or rng.random() < np.exp(-delta / max(temp, 1e-12)):
            route[i + 1:j + 1] = route[i + 1:j + 1][::-1]
            cur_len += delta
            if cur_len < best_len - 1e-9:
                best_route, best_len = route.copy(), cur_len
                anytime.append((round(time.perf_counter() - t_start, 5), round(float(best_len), 3)))

        if it % 500 == 0:
            history.append(best_len)
        it_done = it + 1

    if polish:
        polished, pol_len = local_search(best_route, dist)
        if pol_len < best_len:
            best_route, best_len = polished, pol_len

    elapsed = time.perf_counter() - t_start
    history.append(best_len)
    anytime.append((round(elapsed, 5), round(float(best_len), 3)))
    return SAResult(best_route=best_route, best_length=float(best_len),
                    history=history, elapsed=elapsed, iterations=it_done,
                    anytime=anytime)


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    from src.parser import load_instance

    for name in ("eil51", "berlin52", "eil76", "kroA100"):
        inst, dist = load_instance(name)
        _, nn_len = nearest_neighbor(dist)
        _, nnb_len = nearest_neighbor_best(dist)
        sa = simulated_annealing(dist, seed=42, iterations=40000)
        print(f"{name:9s} opt={inst.optimum:6d} NN={nn_len:8.0f} "
              f"NN*={nnb_len:8.0f} SA={sa.best_length:8.0f} ({sa.elapsed:.1f}s)")
