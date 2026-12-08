"""Векторизованные (NumPy) реализации муравьиных алгоритмов для задачи TSP.

Реализовано:
    * Ant System (AS)                      — классическая схема Дориго (1991);
    * Max-Min Ant System (MMAS)            — Штюцле и Хоос (1997, 2000);
    * MMAS с ограничением кандидатов (CL)  — списки k ближайших соседей
                                             в процедуре принятия решения;
    * локальный поиск 2-opt (векторизованный best-improvement).

Ключевая идея по производительности: построение маршрутов не содержит
циклов по муравьям — на каждом шаге строятся матрицы (m, n) вероятностей
и выборы делаются векторно через cumsum. Это даёт 50-100x ускорение
по сравнению с пошаговой реализацией на Python.

Обозначения:
    n — число городов, m — число муравьёв,
    tau[i, j] — феромон на ребре (i, j),
    eta[i, j] = 1 / d(i, j) — эвристика видимости,
    alpha — вес феромона, beta — вес эвристики, rho — коэффициент испарения.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.parser import route_length
from src.structures import CandidateLists, PheromoneMatrix, VisitedMask

# Методы, доступные пользователю.
METHODS = ("AS", "MMAS", "MMAS_2OPT", "MMAS_CL_2OPT")


# --------------------------------------------------------------------------- #
# Вспомогательные вычисления
# --------------------------------------------------------------------------- #
def build_eta_beta(dist: np.ndarray, beta: float) -> np.ndarray:
    """Эвристика видимости eta^beta (n x n), диагональ занулена.

    Используется допуск: при d=0 (диагональ) эвристика равна нулю, чтобы
    муравей mог выбрать только реально существующее ребро.
    """
    with np.errstate(divide="ignore"):
        eta = np.where(dist > 0, 1.0 / np.where(dist > 0, dist, 1.0), 0.0)
    return np.power(eta, float(beta)).astype(np.float64, copy=False)


def tour_lengths(routes: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Длины маршрутов для матрицы (m, n) — одна векторизованная операция."""
    if routes.size == 0:
        return np.zeros(0, dtype=np.float64)
    return dist[routes, np.roll(routes, -1, axis=1)].sum(axis=1)


# --------------------------------------------------------------------------- #
# Построение маршрутов
# --------------------------------------------------------------------------- #
def construct_routes(
    tau: np.ndarray,
    eta_beta: np.ndarray,
    n_ants: int,
    rng: np.random.Generator,
    candidates: np.ndarray | None = None,
    alpha: float = 1.0,
) -> np.ndarray:
    """Строит маршруты для всей колонии за n шагов (без цикла по муравьям).

    :param tau: матрица феромонов (n, n)
    :param eta_beta: эвристика eta^beta (n, n)
    :param n_ants: число муравьёв m
    :param rng: генератор случайных чисел (воспроизводимость)
    :param candidates: массив (n, k) индексов кандидатов или None
    :param alpha: степень феромона (матрица tau**alpha строится один раз)
    :return: массив (m, n) индексов городов
    """
    n = tau.shape[0]
    tau_pow = np.power(tau, float(alpha)) if alpha != 1.0 else tau
    mask = VisitedMask(n, n_ants)          # булева табу-маска (m, n)
    routes = np.empty((n_ants, n), dtype=np.int64)
    ar = np.arange(n_ants)

    start = rng.integers(0, n, size=n_ants)
    routes[:, 0] = start
    mask.data[ar, start] = True

    if candidates is not None:
        # --- MMAS-CL: основная работа идёт на матрицах (m x k), k << n ----- #
        k = candidates.shape[1]
        for step in range(1, n):
            cur = routes[:, step - 1]
            cand = candidates[cur]                       # (m, k)
            sub_tau = tau_pow[cur[:, None], cand]        # (m, k)
            sub_eta = eta_beta[cur[:, None], cand]       # (m, k)
            visited_c = mask.data[ar[:, None], cand]     # (m, k) — строки = муравьи
            prob_k = np.where(visited_c, 0.0, sub_tau * sub_eta)

            tot_k = prob_k.sum(axis=1, keepdims=True)
            go_full = (tot_k <= 0.0).ravel()             # кандидаты исчерпаны

            csum = np.cumsum(prob_k, axis=1)
            r = rng.random((n_ants, 1)) * tot_k
            pos = np.sum(csum < r, axis=1)
            np.clip(pos, 0, k - 1, out=pos)

            chosen = cand[ar, pos]                       # город-кандидат
            if go_full.any():                            # редкий откат к (m x n)
                idx = np.flatnonzero(go_full)
                full = tau_pow[cur[idx]] * eta_beta[cur[idx]]
                full[mask.data[idx]] = 0.0
                ftot = full.sum(axis=1, keepdims=True)
                fc = np.cumsum(full, axis=1)
                fr = rng.random((idx.size, 1)) * ftot
                chosen[idx] = np.clip(np.sum(fc < fr, axis=1), 0, n - 1)

            routes[:, step] = chosen
            mask.data[ar, chosen] = True                 # обновление табу-маски
        return routes

    for step in range(1, n):
        cur = routes[:, step - 1]
        # (m, n): вес рёбер из текущего города каждого муравья
        prob = tau_pow[cur] * eta_beta[cur]
        prob[mask.data] = 0.0             # запрет повторных посещений

        total = prob.sum(axis=1, keepdims=True)
        # Нормировка повышает численную устойчивость cumsum при малых tau.
        prob /= np.where(total > 0.0, total, 1.0)

        csum = np.cumsum(prob, axis=1)
        r = rng.random((n_ants, 1))
        nxt = np.sum(csum < r, axis=1)
        np.clip(nxt, 0, n - 1, out=nxt)

        routes[:, step] = nxt
        mask.data[ar, nxt] = True

    return routes


# --------------------------------------------------------------------------- #
# Локальный поиск 2-opt
# --------------------------------------------------------------------------- #
_TWO_OPT_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _two_opt_index_cache(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Кэш индексов пар разрывов (ii, jj) и маски допустимости для 2-opt.

    triu_indices зависит только от n, поэтому считается один раз на размер
    тура. Экономия существенна: при LS на каждой итерации 2-opt вызывается
    сотни раз, и построение индексов было сопоставимо с полезной работой.
    """
    cached = _TWO_OPT_CACHE.get(n)
    if cached is not None:
        return cached
    ii, jj = np.triu_indices(n, k=2)          # j >= i + 2
    valid = ~((ii == 0) & (jj == n - 1))      # (0, n-1) — вырожденный разворот кольца
    value = (ii, jj, valid)
    _TWO_OPT_CACHE[n] = value
    return value


def two_opt(route, dist: np.ndarray, max_passes: int = 200) -> tuple[np.ndarray, float]:
    """Векторизованный 2-opt (best improvement).

    На каждом проходе строится матрица приращений delta(i, j) для всех пар
    разрывов (n x n), выбирается максимальное улучшение, выполняется реверс
    сегмента [i+1 .. j]. Реверс циклический, поэтому корректно обрабатываются
    пары с j > i + 1 и исключается вырожденная пара (0, n-1).

    Сложность одного прохода — O(n^2), число проходов до локального
    оптимума на практике близко к O(n).

    Индексы пар разрывов (ii, jj) кэшируются по размеру тура: на типичном
    прогоне 2-opt вызывается сотни раз с одним и тем же n, и повторное
    построение triu_indices давало заметные накладные расходы.
    """
    tour = np.asarray(route, dtype=np.int64).copy()
    n = tour.size
    if n < 4:
        return tour, route_length(tour, dist)

    ii, jj, valid = _two_opt_index_cache(n)

    for _ in range(max_passes):
        a = tour[ii]
        b = tour[ii + 1]
        c = tour[jj]
        d = tour[(jj + 1) % n]
        # Выигрыш от замены рёбер (a,b),(c,d) на (a,c),(b,d)
        delta = dist[a, b] + dist[c, d] - dist[a, c] - dist[b, d]
        delta = np.where(valid, delta, 0.0)

        k = int(np.argmax(delta))
        gain = float(delta[k])
        if gain <= 1e-12:                     # улучшений нет — локальный оптимум
            break

        i, j = int(ii[k]), int(jj[k])
        # Реверс сегмента [i+1 .. j]
        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]

    return tour, route_length(tour, dist)


def or_opt(route, dist: np.ndarray, max_segment: int = 3,
           max_moves: int = 400) -> tuple[np.ndarray, float]:
    """Or-opt: перенос сегмента длины 1..max_segment в другую позицию тура.

    Дополняет 2-opt: 2-opt разворачивает участки, Or-opt меняет порядок
    блоков без реверса. Совместное применение даёт существенно более
    глубокий локальный оптимум, что критично наberlin52.

    Сложность одного хода — O(n^2), общее число ходов ограничено max_moves.
    """
    tour = np.asarray(route, dtype=np.int64).copy()
    n = tour.size
    if n < 5:
        return tour, route_length(tour, dist)

    ar = np.arange(n)

    for _ in range(max_moves):
        best_gain = 0.0
        best_move = None

        for seg_len in range(1, max_segment + 1):
            if n - seg_len < 3:
                continue
            # Индексы начала сегмента; сегмент занимает [s, s+seg_len-1]
            s_idx = ar[: n - seg_len]
            seg_first = tour[s_idx]
            seg_last = tour[s_idx + seg_len - 1]
            prev_city = tour[(s_idx - 1) % n]
            next_city = tour[(s_idx + seg_len) % n]

            # Выигрыш от удаления сегмента из кольца
            removal = (dist[prev_city, seg_first] + dist[seg_last, next_city]
                       - dist[prev_city, next_city])

            # Вставка между (a, b): t_idx — позиция a. b = tour[(t_idx+1) % n]
            t_idx = ar
            a_city = tour[t_idx]
            b_city = tour[(t_idx + 1) % n]
            # Внешнее произведение: сетка (позиция вставки) x (начало сегмента)
            insertion = (dist[a_city[:, None], seg_first[None, :]]
                         + dist[seg_last[None, :], b_city[:, None]]
                         - dist[a_city, b_city][:, None])
            # gain[i, j] — выигрыш от переноса сегмента, начинающегося в s_idx[j],
            # в позицию t_idx[i] (между tour[i] и tour[i+1]).
            gain = removal[None, :] - insertion

            # Запрещаем вставку внутрь самого сегмента и вплотную к нему
            s_grid = s_idx[None, :]
            t_grid = t_idx[:, None]
            illegal = (t_grid >= s_grid - 1) & (t_grid <= s_grid + seg_len - 1)
            gain = np.where(illegal, -np.inf, gain)

            k = int(np.argmax(gain))
            g = float(gain.reshape(-1)[k])
            if g > best_gain + 1e-12:
                best_gain = g
                width = gain.shape[1]
                ti = int(t_idx[k // width])      # позиция вставки
                si = int(s_idx[k % width])       # начало сегмента
                best_move = (si, seg_len, ti)

        if best_move is None:
            break

        si, seg_len, ti = best_move
        tour = _apply_or_move(tour, si, seg_len, ti)

    return tour, route_length(tour, dist)


def _apply_or_move(tour: np.ndarray, si: int, seg_len: int, ti: int) -> np.ndarray:
    """Переносит сегмент [si, si+seg_len-1] сразу после позиции ti."""
    n = tour.size
    seg = tour[si: si + seg_len]
    rest = np.concatenate([tour[:si], tour[si + seg_len:]])
    # ti — позиция города, после которого вставляем, в исходном туре
    city = tour[ti]
    pos = int(np.where(rest == city)[0][0])
    return np.concatenate([rest[: pos + 1], seg, rest[pos + 1:]])


def local_search(route, dist: np.ndarray, use_or_opt: bool = True,
                 max_rounds: int = 12) -> tuple[np.ndarray, float]:
    """Комбинированный локальный поиск: 2-opt и Or-opt до взаимной стабилизации."""
    tour = np.asarray(route, dtype=np.int64).copy()
    length = route_length(tour, dist)

    for _ in range(max_rounds):
        tour, length = two_opt(tour, dist)
        if use_or_opt:
            new_tour, new_len = or_opt(tour, dist)
            if new_len < length - 1e-9:
                tour, length = new_tour, new_len
                continue
        break

    return tour, route_length(tour, dist)


# --------------------------------------------------------------------------- #
# Конфигурация и результат
# --------------------------------------------------------------------------- #
@dataclass
class ACOConfig:
    """Гиперпараметры муравьиного алгоритма."""

    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.1
    iterations: int = 100
    n_ants: int | None = None       # None => m = n
    q: float = 1.0                  # количество откладываемого феромона
    k_candidates: int = 10
    seed: int = 42
    use_2opt: bool = False
    ls_interval: int = 10           # как часто запускать 2-opt над best
    ls_top: int = 1                 # сколько лучших муравьёв итерации улучшать LS
    stagnation_limit: int = 40      # итераций без улучшения до перезапуска (MMAS)
    # --- расширение практики: равный бюджет времени для честного anytime ----
    # Добавлено в копии проекта tsp-metaheuristics-practice. Логика алгоритма
    # не меняется: это единственный дополнительный критерий остановки, без
    # которого нельзя сравнивать методы при равном времени (эксперимент Б).
    time_budget_sec: float | None = None

    def resolved_ants(self, n: int) -> int:
        return int(self.n_ants if self.n_ants else n)


def default_config(method: str = "MMAS", **overrides) -> "ACOConfig":
    """Гиперпараметры по умолчанию для конкретного метода.

    Классические публикации используют разные режимы испарения:
    AS (Дориго, 1996) — rho = 0.5, MMAS (Штюцле-Хоос, 2000) — rho = 0.02..0.2.
    Единый rho приводит к деградации одного из методов, поэтому дефолт
    выбирается по методу, а overrides позволяют переопределить любой параметр.
    """
    overrides.setdefault("rho", 0.5 if method == "AS" else 0.1)
    return ACOConfig(**overrides)


@dataclass
class ACOResult:
    """Итог одного запуска: лучшее решение, история сходимости, тайминги."""

    method: str
    best_route: np.ndarray
    best_length: float
    history: list[float]
    n_ants: int
    iterations: int
    elapsed: float
    pheromone: np.ndarray | None = None
    ls_calls: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "best_length": round(float(self.best_length), 3),
            "n_ants": self.n_ants,
            "iterations": self.iterations,
            "elapsed_sec": round(self.elapsed, 4),
            "ls_calls": self.ls_calls,
            **self.extra,
        }


# --------------------------------------------------------------------------- #
# Основной решатель
# --------------------------------------------------------------------------- #
def solve_aco(dist: np.ndarray, method: str = "MMAS", cfg: ACOConfig | None = None,
              init_tour_length: float | None = None,
              init_route: np.ndarray | None = None) -> ACOResult:
    """Решает задачу TSP выбранным методом муравьиной оптимизации.

    :param dist: матрица расстояний (n, n)
    :param method: 'AS' | 'MMAS' | 'MMAS_2OPT' | 'MMAS_CL_2OPT'
    :param cfg: гиперпараметры (по умолчанию ACOConfig())
    :param init_tour_length: длина жадного тура L_nn — база инициализации tau0
                             для MMAS (tau0 = 1 / (rho * L_nn))
    :param init_route: сам жадный тур; если задан, он становится стартовым
                       лучшим решением, и MMAS откладывает феромон по нему
                       уже с первой итерации
    """
    if method not in METHODS:
        raise ValueError(f"Неизвестный метод {method!r}, допустимо: {METHODS}")
    cfg = cfg or default_config(method)
    dist = np.asarray(dist, dtype=np.float64)
    n = int(dist.shape[0])
    m = cfg.resolved_ants(n)

    rng = np.random.default_rng(cfg.seed)
    eta_beta = build_eta_beta(dist, cfg.beta)
    use_cl = method == "MMAS_CL_2OPT"
    use_ls = cfg.use_2opt or method in ("MMAS_2OPT", "MMAS_CL_2OPT")
    is_mmas = method != "AS"

    candidates = CandidateLists(dist, k=cfg.k_candidates).data if use_cl else None

    # --- инициализация феромона ------------------------------------------ #
    # MMAS (Штюцле-Хоос): tau0 = 1 / (rho * L_nn), где L_nn — длина жадного
    # тура. Это ключевое отличие от AS: масштаб феромона согласован с
    # масштабом приращений q / L, иначе испарение «съедает» сигнал.
    if is_mmas:
        ref = init_tour_length if init_tour_length and init_tour_length > 0 else float(n)
        tau0 = 1.0 / (cfg.rho * ref)
    else:
        tau0 = 1.0                            # AS: классическая константа
    pher = PheromoneMatrix(n, tau0=tau0)

    if is_mmas:
        # Границы MMAS: p_best = 0.05, средняя степень вершины ~ n / 2.
        p_best = 0.05
        tau_max = 1.0 / (cfg.rho * max(ref, 1e-9))
        tau_min = tau_max * (1.0 - p_best ** (1.0 / n)) / ((n / 2.0 - 1.0) * p_best ** (1.0 / n))
        pher.set_bounds(max(tau_min, 1e-12), tau_max)

    history: list[float] = []
    anytime: list[tuple[float, float]] = []
    ls_calls = 0
    no_improve = 0
    iters_done = 0

    # Стартовое лучшее решение: жадный тур, если он передан вызывающей стороной.
    if init_route is not None:
        best_route: np.ndarray | None = np.asarray(init_route, dtype=np.int64).copy()
        best_length = route_length(best_route, dist)
    else:
        best_route = None
        best_length = float("inf")

    t0 = time.perf_counter()

    for it in range(cfg.iterations):
        if cfg.time_budget_sec is not None and (time.perf_counter() - t0) >= cfg.time_budget_sec:
            break
        t_it0 = time.perf_counter()
        routes = construct_routes(pher.data, eta_beta, m, rng, candidates=candidates,
                                  alpha=cfg.alpha)
        lengths = tour_lengths(routes, dist)

        # --- локальный поиск (интенсификация) ----------------------------- #
        # LS применяется к ls_top лучшим муравьям итерации: чем шире охват,
        # тем глубже локальный оптимум, но дороже одна итерация.
        if use_ls:
            order = np.argsort(lengths)[: max(1, cfg.ls_top)]
            for idx in order:
                tour0 = routes[int(idx)]
                if float(lengths[int(idx)]) > best_length * 1.25:
                    continue
                ls_route, ls_len = local_search(tour0, dist)
                ls_calls += 1
                if ls_len < float(lengths[int(idx)]):
                    routes[int(idx)] = ls_route
                    lengths[int(idx)] = ls_len
                if ls_len < best_length - 1e-9:
                    best_route, best_length = ls_route.copy(), ls_len
                    no_improve = 0

        k_iter = int(np.argmin(lengths))
        iter_route = routes[k_iter].copy()
        iter_len = float(lengths[k_iter])

        if iter_len < best_length - 1e-9:
            best_route, best_length = iter_route.copy(), iter_len
            no_improve = 0
        else:
            no_improve += 1

        # --- обновление феромона ---------------------------------------- #
        pher.evaporate(cfg.rho)
        if is_mmas:
            # MMAS: феромон откладывает только лучшее найденное решение.
            pher.deposit(best_route[None, :], np.array([cfg.q / best_length]))
            pher.clip()

            if no_improve >= cfg.stagnation_limit:
                # стагнация — реинициализация феромона к tau_max
                pher.reset(pher.tau_max)
                no_improve = 0
        else:
            # Ant System: откладывают все муравьи, пропорционально 1/L_k
            weights = cfg.q / lengths
            pher.deposit(routes, weights)

        history.append(best_length)
        anytime.append((round(time.perf_counter() - t0, 5), round(float(best_length), 3)))
        iters_done = it + 1

    elapsed = time.perf_counter() - t0
    if best_route is None:  # pragma: no cover - возможен только при iterations=0
        raise RuntimeError("Не найдено ни одного решения: iterations должен быть > 0")

    return ACOResult(
        method=method,
        best_route=best_route,
        best_length=float(best_length),
        history=history,
        n_ants=m,
        iterations=iters_done,
        elapsed=elapsed,
        pheromone=pher.data.copy(),
        ls_calls=ls_calls,
        extra={"alpha": cfg.alpha, "beta": cfg.beta, "rho": cfg.rho,
               "k_candidates": cfg.k_candidates if use_cl else 0,
               "use_2opt": bool(use_ls),
               "anytime": anytime},
    )


# --------------------------------------------------------------------------- #
# Самопроверка математики
# --------------------------------------------------------------------------- #
def self_check(dist: np.ndarray, optimum: float, route, tol: float = 0.03) -> bool:
    """Проверяет, что найденный маршрут не хуже optimum*(1 + tol) и валиден."""
    from src.parser import validate_tour

    n = int(dist.shape[0])
    validate_tour(route, n)
    length = route_length(route, dist)
    if not np.isfinite(length):
        return False
    return length <= optimum * (1.0 + tol) + 1e-9


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    from src.baselines import nearest_neighbor
    from src.parser import load_instance

    for name in ("eil51", "berlin52", "eil76", "kroA100"):
        inst, dist = load_instance(name)
        nn_route, nn_len = nearest_neighbor(dist)
        for method in METHODS:
            res = solve_aco(dist, method,
                            default_config(method, iterations=120, seed=42),
                            init_tour_length=nn_len)
            ok = "OK" if res.best_length <= inst.optimum * 1.03 else "!!"
            print(f"{name:9s} {method:13s} L={res.best_length:9.1f} "
                  f"opt={inst.optimum:6d} dev={100*(res.best_length/inst.optimum-1):6.2f}% "
                  f"t={res.elapsed:6.2f}s {ok}")
