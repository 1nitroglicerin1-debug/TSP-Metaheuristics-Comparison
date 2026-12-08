"""Генетический алгоритм (GA) и меметический гибрид (GA_LS) для задачи TSP.

Реализация с нуля на NumPy. Операторы выбраны под специфику TSP, где
решение — перестановка городов, поэтому обычный одноточечный кроссовер
неприменим (породит дубликаты и потерянные города):

* **селекция** — турнирная (``k`` случайных особей, побеждает лучшая).
  Давление отбора регулируется размером турнира: ``k = 2`` почти
  нейтрально, ``k = 6`` быстро сужает популяцию;
* **кроссовер** — упорядоченный (OX, Ordered Crossover): сегмент первого
  родителя копируется в потомка на свои позиции, остальные позиции
  заполняются городами второго родителя в порядке их обхода, начиная
  сразу за сегментом. OX сохраняет **относительный порядок** городов,
  что для TSP важнее абсолютных позиций;
* **мутация** — инверсия случайного сегмента. Обращение порядка —
  единственный «естественный» для TSP оператор: оно меняет маршрут,
  но не ломает перестановку и моделирует классический 2-opt ход;
* **элитизм** — лучшие ``elitism`` особей переходят в следующее
  поколение без изменений, гарантируя монотонность лучшего решения.

Гибрид **GA_LS** (меметический алгоритм) отличается тем, что каждый
потомок-лидер поколения проходит тот же самый ``local_search``
(2-opt + Or-opt) из :mod:`src.aco`, который использует MMAS_2OPT.
Это принципиальный момент методики: сравнение с MMAS_2OPT честно
только при **идентичной** процедуре усиления — иначе разница в качестве
отражала бы разные реализации локального поиска, а не разные метаэвристики.

Инициализация популяции смешанная: часть особей — маршруты жадного
алгоритма ближайшего соседа с разных стартов (быстрая сходимость),
остальные — случайные перестановки (разнообразие). Полностью случайная
популяция на ``n = 100`` первых сотен поколений работает впустую.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.aco import local_search
from src.common import AnytimeRecorder, RunResult, check_time_budget
from src.meta_structures import PopulationMatrix, estimate_pop_size
from src.parser import route_length


# --------------------------------------------------------------------------- #
# Генетические операторы
# --------------------------------------------------------------------------- #
def ordered_crossover(p1: np.ndarray, p2: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """Упорядоченный кроссовер (OX) двух перестановок.

    Схема:

    1. выбираются две точки разреза ``a < b``;
    2. сегмент ``p1[a:b]`` копируется в потомка на те же позиции;
    3. города ``p2`` просматриваются циклически начиная с ``b``,
       и каждый город, которого ещё нет в потомке, ставится в свободные
       позиции (сначала позиции после ``b``, затем до ``a``).

    Результат — всегда корректная перестановка ``0..n-1``: каждый город
    либо скопирован из первого родителя, либо взят ровно один раз
    из второго.
    """
    n = int(p1.size)
    a, b = sorted(int(v) for v in rng.integers(0, n + 1, size=2))
    if b - a < 1:                       # вырожденный разрез — расширяем
        a = min(a, n - 1)
        b = min(a + 1, n)

    child = np.full(n, -1, dtype=np.int64)
    child[a:b] = p1[a:b]

    # Позиции, которые осталось заполнить: сначала «хвост», потом «голова».
    fill_pos = np.concatenate((np.arange(b, n), np.arange(0, a)))
    if fill_pos.size:
        cyclic = np.concatenate((np.arange(b, n), np.arange(0, b)))
        taken = np.zeros(n, dtype=bool)
        taken[child[a:b]] = True
        # Города второго родителя в циклическом порядке, ещё не занятые.
        candidates = p2[cyclic]
        candidates = candidates[~taken[candidates]]
        child[fill_pos] = candidates[: fill_pos.size]
    return child


def inversion_mutation(route: np.ndarray, rng: np.random.Generator,
                       prob: float = 1.0) -> np.ndarray:
    """Инверсионная мутация: разворот случайного сегмента маршрута.

    Сегмент ``[a, b)`` разворачивается на месте. Разворот всего маршрута
    не меняет длины (это тот же тур), поэтому такой случай отбрасывается
    сдвигом правой границы.
    """
    out = np.asarray(route, dtype=np.int64).copy()
    n = out.size
    if n < 4 or rng.random() >= prob:
        return out

    a, b = sorted(int(v) for v in rng.integers(0, n + 1, size=2))
    if b - a < 2:
        return out
    if a == 0 and b == n:               # разворот целиком = тот же маршрут
        b -= 1
        if b - a < 2:
            return out
    out[a:b] = out[a:b][::-1]
    return out


def tournament_select(pop: np.ndarray, lengths: np.ndarray,
                      rng: np.random.Generator, k: int = 3) -> int:
    """Турнирная селекция: из ``k`` случайных особей выбирается лучшая."""
    idx = rng.integers(0, pop.shape[0], size=max(1, int(k)))
    return int(idx[np.argmin(lengths[idx])])


# --------------------------------------------------------------------------- #
# Конфигурация
# --------------------------------------------------------------------------- #
@dataclass
class GAConfig:
    """Гиперпараметры генетического алгоритма.

    :ivar pop_size: размер популяции; ``None`` — эвристика ``2.4 · n``;
    :ivar generations: предел числа поколений (страховка от вечного цикла);
    :ivar tournament_k: размер турнира при селекции;
    :ivar cx_prob: вероятность кроссовера (иначе — копия первого родителя);
    :ivar mut_prob: вероятность инверсионной мутации потомка;
    :ivar elitism: число элитных особей, переходящих без изменений;
    :ivar time_budget_sec: жёсткий лимит времени (главный ограничитель);
    :ivar seed: зерно ГПСЧ;
    :ivar use_local_search: включает меметический режим (GA_LS);
    :ivar ls_top: сколько лучших потомков поколения усиливать локальным поиском;
    :ivar nn_seed_frac: доля популяции, инициализируемая жадным алгоритмом.
    """

    pop_size: int | None = None
    generations: int = 4000
    tournament_k: int = 3
    cx_prob: float = 0.95
    mut_prob: float = 0.30
    elitism: int = 2
    time_budget_sec: float | None = None
    seed: int = 42
    use_local_search: bool = False
    ls_top: int = 1
    nn_seed_frac: float = 0.25


# --------------------------------------------------------------------------- #
# Инициализация популяции
# --------------------------------------------------------------------------- #
def init_population(n: int, pop_size: int, dist: np.ndarray,
                    rng: np.random.Generator, nn_frac: float = 0.25) -> np.ndarray:
    """Смешанная начальная популяция: жадные туры + случайные перестановки.

    Жадные туры строятся «ближайший сосед» с разных стартовых городов.
    Такая инициализация не является локальным поиском (нет улучшения
    окрестности), поэтому лига чистых метаэвристик остаётся корректной:
    это лишь разумная точка старта, доступная любому методу.
    """
    pop = np.empty((pop_size, n), dtype=np.int32)
    n_nn = int(round(nn_frac * pop_size))

    for i in range(pop_size):
        if i < n_nn:
            start = int(rng.integers(0, n))
            route = _nearest_neighbor_from(dist, start)
            pop[i] = route.astype(np.int32)
        else:
            pop[i] = rng.permutation(n).astype(np.int32)
    return pop


def _nearest_neighbor_from(dist: np.ndarray, start: int) -> np.ndarray:
    """Жадный маршрут «ближайший сосед» с заданного старта (без numpy-магии).

    Своя реализация на месте, чтобы не строить всю матрицу вызовов
    ``nearest_neighbor`` из курсовой для каждого старта — нужен только
    сам маршрут, без замеров.
    """
    n = int(dist.shape[0])
    unvisited = np.ones(n, dtype=bool)
    route = np.empty(n, dtype=np.int64)
    cur = int(start)
    for step in range(n):
        route[step] = cur
        unvisited[cur] = False
        if step == n - 1:
            break
        row = np.where(unvisited, dist[cur], np.inf)
        cur = int(np.argmin(row))
    return route


# --------------------------------------------------------------------------- #
# Основной цикл
# --------------------------------------------------------------------------- #
def solve_ga(dist: np.ndarray, cfg: GAConfig | None = None,
             init_route: np.ndarray | None = None) -> RunResult:
    """Решает TSP генетическим алгоритмом.

    :param dist: матрица расстояний (n, n);
    :param cfg: гиперпараметры; ``cfg.use_local_search = True`` превращает
        метод в меметический GA_LS;
    :param init_route: необязательный начальный маршрут, добавляемый
        в популяцию (используется для единообразия старта с MMAS).
    :return: :class:`RunResult` с валидированным маршрутом и anytime-кривой.
    """
    cfg = cfg or GAConfig()
    dist = np.asarray(dist, dtype=np.float64)
    n = int(dist.shape[0])
    pop_size = int(cfg.pop_size) if cfg.pop_size else estimate_pop_size(n)

    # Элита не может занимать всю популяцию — иначе нет размножения.
    elitism = int(max(0, min(cfg.elitism, pop_size - 1)))

    rng = np.random.default_rng(cfg.seed)
    method = "GA_LS" if cfg.use_local_search else "GA"

    t0 = time.perf_counter()
    recorder = AnytimeRecorder(t0, min_dt=0.0)

    # --- популяция ------------------------------------------------------ #
    pop = PopulationMatrix(n, pop_size,
                           fill=init_population(n, pop_size, dist, rng, cfg.nn_seed_frac))
    if init_route is not None:
        pop.set_row(0, np.asarray(init_route, dtype=np.int64))

    lengths = pop.row_lengths(dist)
    best_idx = int(np.argmin(lengths))
    best_route = pop.row(best_idx)
    best_length = float(lengths[best_idx])

    # Если стартовый маршрут уже лучше всех случайных — фиксируем как рекорд.
    if init_route is not None:
        cand = float(route_length(np.asarray(init_route, dtype=np.int64), dist))
        if cand < best_length:
            best_route, best_length = np.asarray(init_route, dtype=np.int64).copy(), cand
    recorder.update(best_length, force=True)

    generations_done = 0
    ls_calls = 0
    stagnation = 0

    # --- эволюция ------------------------------------------------------- #
    for gen in range(int(cfg.generations)):
        if check_time_budget(t0, cfg.time_budget_sec):
            break

        next_gen = np.empty_like(pop.chrom)
        order = np.argsort(lengths)
        next_gen[:elitism] = pop.chrom[order[:elitism]]

        for i in range(elitism, pop_size):
            p1 = pop.row(tournament_select(pop.chrom, lengths, rng, cfg.tournament_k))
            if rng.random() < cfg.cx_prob:
                p2 = pop.row(tournament_select(pop.chrom, lengths, rng, cfg.tournament_k))
                child = ordered_crossover(p1, p2, rng)
            else:
                child = p1.copy()
            child = inversion_mutation(child, rng, cfg.mut_prob)
            next_gen[i] = child.astype(np.int32)

        pop.chrom[:] = next_gen
        lengths = pop.row_lengths(dist)

        # --- меметическое усиление (только GA_LS) ----------------------- #
        if cfg.use_local_search:
            ls_order = np.argsort(lengths)
            improved = False
            for idx in ls_order[: max(1, int(cfg.ls_top))]:
                # Усиливаем только потомков, не элиту: элита уже локально
                # оптимальна с прошлого поколения, повторный поиск — трата времени.
                if int(idx) < elitism:
                    continue
                tour0 = pop.row(int(idx))
                ls_route, ls_len = local_search(tour0, dist)
                ls_calls += 1
                if ls_len < float(lengths[int(idx)]) - 1e-9:
                    pop.set_row(int(idx), ls_route)
                    lengths[int(idx)] = ls_len
                    improved = True
                if ls_len < best_length - 1e-9:
                    best_route, best_length = ls_route.copy(), float(ls_len)
                    stagnation = 0
                    recorder.update(best_length)
            del improved

        gen_best = int(np.argmin(lengths))
        if float(lengths[gen_best]) < best_length - 1e-9:
            best_route = pop.row(gen_best)
            best_length = float(lengths[gen_best])
            stagnation = 0
            recorder.update(best_length)
        else:
            stagnation += 1

        generations_done = gen + 1

        # Мягкий перезапуск при долгой стагнации: половину худших особей
        # заменяем случайными перестановками — иначе популяция вырождается
        # в клоны. Строки обязаны быть перестановками 0..n-1, иначе
        # ordered_crossover породит некорректного потомка.
        if stagnation >= 400 and not cfg.use_local_search:
            worst = np.argsort(lengths)[pop_size // 2:]
            for w in worst:
                pop.chrom[w] = rng.permutation(n).astype(np.int32)
            lengths = pop.row_lengths(dist)
            stagnation = 0

    # --- финальная зачистка --------------------------------------------- #
    # Для меметического варианта лучший маршрут доводим до локального
    # оптимума: иначе GA_LS может проиграть MMAS_2OPT просто потому,
    # что последний всегда возвращает локально оптимальный тур.
    if cfg.use_local_search:
        polished, pol_len = local_search(best_route, dist)
        ls_calls += 1
        if pol_len < best_length - 1e-9:
            best_route, best_length = polished, float(pol_len)

    elapsed = time.perf_counter() - t0
    recorder.update(best_length, force=True)

    return RunResult(
        method=method,
        best_route=np.asarray(best_route, dtype=np.int64),
        best_length=float(best_length),
        history=recorder.close(),
        elapsed=elapsed,
        seed=int(cfg.seed),
        meta={
            "pop_size": pop_size,
            "generations": int(generations_done),
            "tournament_k": int(cfg.tournament_k),
            "cx_prob": float(cfg.cx_prob),
            "mut_prob": float(cfg.mut_prob),
            "elitism": int(elitism),
            "use_local_search": bool(cfg.use_local_search),
            "ls_calls": int(ls_calls),
            "time_budget_sec": cfg.time_budget_sec,
        },
    ).finalize(dist)


def solve_ga_ls(dist: np.ndarray, cfg: GAConfig | None = None,
                init_route: np.ndarray | None = None) -> RunResult:
    """Меметический гибрид GA_LS: GA + локальный поиск 2-opt/Or-opt."""
    cfg = cfg or GAConfig(use_local_search=True)
    cfg.use_local_search = True
    return solve_ga(dist, cfg, init_route=init_route)


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    from src.parser import load_instance

    for name in ("berlin52", "kroA100"):
        inst, d = load_instance(name)
        for budget in (1.0, 2.0):
            r = solve_ga_ls(d, GAConfig(seed=42, time_budget_sec=budget))
            print(f"{name:9s} GA_LS t={r.elapsed:.2f}s L={r.best_length:9.1f} "
                  f"dev={100*(r.best_length/inst.optimum-1):5.2f}% "
                  f"gens={r.meta['generations']} ls={r.meta['ls_calls']}")
