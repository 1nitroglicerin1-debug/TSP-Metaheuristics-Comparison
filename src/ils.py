"""Итеративный локальный поиск (Iterated Local Search, ILS) для TSP.

ILS — «метаэвристика над локальным поиском»: вместо усложнения самого
поиска она организует повторный запуск одного и того же спуска из разных
точек, полученных возмущением лучшего найденного тура.

Каноническая схема (Лау и Тойя, 2003):

1. построить начальное решение и довести его локальным поиском;
2. **возмущение** — «double-bridge» ход (4-opt kick): маршрут разрывается
   в трёх местах и три сегмента сшиваются в другом порядке;
3. локальный поиск из возмущённой точки;
4. **критерий принятия** — новое решение становится текущим, если оно
   лучше текущего (accept-if-better). Иногда применяют «допуск» —
   принятие с ухудшением до 2%, но на TSP accept-if-better устойчивее;
5. повтор с шага 2.

Почему именно **double-bridge**, а не случайный разворот сегмента:
разворот слишком часто отменяется тем же локальным поиском, и ILS
застревает. Double-bridge — минимальное возмущение, которое **нельзя
отменить одним ходом 2-opt или Or-opt**, поэтому оно гарантированно
выбрасывает поиск из текущей воронки притяжения, разрушая ровно 4 ребра.
Метод известен как основа рекордных решений итеративного оптимума
для евклидовых TSP (например, в гибриде с 3-opt — алгоритм LKH).

Ключевое методическое свойство: ILS использует **тот же** ``local_search``
(2-opt + Or-opt) из :mod:`src.aco`, что и MMAS_2OPT. Поэтому разница в
результатах объясняется исключительно стратегией исследования
пространства (возмущение + принятие), а не силой локального поиска.

Память: :class:`SolutionState` хранит только текущий и лучший маршруты
(``2 · n`` значений int64) — итоговая сложность ``O(n)`` против ``O(n²)``
у методов с матрицами феромонов или запретов.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.aco import local_search
from src.common import AnytimeRecorder, RunResult, check_time_budget
from src.meta_structures import SolutionState
from src.parser import route_length


@dataclass
class ILSConfig:
    """Гиперпараметры итеративного локального поиска.

    :ivar max_iter: предел числа итераций (страховка от вечного цикла);
    :ivar time_budget_sec: жёсткий лимит времени;
    :ivar seed: зерно ГПСЧ для возмущений;
    :ivar accept_worse_frac: допуск на ухудшение при принятии
        (0 — только улучшения, 0.02 — «допуск» 2%);
    :ivar use_or_opt: включать ли Or-opt в локальный поиск.
    """

    max_iter: int = 100000
    time_budget_sec: float | None = None
    seed: int = 42
    accept_worse_frac: float = 0.0
    use_or_opt: bool = True


def double_bridge_kick(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Возмущение double-bridge (4-opt kick).

    Маршрут разрезается в трёх точках ``a < b < c`` на четыре сегмента
    ``A, B, C, D`` (учитывая цикличность). Новый маршрут склеивается как
    ``A + C + B + D``: два средних сегмента меняются местами. Разрушаются
    ровно четыре ребра, и полученный тур **не достижим** одним ходом 2-opt.

    Точки разреза выбираются с минимальным отступом друг от друга, чтобы
    не получить вырожденный сегмент длиной 0 или 1.
    """
    n = route.size
    if n < 8:
        # Для крошечных задач double-bridge вырождается — просто перемешиваем.
        return rng.permutation(route)

    # Три различные точки разреза с зазором >= 2.
    cuts = np.sort(rng.choice(np.arange(2, n - 1), size=3, replace=False))
    a, b, c = int(cuts[0]), int(cuts[1]), int(cuts[2])
    if b - a < 2 or c - b < 2 or (n - c) + a < 2:
        # Неудачный разрез — повторяем один раз, затем возвращаем копию.
        cuts = np.sort(rng.choice(np.arange(2, n - 1), size=3, replace=False))
        a, b, c = int(cuts[0]), int(cuts[1]), int(cuts[2])

    seg_a = route[:a]
    seg_b = route[a:b]
    seg_c = route[b:c]
    seg_d = route[c:]
    return np.concatenate((seg_a, seg_c, seg_b, seg_d))


def solve_ils(dist: np.ndarray, cfg: ILSConfig | None = None,
              init_route: np.ndarray | None = None) -> RunResult:
    """Решает TSP итеративным локальным поиском с double-bridge возмущением.

    :param dist: матрица расстояний (n, n);
    :param cfg: гиперпараметры;
    :param init_route: стартовый маршрут; по умолчанию жадный тур,
        который сразу доводится локальным поиском до локального оптимума.
    :return: :class:`RunResult` с валидированным маршрутом.
    """
    from src.baselines import nearest_neighbor

    cfg = cfg or ILSConfig()
    dist = np.asarray(dist, dtype=np.float64)
    n = int(dist.shape[0])
    rng = np.random.default_rng(cfg.seed)

    t0 = time.perf_counter()
    recorder = AnytimeRecorder(t0, min_dt=0.0)

    # Практика: стартовый город жаден, но выбирается по зерну ГПСЧ — иначе
    # все запуски с разными seeds стартовали из города 0 и давали один тур.
    if init_route is None:
        start_route, _ = nearest_neighbor(dist, start=int(rng.integers(0, n)))
    else:
        start_route = np.asarray(init_route, dtype=np.int64).copy()

    cur_route, cur_len = local_search(start_route, dist, use_or_opt=cfg.use_or_opt)
    ls_calls = 1

    state = SolutionState(n)
    state.init_from(cur_route)

    best_length = float(cur_len)
    recorder.update(best_length, force=True)

    iterations_done = 0
    accepted = 0
    kicked = 0

    # --- шаги 2-5: цикл возмущение → поиск → принятие -------------------- #
    for it in range(int(cfg.max_iter)):
        if check_time_budget(t0, cfg.time_budget_sec):
            break

        kicked += 1
        kicked_route = double_bridge_kick(state.current, rng)
        cand_route, cand_len = local_search(kicked_route, dist, use_or_opt=cfg.use_or_opt)
        ls_calls += 1

        # Критерий принятия: лучше текущего (или в пределах допуска).
        threshold = cur_len * (1.0 + cfg.accept_worse_frac)
        if cand_len < threshold - 1e-9:
            state.assign_current(cand_route)
            cur_len = float(cand_len)
            accepted += 1

        if cand_len < best_length - 1e-9:
            state.assign_best(cand_route)
            best_length = float(cand_len)
            recorder.update(best_length)
            recorder.update(best_length)

        iterations_done = it + 1

    elapsed = time.perf_counter() - t0
    recorder.update(best_length, force=True)

    return RunResult(
        method="ILS",
        best_route=state.best.copy(),
        best_length=float(best_length),
        history=recorder.close(),
        elapsed=elapsed,
        seed=int(cfg.seed),
        meta={
            "iterations": int(iterations_done),
            "kicks": int(kicked),
            "accepted": int(accepted),
            "ls_calls": int(ls_calls),
            "accept_worse_frac": float(cfg.accept_worse_frac),
            "time_budget_sec": cfg.time_budget_sec,
        },
    ).finalize(dist)


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    from src.parser import load_instance

    for name in ("berlin52", "kroA100"):
        inst, d = load_instance(name)
        r = solve_ils(d, ILSConfig(seed=42, time_budget_sec=1.5))
        print(f"{name:9s} ILS  t={r.elapsed:.2f}s L={r.best_length:9.1f} "
              f"dev={100*(r.best_length/inst.optimum-1):5.2f}% "
              f"it={r.meta['iterations']} acc={r.meta['accepted']}")
