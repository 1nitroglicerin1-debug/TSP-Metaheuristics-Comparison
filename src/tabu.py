"""Табу-поиск (Tabu Search) над окрестностью 2-opt для задачи TSP.

Схема Гловера (1989, 1990) в адаптации для TSP:

* **окрестность** — все ходы 2-opt: замена рёбер (``a, b``) и (``c, d``)
  на (``a, c``) и (``b, d``), то есть разворот сегмента ``[a+1, c]``.
  Окрестность полная (``O(n²)`` ходов), а не случайная выборка: именно
  систематический просмотр отличает табу-поиск от имитации отжига;
* **матрица запретов** — :class:`TabuMatrix` размера ``n × n``, где
  ``tabu[i, j]`` хранит номер итерации, до которой ход, затрагивающий
  ребро или вершины ``(i, j)``, запрещён. Запрет накладывается **на
  обратный ход** (вернуть только что удалённое ребро), иначе алгоритм
  ходит по кругу;
* **критерий аспирации** — если табуированный ход даёт маршрут лучше
  глобального рекорда, запрет снимается. Без аспирации запрет может
  заблокировать единственный путь к оптимуму;
* **best-improvement** — из всей окрестности выбирается лучший
  разрешённый ход, даже если он ухудшает текущее решение. Это ключевое
  отличие от локального поиска: табу-поиск умеет временно ухудшаться,
  чтобы выйти из локального оптимума.

Сложность одной итерации — ``O(n²)`` на построение матрицы дельт плюс
``O(n²)`` на выбор лучшего хода. Для ``n = 100`` это 10 000 кандидатов
за итерацию, что полностью векторизуется NumPy.

Тенур (срок запрета) задаётся как доля от ``n``: ``tenure = round(0.10 · n)``
с добавлением случайного разброса ±50%. Классическая рекомендация
для TSP — 0.1..0.2 от числа городов; случайный разброс предотвращает
циклическое повторение одной и той же последовательности ходов.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.common import AnytimeRecorder, RunResult, check_time_budget
from src.meta_structures import TabuMatrix
from src.parser import route_length


@dataclass
class TabuConfig:
    """Гиперпараметры табу-поиска.

    :ivar tenure_frac: доля от n, задающая базовый срок запрета;
    :ivar tenure_jitter: относительный разброс срока запрета (0.5 = ±50%);
    :ivar max_iter: предел итераций (страховка от вечного цикла);
    :ivar time_budget_sec: жёсткий лимит времени;
    :ivar seed: зерно ГПСЧ (для разброса тенура);
    :ivar init_route: стартовый маршрут; ``None`` — жадный тур.
    """

    tenure_frac: float = 0.10
    tenure_jitter: float = 0.5
    max_iter: int = 100000
    time_budget_sec: float | None = None
    seed: int = 42
    # Порог стагнации до возмущения. Подобран экспериментально на berlin52:
    # слишком ранние kicks (80) не дают табу-списку доработать окрестность,
    # слишком поздние (200) застревают в глубокой яме — 120 даёт лучший компромисс.
    restart_after: int = 120


def _kick(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Возмущение double-bridge (4-opt kick) для выхода из локальной ямы.

    Маршрут разрезается в трёх случайных точках на четыре сегмента
    ``A B C D`` и склеивается как ``A C B D``. Такое изменение не может быть
    отменено одним ходом 2-opt, поэтому окрестность гарантированно другая.
    Результат — всегда перестановка: сегменты лишь переставляются.
    """
    n = int(route.size)
    if n < 8:
        return route.copy()
    cuts = np.sort(rng.choice(np.arange(1, n), size=3, replace=False))
    a, b, c = int(cuts[0]), int(cuts[1]), int(cuts[2])
    return np.concatenate((route[:a], route[b:c], route[a:b], route[c:]))


def _delta_matrix_2opt(route: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Матрица приращений длин для всех ходов 2-opt.

    Ход определяется парой (i, j), ``i < j``, и разворачивает сегмент
    ``route[i+1 .. j]``. Удаляются рёбра ``(r[i], r[i+1])`` и ``(r[j], r[j+1])``,
    добавляются ``(r[i], r[j])`` и ``(r[i+1], r[j+1])``.

    :return: тройка ``(delta, I, J)`` — матрицы приращений (n × n)
        и индексов ходов. Недопустимые ходы (``i >= j``) помечены ``inf``.
    """
    n = route.size
    nxt = np.roll(route, -1)

    # Матрица пар: A[i, j] = r[i], B[i, j] = r[j] и т. д.
    ra = route[:, None]                 # удаляемая вершина слева
    rb = nxt[:, None]                   # сосед справа
    rc = route[None, :]                 # удаляемая вершина справа
    rd = nxt[None, :]                   # её сосед

    delta = (dist[ra, rc] + dist[rb, rd]) - (dist[ra, rb] + dist[rc, rd])

    idx = np.arange(n)
    invalid = idx[:, None] >= idx[None, :]         # i >= j недопустимо
    delta = np.where(invalid, np.inf, delta)
    return delta, idx[:, None], idx[None, :]


def _kick(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Возмущение double-bridge (4-opt): выбивает решение из локальной ямы.

    Маршрут разрезается в трёх случайных точках на четыре блока
    ``A | B | C | D`` и пересобирается в порядке ``A | C | B | D``.
    Это частный случай 4-opt, который нельзя отменить одним ходом 2-opt,
    поэтому табу-поиск получает действительно новую точку старта.
    """
    n = route.size
    if n < 8:
        return route.copy()
    cuts = np.sort(rng.choice(np.arange(2, n - 1), size=3, replace=False))
    a, b, c = int(cuts[0]), int(cuts[1]), int(cuts[2])
    return np.concatenate((route[:a], route[b:c], route[a:b], route[c:]))


def solve_tabu(dist: np.ndarray, cfg: TabuConfig | None = None,
               init_route: np.ndarray | None = None) -> RunResult:
    """Решает TSP табу-поиском над окрестностью 2-opt.

    :param dist: матрица расстояний (n, n);
    :param cfg: гиперпараметры;
    :param init_route: стартовый маршрут; по умолчанию жадный тур
        «ближайший сосед» (стандартная практика для TS).
    :return: :class:`RunResult` с валидированным маршрутом.
    """
    from src.baselines import nearest_neighbor

    cfg = cfg or TabuConfig()
    dist = np.asarray(dist, dtype=np.float64)
    n = int(dist.shape[0])
    rng = np.random.default_rng(cfg.seed)

    t0 = time.perf_counter()
    recorder = AnytimeRecorder(t0, min_dt=0.0)

    # --- начальное решение ---------------------------------------------- #
    # Практика: стартовый город выбирается по зерну ГПСЧ. Детерминированный
    # nearest_neighbor(dist) всегда идёт из города 0, из-за чего все пять
    # запусков с разными seeds давали один и тот же результат и std = 0.
    if init_route is None:
        cur_route, cur_len = nearest_neighbor(dist, start=int(rng.integers(0, n)))
    else:
        cur_route = np.asarray(init_route, dtype=np.int64).copy()
        cur_len = route_length(cur_route, dist)

    best_route = cur_route.copy()
    best_length = float(cur_len)
    recorder.update(best_length, force=True)

    tabu = TabuMatrix(n)
    tenure_base = max(3, int(round(cfg.tenure_frac * n)))

    iterations_done = 0
    aspirated = 0
    accepted_moves = 0
    stagnation = 0
    restarts = 0

    idx_rows = np.arange(n)[:, None]
    idx_cols = np.arange(n)[None, :]
    valid_mask = idx_rows < idx_cols

    for it in range(int(cfg.max_iter)):
        if check_time_budget(t0, cfg.time_budget_sec):
            break

        delta, _, _ = _delta_matrix_2opt(cur_route, dist)

        # Запрет: ход (i, j) затрагивает вершины cur_route[i] и cur_route[j].
        # Матрица запретов индексируется городами, не позициями, поэтому
        # переносим её значения на матрицу позиций через текущий маршрут.
        left_city = cur_route[:, None]
        right_city = cur_route[None, :]
        tabu_until = tabu.tabu_until[left_city, right_city]
        is_tabu = tabu_until > it

        # Критерий аспирации: ход снимает запрет, если бьёт глобальный рекорд.
        aspiration = (cur_len + delta) < best_length - 1e-9
        allowed = (valid_mask & (~is_tabu)) | (valid_mask & aspiration)

        masked = np.where(allowed, delta, np.inf)
        flat = int(np.argmin(masked))
        best_delta = float(masked.flat[flat])

        if not np.isfinite(best_delta):
            # Вся окрестность запрещена — принудительно чистим матрицу запретов.
            tabu.clear()
            continue

        i, j = divmod(flat, n)
        was_tabu = bool(is_tabu[i, j])
        if was_tabu and aspiration[i, j]:
            aspirated += 1

        # --- применяем ход: разворот сегмента [i+1 .. j] ----------------- #
        a_city = int(cur_route[i])
        b_city = int(cur_route[(i + 1) % n])
        cur_route[i + 1: j + 1] = cur_route[i + 1: j + 1][::-1]
        cur_len += best_delta
        accepted_moves += 1

        # Запрет на обратный ход: вернуть удалённые рёбра (a, b).
        tenure = int(tenure_base * (1.0 + cfg.tenure_jitter * (rng.random() - 0.5) * 2.0))
        tenure = max(2, tenure)
        tabu.forbid(a_city, b_city, it, tenure)

        iterations_done = it + 1

        if cur_len < best_length - 1e-9:
            best_route = cur_route.copy()
            best_length = float(cur_len)
            stagnation = 0
            recorder.update(best_length)
        else:
            stagnation += 1

        # --- диверсификация при стагнации ---------------------------------- #
        # Классический приём Гловера: если долго нет улучшения, табу-поиск
        # «застревает» в локальном оптимуме и продолжает перебирать его же
        # окрестность. Возмущение double-bridge выбивает решение из ямы,
        # а сброс запретов не даёт матрице блокировать весь путь назад.
        if stagnation >= cfg.restart_after:
            cur_route = _kick(cur_route, rng)
            cur_len = route_length(cur_route, dist)
            tabu.clear()
            stagnation = 0
            restarts += 1

    elapsed = time.perf_counter() - t0
    recorder.update(best_length, force=True)

    return RunResult(
        method="TABU",
        best_route=np.asarray(best_route, dtype=np.int64),
        best_length=float(best_length),
        history=recorder.close(),
        elapsed=elapsed,
        seed=int(cfg.seed),
        meta={
            "iterations": int(iterations_done),
            "tenure_base": int(tenure_base),
            "accepted_moves": int(accepted_moves),
            "aspiration_uses": int(aspirated),
            "restarts": int(restarts),
            "restart_after": int(cfg.restart_after),
            "time_budget_sec": cfg.time_budget_sec,
        },
    ).finalize(dist)


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    from src.parser import load_instance

    for name in ("berlin52", "kroA100"):
        inst, d = load_instance(name)
        r = solve_tabu(d, TabuConfig(seed=42, time_budget_sec=2.0))
        print(f"{name:9s} TABU t={r.elapsed:.2f}s L={r.best_length:9.1f} "
              f"dev={100*(r.best_length/inst.optimum-1):5.2f}% "
              f"it={r.meta['iterations']} asp={r.meta['aspiration_uses']}")
