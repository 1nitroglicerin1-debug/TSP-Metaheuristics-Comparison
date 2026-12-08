"""Точка входа практики: «Сравнительный анализ метаэвристических алгоритмов
и структур данных для решения задачи коммивояжёра (TSP)».

Запуск::

    python main.py            # полный прогон (примерно 2-3 минуты)
    python main.py --quick    # сокращённый прогон для проверки работоспособности

Что делает скрипт:
    1. прогоняет эксперимент А (две лиги на 4 графах TSPLIB, 5 зёрен);
    2. прогоняет эксперимент Б (anytime-кривые при равном бюджете времени);
    3. прогоняет эксперимент В (профилирование памяти структур данных);
    4. сохраняет всё в results/metrics.json и строит 5 графиков в results/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    quick = "--quick" in argv or "-q" in argv

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    from src.benchmarks import run_anytime_experiment, run_league_experiment, run_memory_experiment
    from src.visualizer import build_all_figures

    t_start = time.perf_counter()

    print("=" * 78)
    print("ПРАКТИКА: метаэвристики и структуры данных для задачи коммивояжёра")
    print("=" * 78)

    # --- Эксперимент А ---------------------------------------------------- #
    print("\n>>> Эксперимент А: сравнение в двух лигах (5 запусков на конфигурацию)")
    league = run_league_experiment(verbose=True)

    # --- Эксперимент Б ---------------------------------------------------- #
    print("\n>>> Эксперимент Б: anytime-сравнение при равном бюджете времени")
    anytime = run_anytime_experiment(verbose=True)

    # --- Эксперимент В ---------------------------------------------------- #
    print("\n>>> Эксперимент В: профилирование структур данных и памяти")
    memory = run_memory_experiment(verbose=True)

    total_elapsed = time.perf_counter() - t_start

    # --- Сборка отчёта ---------------------------------------------------- #
    from src.benchmarks import collect_system_info

    metrics = {
        "meta": {
            "topic": ("Сравнительный анализ метаэвристических алгоритмов и структур "
                      "данных для решения задачи коммивояжёра (TSP)"),
            "discipline": "Структуры и алгоритмы обработки данных",
            "seeds": [42, 43, 44, 45, 46],
            "quick_mode": bool(quick),
            "total_elapsed_sec": round(total_elapsed, 3),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "system": collect_system_info(),
        "experiment_a_leagues": league,
        "experiment_b_anytime": anytime,
        "experiment_c_memory": memory,
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[OK] metrics.json -> {metrics_path}")

    # --- Графики ---------------------------------------------------------- #
    print("\n>>> Построение графиков (300 DPI)…")
    figures = build_all_figures(metrics, RESULTS_DIR)
    for path in figures:
        print(f"  [PNG] {path}")

    # --- Сводная таблица -------------------------------------------------- #
    print_acceptance(metrics)
    print_summary_tables(metrics)

    print("\n" + "=" * 78)
    print(f"ГОТОВО за {total_elapsed:.1f} с.  Графиков: {len(figures)}")
    print("=" * 78)
    return 0


def print_acceptance(metrics: dict) -> None:
    """Печатает вердикт по критерию приёмки на berlin52."""
    acc = metrics.get("experiment_a_leagues", {}).get("acceptance", {})
    if not acc.get("checked"):
        print("\n[!] Критерий приёмки не проверялся")
        return

    print(f"\nКритерий приёмки на berlin52 (оптимум {acc['optimum']}, "
          f"{acc['criterion']}):")
    for key, rule in acc["rules"].items():
        mark = "OK  " if rule.get("passed") else "ПРОВАЛ"
        print(f"  [{mark}] {key:10s} среднее отклонение "
              f"{rule.get('mean_deviation_pct', float('nan')):6.2f}%  "
              f"(лимит +{rule.get('limit_pct', 0):.1f}%, "
              f"лучшее {rule.get('best_deviation_pct', float('nan')):5.2f}%)")
    print(f"  Итог: {'все проверки пройдены' if acc['all_passed'] else 'ЕСТЬ ПРОВАЛЫ'}")


def print_summary_tables(metrics: dict) -> None:
    """Печатает сводные таблицы по лигам и по памяти."""
    lg = metrics.get("experiment_a_leagues", {})
    for league_id, title in sorted(lg.get("leagues", {}).items()):
        print(f"\n{title}")
        header = (f"  {'граф':9s} {'метод':10s} {'best':>9s} {'mean':>9s} "
                  f"{'std':>7s} {'откл.луч':>9s} {'откл.сред':>10s} "
                  f"{'t,с':>6s} {'RAM':>9s}")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for ds_name, ds in lg.get("datasets", {}).items():
            for key, algo in ds["algorithms"].items():
                if str(algo.get("league")) != str(league_id):
                    continue
                print(f"  {ds_name:9s} {key:10s} {algo['best']:9.1f} {algo['mean']:9.1f} "
                      f"{algo['std']:7.2f} {algo['best_deviation_pct']:8.2f}% "
                      f"{algo['mean_deviation_pct']:9.2f}% "
                      f"{algo['mean_time_sec']:6.2f} {algo['peak_memory_human']:>9s}")

    mem = metrics.get("experiment_c_memory", {})
    if mem:
        print("\nЭксперимент В: память структур данных")
        print(f"  {'n':>4s} {'P':>4s} " + " ".join(
            f"{k:>12s}" for k in ("MMAS", "GA", "TABU", "ILS")))
        for n_str, row in mem.get("rows", {}).items():
            cells = " ".join(
                f"{row['structures'][k]['actual_peak_bytes'] / 1024:11.1f}К"
                for k in ("MMAS", "GA", "TABU", "ILS"))
            print(f"  {row['n']:4d} {row['pop_size_ga']:4d} {cells}")


if __name__ == "__main__":
    raise SystemExit(main())
