"""Построение графиков результатов (matplotlib, 300 DPI, академический стиль).

Все подписи на русском, шрифт — DejaVu Sans (идёт в комплекте с matplotlib
и содержит кириллицу, поэтому внешние шрифты не нужны).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # без интерактивного бэкенда: только сохранение в файлы

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Академический вид: белый фон, тонкая сетка, без маркеров-украшений.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
})

COLORS = {
    "MMAS": "#4C72B0", "GA": "#DD8452", "TABU": "#55A868", "SA": "#C44E52",
    "MMAS_2OPT": "#6A3D9A", "GA_LS": "#937860", "ILS": "#17A398",
}
STYLES = {"MMAS": "-", "GA": "-", "TABU": "-", "SA": "-",
          "MMAS_2OPT": "-", "GA_LS": "-", "ILS": "-"}
LEAGUE1 = ("MMAS", "GA", "TABU", "SA")
LEAGUE2 = ("MMAS_2OPT", "GA_LS", "ILS")
LABELS = {
    "MMAS": "MMAS", "GA": "GA", "TABU": "Tabu Search", "SA": "SA",
    "MMAS_2OPT": "MMAS_2OPT", "GA_LS": "GA_LS", "ILS": "ILS",
}
DATASET_TITLES = {
    "eil51": "eil51\nn=51, опт. 426",
    "berlin52": "berlin52\nn=52, опт. 7542",
    "eil76": "eil76\nn=76, опт. 538",
    "kroA100": "kroA100\nn=100, опт. 21282",
}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Лига 1: сгруппированные столбцы отклонений
# --------------------------------------------------------------------------- #
def plot_league1(league_data: dict, out_dir: Path) -> Path:
    datasets = list(league_data["datasets"].keys())
    x = np.arange(len(datasets), dtype=float)
    width = 0.8 / len(LEAGUE1)

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, key in enumerate(LEAGUE1):
        vals = [league_data["datasets"][d]["algorithms"][key]["mean_deviation_pct"]
                for d in datasets]
        errs = []
        for d in datasets:
            s = league_data["datasets"][d]["algorithms"][key]
            # Ошибка пересчитывается из std в процентах оптимума.
            opt = league_data["datasets"][d]["optimum"]
            errs.append(100.0 * s["std"] / opt)
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width, yerr=errs, capsize=3,
               label=LABELS[key], color=COLORS[key],
               edgecolor="#222222", linewidth=0.6,
               error_kw={"elinewidth": 0.9, "ecolor": "#333333", "alpha": 0.85})
        for px, pv, pe in zip(pos, vals, errs):
            ax.annotate(f"{pv:.1f}", (px, pv + pe), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=7.5,
                        color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_TITLES.get(d, d) for d in datasets], fontsize=9.5)
    ax.set_ylabel("Среднее отклонение от оптимума, %")
    ax.set_title("Лига 1: чистые метаэвристики без усиления 2-opt + Or-opt\n"
                 "(5 зёрен, усы — стандартное отклонение)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    ax.set_ylim(0, max(1.0, ax.get_ylim()[1] * 1.15))
    return _save(fig, out_dir / "league1_comparison.png")


# --------------------------------------------------------------------------- #
# Лига 2: отклонение + время (две панели)
# --------------------------------------------------------------------------- #
def plot_league2(league_data: dict, out_dir: Path) -> Path:
    datasets = list(league_data["datasets"].keys())
    x = np.arange(len(datasets), dtype=float)
    width = 0.8 / len(LEAGUE2)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    fig.subplots_adjust(hspace=0.16)

    for i, key in enumerate(LEAGUE2):
        pos = x - 0.4 + width * (i + 0.5)
        devs = [league_data["datasets"][d]["algorithms"][key]["mean_deviation_pct"]
                for d in datasets]
        times = [league_data["datasets"][d]["algorithms"][key]["mean_time_sec"]
                 for d in datasets]

        ax1.bar(pos, devs, width, label=LABELS[key], color=COLORS[key],
                edgecolor="#222222", linewidth=0.6)
        ax2.bar(pos, times, width, label=LABELS[key], color=COLORS[key],
                edgecolor="#222222", linewidth=0.6)

        for px, pv in zip(pos, devs):
            ax1.annotate(f"{pv:.2f}", (px, pv), textcoords="offset points",
                         xytext=(0, 3), ha="center", fontsize=7.5, color="#222222")
    ax1.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               fontsize=9)

    ax2.set_ylabel("Среднее время работы, с")
    ax2.set_xlabel("Экземпляр TSPLIB")
    ax2.set_xticks(x)
    ax2.set_xticklabels([DATASET_TITLES.get(d, d) for d in datasets], fontsize=9.5)

    return _save(fig, out_dir / "league2_comparison.png")


# --------------------------------------------------------------------------- #
# Anytime-кривые
# --------------------------------------------------------------------------- #
def plot_anytime(anytime_data: dict, dataset: str, out_dir: Path) -> Path:
    ds = anytime_data["datasets"][dataset]
    opt = float(ds["optimum"])

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for key, algo in ds["algorithms"].items():
        curve = algo["curve"]
        t = np.asarray(curve["time"], dtype=float)
        m = np.asarray(curve["mean"], dtype=float)
        lo = np.asarray(curve["min"], dtype=float)
        ax.plot(t, m, label=f"{LABELS.get(key, key)} (итог {algo['mean_deviation_pct']:+.2f}%)",
                color=COLORS.get(key, "#555555"), linewidth=1.8)
        # Лучший прогон из пяти — тонкая линия, чтобы видеть разброс.
        ax.plot(t, lo, color=COLORS.get(key, "#555555"), linewidth=0.8,
                linestyle=":", alpha=0.65)

    ax.axhline(opt, color="#111111", linewidth=1.2, linestyle="--",
               label=f"оптимум = {opt:.0f}")
    ax.set_xlabel("Реальное время работы, с")
    ax.set_ylabel("Лучшая длина маршрута")
    ax.set_title(f"Anytime-сравнение при равном бюджете времени — {dataset}\n"
                 f"сплошная линия — среднее по 5 зёрнам, пунктир — лучший прогон")
    ax.legend(loc="upper right", fontsize=9)
    # Окно по вертикали: иначе слабые методы сжимают сильные в точку.
    # Верхняя граница считается по фактическим данным — жёсткий множитель
    # обрезал стартовые точки MMAS, которые далеко выше оптимума.
    y_hi = max(max(max(np.asarray(a["curve"]["mean"], dtype=float).max(),
                       np.asarray(a["curve"]["min"], dtype=float).max())
                   for a in ds["algorithms"].values()), opt)
    ax.set_ylim(opt * 0.98, y_hi * 1.08)
    return _save(fig, out_dir / f"anytime_{dataset}.png")


# --------------------------------------------------------------------------- #
# Масштабируемость памяти
# --------------------------------------------------------------------------- #
def plot_memory(memory_data: dict, out_dir: Path) -> Path:
    rows = memory_data["rows"]
    sizes = sorted(int(k) for k in rows)
    keys = ("MMAS", "GA", "TABU", "ILS")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6))

    # Левая панель: теоретический объём структур (без матрицы расстояний).
    for key in keys:
        th = [rows[str(n)]["structures"][key]["theoretical_bytes"] / 1024 for n in sizes]
        ax1.plot(sizes, th, marker="o", markersize=5, linewidth=1.8,
                 color=COLORS[key], label=f"{LABELS[key]} — {memory_data['complexity'][key]}")
    ax1.set_xlabel("Число городов n")
    ax1.set_ylabel("Теоретический объём, КБ")
    ax1.set_title("Теоретический объём вспомогательных структур\n(без матрицы расстояний)", fontsize=11)
    ax1.legend(fontsize=9)

    # Правая панель: фактический пик tracemalloc vs теория с матрицей расстояний.
    for key in keys:
        act = [rows[str(n)]["structures"][key]["actual_peak_bytes"] / 1024 for n in sizes]
        th_incl = [rows[str(n)]["structures"][key]["theoretical_incl_dist"] / 1024
                   for n in sizes]
        ax2.plot(sizes, act, marker="o", markersize=5, linewidth=1.8,
                 color=COLORS[key], label=f"{LABELS[key]} — факт (tracemalloc)")
        ax2.plot(sizes, th_incl, linewidth=1.0, linestyle="--", alpha=0.55,
                 color=COLORS[key])

    ax2.set_xlabel("Число городов n")
    ax2.set_ylabel("Память, КБ\n(пунктир — теория с матрицей n²·8)")
    ax2.set_title("Факт (tracemalloc) и теория с матрицей расстояний", fontsize=11)
    ax2.set_yscale("log")
    ax2.legend(fontsize=8, loc="upper left")

    fig.suptitle("Масштабируемость памяти: O(n) у ILS против O(n²) и O(P·n)",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out_dir / "memory_scaling.png")
    return _save(fig, out_dir / "memory_scaling.png")


# --------------------------------------------------------------------------- #
# Точка входа
# --------------------------------------------------------------------------- #
def build_all_figures(metrics: dict, out_dir: Path) -> list[Path]:
    """Строит все пять графиков и возвращает список путей."""
    out_dir = Path(out_dir)
    created: list[Path] = []

    created.append(plot_league1(metrics["experiment_a_leagues"], out_dir))
    created.append(plot_league2(metrics["experiment_a_leagues"], out_dir))

    anytime = metrics["experiment_b_anytime"]
    for dataset in ("berlin52", "kroA100"):
        if dataset in anytime["datasets"]:
            created.append(plot_anytime(anytime, dataset, out_dir))

    created.append(plot_memory(metrics["experiment_c_memory"], out_dir))
    return created


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    import json

    root = Path(__file__).resolve().parent.parent
    with open(root / "results" / "metrics.json", encoding="utf-8") as fh:
        data = json.load(fh)
    for p in build_all_figures(data, root / "results"):
        print("создан", p)
