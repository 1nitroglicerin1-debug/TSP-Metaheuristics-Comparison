"""Парсер формата TSPLIB (EDGE_WEIGHT_TYPE: EUC_2D) и построение матрицы расстояний.

Стандарт TSPLIB для EUC_2D требует округления по правилу nint:
    d(i, j) = floor( sqrt((x_i - x_j)^2 + (y_i - y_j)^2) + 0.5 )

Именно такая дискретизация (а не torch-подобное `round`) позволяет сравнивать
полученные длины маршрутов с эталонными оптимумами TSPLIB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Эталонные оптимальные значения для используемых экземпляров TSPLIB.
KNOWN_OPTIMA: dict[str, int] = {
    "eil51": 426,
    "berlin52": 7542,
    "eil76": 538,
    "kroA100": 21282,
}

SUPPORTED_EDGE_WEIGHTS = {"EUC_2D"}


class TSPLIBError(ValueError):
    """Ошибка чтения/валидации файла TSPLIB."""


class TSPInstance:
    """Разобранный экземпляр задачи коммивояжёра."""

    def __init__(
        self,
        name: str,
        coords: np.ndarray,
        comment: str = "",
        edge_weight_type: str = "EUC_2D",
        source: Path | None = None,
    ) -> None:
        self.name = name
        self.coords = np.ascontiguousarray(coords, dtype=np.float64)
        self.comment = comment
        self.edge_weight_type = edge_weight_type
        self.source = source
        self.dimension = int(self.coords.shape[0])
        self.optimum = KNOWN_OPTIMA.get(name)

    # ------------------------------------------------------------------ #
    @property
    def n(self) -> int:
        return self.dimension

    def distance_matrix(self) -> np.ndarray:
        """Матрица евклидовых расстояний с округлением nint (float64, n x n)."""
        return build_distance_matrix(self.coords)

    def __repr__(self) -> str:  # pragma: no cover - служебное
        return f"TSPInstance(name={self.name!r}, n={self.n}, optimum={self.optimum})"


def build_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Полная матрица расстояний n x n по правилу TSPLIB nint.

    Векторизованная реализация: O(n^2) памяти, O(n^2) операций.
    Диагональ строго нулевая, матрица симметрична.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise TSPLIBError(f"Ожидался массив координат формы (n, 2), получено {coords.shape}")

    dx = coords[:, 0][:, None] - coords[:, 0][None, :]
    dy = coords[:, 1][:, None] - coords[:, 1][None, :]
    dist = np.sqrt(dx * dx + dy * dy)
    # nint: floor(x + 0.5) — округление полувверх, как в TSPLIB.
    dist = np.floor(dist + 0.5)
    np.fill_diagonal(dist, 0.0)
    # Симметризация: устраняет накопленную разницу при разных знаках разности.
    dist = np.maximum(dist, dist.T)
    return np.ascontiguousarray(dist, dtype=np.float64)


def parse_tsplib(path: str | Path) -> TSPInstance:
    """Читает файл TSPLIB и валидирует структуру и количество вершин."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл TSPLIB не найден: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines()]

    name: str | None = None
    comment = ""
    dimension: int | None = None
    edge_weight_type: str | None = None
    coords: list[tuple[float, float]] = []

    in_coords = False
    for line in lines:
        if not line:
            continue
        if line == "EOF":
            break

        if not in_coords:
            key, sep, value = line.partition(":")
            if sep:
                key = key.strip().upper()
                value = value.strip()
                if key == "NAME":
                    name = value
                elif key == "COMMENT":
                    comment = value
                elif key == "DIMENSION":
                    try:
                        dimension = int(value)
                    except ValueError as exc:
                        raise TSPLIBError(f"Некорректный DIMENSION: {value!r}") from exc
                elif key == "EDGE_WEIGHT_TYPE":
                    edge_weight_type = value.upper()
                continue

            upper = line.upper()
            if upper.startswith("NODE_COORD_SECTION"):
                in_coords = True
                continue
            if upper in {"DISPLAY_DATA_SECTION"}:
                raise TSPLIBError(f"{path.name}: секция {upper} не поддерживается")
            # Прочие ключевые строки без двоеточия игнорируем.
            continue

        # Внутри NODE_COORD_SECTION: "id x y"
        parts = line.split()
        if len(parts) < 3:
            if line.upper() in {"EOF", "DISPLAY_DATA_SECTION"}:
                break
            raise TSPLIBError(f"{path.name}: некорректная строка координат: {line!r}")
        try:
            coords.append((float(parts[1]), float(parts[2])))
        except ValueError as exc:
            raise TSPLIBError(f"{path.name}: не удалось разобрать числа в строке {line!r}") from exc

    if name is None:
        name = path.stem
    if dimension is None:
        raise TSPLIBError(f"{path.name}: отсутствует обязательное поле DIMENSION")
    if edge_weight_type is None:
        raise TSPLIBError(f"{path.name}: отсутствует обязательное поле EDGE_WEIGHT_TYPE")
    if edge_weight_type not in SUPPORTED_EDGE_WEIGHTS:
        raise TSPLIBError(
            f"{path.name}: EDGE_WEIGHT_TYPE={edge_weight_type} не поддерживается "
            f"(допустимо: {sorted(SUPPORTED_EDGE_WEIGHTS)})"
        )
    if not coords:
        raise TSPLIBError(f"{path.name}: секция NODE_COORD_SECTION пуста")

    # ВАЛИДАЦИЯ КОЛИЧЕСТВА ВЕРШИН
    if len(coords) != dimension:
        raise TSPLIBError(
            f"{path.name}: ожидалось {dimension} вершин по DIMENSION, "
            f"фактически прочитано {len(coords)}"
        )

    arr = np.asarray(coords, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise TSPLIBError(f"{path.name}: координаты содержат NaN/Inf")
    if len(np.unique(arr, axis=0)) != dimension:
        raise TSPLIBError(f"{path.name}: обнаружены совпадающие координаты вершин")

    return TSPInstance(
        name=name,
        coords=arr,
        comment=comment,
        edge_weight_type=edge_weight_type,
        source=path,
    )


def route_length(route, dist: np.ndarray) -> float:
    """Длина замкнутого маршрута (список/массив индексов вершин)."""
    route = np.asarray(route, dtype=np.int64)
    n = route.size
    if n < 2:
        return 0.0
    nxt = np.roll(route, -1)
    return float(dist[route, nxt].sum())


def validate_tour(route, n: int) -> None:
    """Проверяет, что маршрут является перестановкой вершин 0..n-1."""
    route = np.asarray(route, dtype=np.int64)
    if route.size != n:
        raise ValueError(f"Длина маршрута {route.size} != числа вершин {n}")
    if np.sort(route).tolist() != list(range(n)):
        raise ValueError("Маршрут не является перестановкой вершин 0..n-1")


def load_instance(name: str, data_dir: str | Path = "data") -> tuple[TSPInstance, np.ndarray]:
    """Загружает экземпляр по имени (например, 'berlin52') и строит матрицу."""
    path = Path(data_dir) / f"{name}.tsp"
    inst = parse_tsplib(path)
    dist = inst.distance_matrix()
    return inst, dist


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    for nm in ("eil51", "berlin52", "eil76", "kroA100"):
        inst, dist = load_instance(nm)
        print(f"{inst.name:10s} n={inst.n:4d} optimum={inst.optimum} "
              f"dist.min()={dist[dist > 0].min():.0f} dist.max()={dist.max():.0f} "
              f"bytes={dist.nbytes}")
