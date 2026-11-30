"""Carga de datasets MovieLens (ml-latest-small y ml-1m) para el pipeline de la Etapa 5.

Devuelve siempre los mismos esquemas (ratings y movies) sin importar el formato
original de los archivos, preservando el orden de filas del archivo de ratings.
"""

from pathlib import Path
import urllib.request
import zipfile

import pandas as pd

SUPPORTED_DATASETS = ("ml-latest-small", "ml-1m")

_REQUIRED_FILES = {
    "ml-latest-small": ("ratings.csv", "movies.csv"),
    "ml-1m": ("ratings.dat", "movies.dat"),
}

_URL = "https://files.grouplens.org/datasets/movielens/{name}.zip"


def _check_name(name: str) -> None:
    if name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Dataset no soportado: {name!r}. Opciones: {SUPPORTED_DATASETS}"
        )


def ensure_movielens(name: str, data_dir: Path = Path("data")) -> Path:
    """Devuelve data_dir/name; descarga y extrae el zip si faltan los archivos requeridos."""
    _check_name(name)
    data_dir = Path(data_dir)
    target = data_dir / name
    if all((target / f).exists() for f in _REQUIRED_FILES[name]):
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{name}.zip"
    urllib.request.urlretrieve(_URL.format(name=name), zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)

    missing = [f for f in _REQUIRED_FILES[name] if not (target / f).exists()]
    if missing:
        raise FileNotFoundError(f"Faltan archivos tras extraer {name}: {missing}")
    return target


def load_movielens(
    name: str, data_dir: Path = Path("data")
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga (ratings, movies) con columnas y dtypes uniformes, preservando el orden del archivo."""
    path = ensure_movielens(name, data_dir)

    if name == "ml-latest-small":
        ratings = pd.read_csv(path / "ratings.csv")
        movies = pd.read_csv(path / "movies.csv")
    else:
        ratings = pd.read_csv(
            path / "ratings.dat",
            sep="::",
            engine="python",
            header=None,
            names=["userId", "movieId", "rating", "timestamp"],
            encoding="latin-1",
        )
        movies = pd.read_csv(
            path / "movies.dat",
            sep="::",
            engine="python",
            header=None,
            names=["movieId", "title", "genres"],
            encoding="latin-1",
        )

    ratings = ratings[["userId", "movieId", "rating", "timestamp"]].astype(
        {
            "userId": "int64",
            "movieId": "int64",
            "rating": "float64",
            "timestamp": "int64",
        }
    )
    movies = movies[["movieId", "title", "genres"]].astype({"movieId": "int64"})
    return ratings, movies


def embeddings_cache_dir(name: str, data_dir: Path = Path("data")) -> Path:
    """Directorio de caché de embeddings: data/cache para ml-latest-small, data/cache/<name> para el resto."""
    data_dir = Path(data_dir)
    if name == "ml-latest-small":
        return data_dir / "cache"
    return data_dir / "cache" / name
