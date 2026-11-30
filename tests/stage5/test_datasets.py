"""Tests del cargador de datasets MovieLens (sin red)."""

from pathlib import Path

import pandas as pd
import pytest

from recsys.datasets import (
    SUPPORTED_DATASETS,
    embeddings_cache_dir,
    ensure_movielens,
    load_movielens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_fake_ml1m(root: Path) -> None:
    d = root / "ml-1m"
    d.mkdir(parents=True)
    (d / "ratings.dat").write_bytes(
        b"5::20::4::900\n1::10::3::100\n5::10::5::50\n"
    )
    (d / "movies.dat").write_bytes(
        "10::Café Society (2016)::Comedy|Drama\n20::Toy Story (1995)::Animation\n".encode("latin-1")
    )


def test_load_ml1m_synthetic(tmp_path):
    _write_fake_ml1m(tmp_path)
    ratings, movies = load_movielens("ml-1m", data_dir=tmp_path)

    assert list(ratings.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert ratings["userId"].dtype == "int64"
    assert ratings["movieId"].dtype == "int64"
    assert ratings["rating"].dtype == "float64"
    assert ratings["timestamp"].dtype == "int64"
    # orden del archivo preservado
    assert ratings["userId"].tolist() == [5, 1, 5]
    assert ratings["movieId"].tolist() == [20, 10, 10]
    assert ratings["rating"].tolist() == [4.0, 3.0, 5.0]

    assert list(movies.columns) == ["movieId", "title", "genres"]
    assert movies["movieId"].dtype == "int64"
    assert movies["title"].iloc[0] == "Café Society (2016)"
    assert movies["genres"].iloc[0] == "Comedy|Drama"


def test_ensure_existing_does_not_download(tmp_path):
    _write_fake_ml1m(tmp_path)
    assert ensure_movielens("ml-1m", data_dir=tmp_path) == tmp_path / "ml-1m"


def test_unknown_name_raises(tmp_path):
    with pytest.raises(ValueError):
        load_movielens("ml-foo", data_dir=tmp_path)
    with pytest.raises(ValueError):
        ensure_movielens("ml-foo", data_dir=tmp_path)
    assert "ml-1m" in SUPPORTED_DATASETS


def test_embeddings_cache_dir(tmp_path):
    assert embeddings_cache_dir("ml-latest-small", tmp_path) == tmp_path / "cache"
    assert embeddings_cache_dir("ml-1m", tmp_path) == tmp_path / "cache" / "ml-1m"


def test_latest_small_matches_read_csv():
    csv = REPO_ROOT / "data" / "ml-latest-small" / "ratings.csv"
    if not csv.exists():
        pytest.skip("ml-latest-small no disponible localmente")
    ratings, _ = load_movielens("ml-latest-small", data_dir=REPO_ROOT / "data")
    pd.testing.assert_frame_equal(ratings, pd.read_csv(csv))
