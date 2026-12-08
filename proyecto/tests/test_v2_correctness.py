"""Pruebas de equivalencia entre V1 secuencial y V2 con Dask."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from distributed import Client, LocalCluster

from src.v1_sequential.pipeline import build_vocabulary, compute_tfidf, tokenize_corpus
from src.v2_dask.pipeline import (
    build_tf_partition,
    build_vocabulary_from_counter,
    map_partition,
    merge_counters,
    partition_corpus,
    run_v2_from_docs,
    run_v2_pipeline,
)

CORPUS = [
    "Zebra ZEBRA pear, the pear! zebra.",
    "Mango? 42 zebra... and",
    "mango-mango KIWI 7 is it kiwi",
    "The 123 is... !!! a",
]


class _ImmediateFuture:
    """Future minimo para probar la orquestacion sin iniciar un scheduler."""

    def __init__(self, value: object) -> None:
        self.value = value

    def release(self) -> None:
        return None


class _ImmediateClient:
    """Ejecuta la interfaz usada por V2 de forma inmediata y determinista."""

    @staticmethod
    def _resolve(value: object) -> object:
        if isinstance(value, _ImmediateFuture):
            return value.value
        return value

    def map(self, function, values, **kwargs):
        kwargs.pop("pure", None)
        resolved_kwargs = {
            key: self._resolve(value) for key, value in kwargs.items()
        }
        return [
            _ImmediateFuture(function(self._resolve(value), **resolved_kwargs))
            for value in values
        ]

    def submit(self, function, *args, **kwargs):
        kwargs.pop("pure", None)
        return _ImmediateFuture(
            function(*(self._resolve(value) for value in args), **kwargs)
        )

    def gather(self, value):
        if isinstance(value, list):
            return [self._resolve(item) for item in value]
        return self._resolve(value)

    def scatter(self, values, **_kwargs):
        return [_ImmediateFuture(value) for value in values]

    def cancel(self, _futures, **_kwargs) -> None:
        return None

    def wait_for_workers(self, _workers: int) -> None:
        return None

    def scheduler_info(self) -> dict[str, object]:
        return {"workers": {"worker-0": {}}}


@pytest.fixture(scope="module")
def dask_client() -> Client:
    # Los procesos se prueban en los scripts reales. En pytest se usa un cluster
    # in-process para que la suite tambien sea estable en Windows y CI.
    try:
        cluster = LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None,
        )
    except AssertionError:
        pytest.skip("el runtime local no permite iniciar el IOLoop de Dask")
    with cluster:
        with Client(cluster) as client:
            yield client


def test_partition_corpus_is_balanced_and_preserves_order() -> None:
    docs = [str(index) for index in range(10)]
    chunks = partition_corpus(docs, 3)
    assert [len(chunk) for chunk in chunks] == [3, 3, 4]
    assert [doc for chunk in chunks for doc in chunk] == docs


def test_map_and_reduce_match_sequential_tokenization() -> None:
    left = map_partition(CORPUS[:2])
    right = map_partition(CORPUS[2:])
    assert left[0] + right[0] == tokenize_corpus(CORPUS)
    expected = Counter(token for doc in tokenize_corpus(CORPUS) for token in doc)
    assert merge_counters(left[1], right[1]) == expected


def test_vocabulary_uses_same_deterministic_tie_break() -> None:
    counter = Counter({"zebra": 4, "mango": 3, "pear": 2, "kiwi": 2})
    assert build_vocabulary_from_counter(counter, 4) == {
        "zebra": 0,
        "mango": 1,
        "kiwi": 2,
        "pear": 3,
    }


def test_partition_tf_and_df_match_v1() -> None:
    state = map_partition(CORPUS)
    vocab = build_vocabulary(tokenize_corpus(CORPUS), top_k=3)
    tf, df = build_tf_partition(state, vocab)

    expected_tfidf = compute_tfidf(tokenize_corpus(CORPUS), vocab)
    idf = np.zeros(3, dtype=np.float32)
    mask = df > 0
    idf[mask] = np.log(len(CORPUS) / df[mask]).astype(np.float32)
    np.testing.assert_allclose(tf * idf, expected_tfidf, rtol=1e-5, atol=1e-6)


def test_v2_orchestration_equals_v1_without_scheduler(monkeypatch) -> None:
    monkeypatch.setattr("src.v2_dask.pipeline.wait", lambda futures: futures)
    tokenized = tokenize_corpus(CORPUS)
    expected_vocab = build_vocabulary(tokenized, top_k=3)
    expected_matrix = compute_tfidf(tokenized, expected_vocab)

    matrix, vocab, _ = run_v2_from_docs(
        CORPUS.copy(), _ImmediateClient(), top_k=3, npartitions=3
    )

    assert vocab == expected_vocab
    np.testing.assert_allclose(matrix, expected_matrix, rtol=1e-5, atol=1e-6)


def test_v2_from_docs_equals_v1(dask_client: Client) -> None:
    tokenized = tokenize_corpus(CORPUS)
    expected_vocab = build_vocabulary(tokenized, top_k=3)
    expected_matrix = compute_tfidf(tokenized, expected_vocab)

    matrix, vocab, timings = run_v2_from_docs(
        CORPUS.copy(), dask_client, top_k=3, npartitions=3
    )

    assert vocab == expected_vocab
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix, expected_matrix, rtol=1e-5, atol=1e-6)
    assert set(timings) == {"load", "map", "reduce_vocab", "tfidf", "total"}
    assert all(value >= 0.0 for value in timings.values())


def test_v2_pipeline_parquet_equals_v1(
    tmp_path: Path, dask_client: Client
) -> None:
    path = tmp_path / "toy.parquet"
    pq.write_table(pa.table({"text": CORPUS + [None]}), path)
    matrix, vocab, _ = run_v2_pipeline(
        str(path), top_k=3, npartitions=4, client=dask_client
    )

    tokenized = tokenize_corpus(CORPUS + [""])
    expected_vocab = build_vocabulary(tokenized, top_k=3)
    expected_matrix = compute_tfidf(tokenized, expected_vocab)
    assert vocab == expected_vocab
    np.testing.assert_allclose(matrix, expected_matrix, rtol=1e-5, atol=1e-6)


def test_v2_empty_corpus(dask_client: Client) -> None:
    matrix, vocab, _ = run_v2_from_docs([], dask_client)
    assert vocab == {}
    assert matrix.shape == (0, 0) and matrix.dtype == np.float32
