"""Pruebas de equivalencia entre V1 secuencial y V3 en GPU (CuPy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.v1_sequential.pipeline import (
    build_vocabulary,
    compute_tfidf,
    run_v1_pipeline,
    tokenize_corpus,
)
from src.v3_gpu.pipeline import (
    compute_tfidf_gpu,
    is_cupy_available,
    pack_corpus_csr,
    run_v3_from_docs,
    run_v3_pipeline,
)

CORPUS: list[str] = [
    "Zebra ZEBRA pear, the pear! zebra.",
    "Mango? 42 zebra... and",
    "mango-mango KIWI 7 is it kiwi",
    "The 123 is... !!! a",
]

RTOL, ATOL = 1e-5, 1e-6

requires_gpu = pytest.mark.skipif(
    not is_cupy_available(),
    reason="No hay GPU CUDA / CuPy disponible en este entorno",
)


def test_pack_corpus_csr_preserves_counts_and_denominators() -> None:
    tokenized = tokenize_corpus(CORPUS)
    vocab = build_vocabulary(tokenized, top_k=3)  # zebra:0, mango:1, kiwi:2
    indptr, indices, counts, doc_lengths = pack_corpus_csr(tokenized, vocab)

    assert indptr.dtype == np.int32
    assert indices.dtype == np.int32
    assert counts.dtype == np.int32
    assert doc_lengths.dtype == np.float32

    # D0 tiene 5 tokens totales (incluyendo 'pear' x2 fuera del vocabulario)
    np.testing.assert_allclose(doc_lengths, [5.0, 2.0, 4.0, 0.0])
    assert indptr.tolist() == [0, 1, 3, 5, 5]
    assert indices.tolist() == [0, 1, 0, 1, 2]
    assert counts.tolist() == [3, 1, 1, 2, 2]


@requires_gpu
def test_compute_tfidf_gpu_matches_v1() -> None:
    tokenized = tokenize_corpus(CORPUS)
    vocab = build_vocabulary(tokenized, top_k=3)
    expected = compute_tfidf(tokenized, vocab)

    indptr, indices, counts, doc_lengths = pack_corpus_csr(tokenized, vocab)
    gpu_matrix = compute_tfidf_gpu(indptr, indices, counts, doc_lengths, len(vocab))

    assert gpu_matrix.shape == expected.shape
    assert gpu_matrix.dtype == np.float32
    assert np.all(np.isfinite(gpu_matrix))
    np.testing.assert_allclose(gpu_matrix, expected, rtol=RTOL, atol=ATOL)


@requires_gpu
def test_v3_from_docs_matches_v1_and_reports_timings() -> None:
    tokenized = tokenize_corpus(CORPUS)
    expected_vocab = build_vocabulary(tokenized, top_k=3)
    expected_matrix = compute_tfidf(tokenized, expected_vocab)

    matrix, vocab, timings = run_v3_from_docs(CORPUS.copy(), top_k=3)

    assert vocab == expected_vocab
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix, expected_matrix, rtol=RTOL, atol=ATOL)
    expected_keys = {
        "load",
        "tokenize",
        "vocab",
        "pack_csr",
        "gpu_tfidf",
        "gpu_h2d",
        "gpu_kernel",
        "gpu_d2h",
        "peak_vram_mb",
        "total",
    }
    assert expected_keys <= set(timings)
    assert all(timings[k] >= 0.0 for k in ("load", "tokenize", "vocab", "pack_csr", "gpu_tfidf", "total"))


@requires_gpu
def test_v3_pipeline_parquet_equals_v1(tmp_path: Path) -> None:
    path = tmp_path / "toy_v3.parquet"
    pq.write_table(pa.table({"text": CORPUS + [None, "singleword"]}), path)

    v1_matrix, v1_vocab, _ = run_v1_pipeline(str(path), top_k=4)
    v3_matrix, v3_vocab, _ = run_v3_pipeline(str(path), top_k=4)

    assert v3_vocab == v1_vocab
    assert v3_matrix.shape == v1_matrix.shape
    assert v3_matrix.dtype == np.float32
    np.testing.assert_allclose(v3_matrix, v1_matrix, rtol=RTOL, atol=ATOL)


@requires_gpu
def test_v3_empty_corpus() -> None:
    matrix, vocab, _ = run_v3_from_docs([], top_k=10)
    assert vocab == {}
    assert matrix.shape == (0, 0)
    assert matrix.dtype == np.float32