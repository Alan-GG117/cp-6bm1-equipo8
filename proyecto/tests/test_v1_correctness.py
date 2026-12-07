"""Pruebas de corrección de V1 sobre un corpus sintético verificado a mano.

Corpus (N = 4):
    D0 "Zebra ZEBRA pear, the pear! zebra."  -> zebra zebra pear pear zebra   (5 tokens)
    D1 "Mango? 42 zebra... and"              -> mango zebra                   (2 tokens)
    D2 "mango-mango KIWI 7 is it kiwi"       -> mango mango kiwi kiwi         (4 tokens)
    D3 "The 123 is... !!! a"                 -> (vacío)                       (0 tokens)

Frecuencias globales: zebra=4, mango=3, kiwi=2, pear=2 (empate kiwi/pear; pear
aparece primero en el corpus pero 'kiwi' < 'pear' alfabéticamente).

Con top_k=3 -> vocab = {zebra:0, mango:1, kiwi:2} ('pear' queda fuera pero
sigue contando en total_tokens(D0) = 5).

df = [2, 2, 1]  ->  IDF = [ln 2, ln 2, ln 4]
TF:
    D0 = [3/5, 0,   0  ]
    D1 = [1/2, 1/2, 0  ]
    D2 = [0,   2/4, 2/4]
    D3 = [0,   0,   0  ]
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.common.stopwords import STOPWORDS
from src.common.text_utils import clean_text, tokenize
from src.v1_sequential.pipeline import (
    build_vocabulary,
    compute_idf,
    compute_tf_matrix,
    compute_tfidf,
    load_corpus,
    run_v1_pipeline,
    tokenize_corpus,
)

CORPUS: list[str] = [
    "Zebra ZEBRA pear, the pear! zebra.",
    "Mango? 42 zebra... and",
    "mango-mango KIWI 7 is it kiwi",
    "The 123 is... !!! a",
]

EXPECTED_TOKENS: list[list[str]] = [
    ["zebra", "zebra", "pear", "pear", "zebra"],
    ["mango", "zebra"],
    ["mango", "mango", "kiwi", "kiwi"],
    [],
]

LN2 = math.log(2.0)
LN4 = math.log(4.0)

EXPECTED_TF = np.array(
    [
        [3 / 5, 0.0, 0.0],
        [1 / 2, 1 / 2, 0.0],
        [0.0, 2 / 4, 2 / 4],
        [0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
EXPECTED_DF = np.array([2, 2, 1])
EXPECTED_IDF = np.array([LN2, LN2, LN4], dtype=np.float64)
EXPECTED_TFIDF = np.array(
    [
        [0.6 * LN2, 0.0, 0.0],
        [0.5 * LN2, 0.5 * LN2, 0.0],
        [0.0, 0.5 * LN2, 0.5 * LN4],
        [0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

RTOL, ATOL = 1e-5, 1e-6


@pytest.fixture()
def tokenized() -> list[list[str]]:
    return tokenize_corpus(CORPUS)


@pytest.fixture()
def vocab3(tokenized: list[list[str]]) -> dict[str, int]:
    return build_vocabulary(tokenized, top_k=3)


# --------------------------------------------------------------------------- #
# Limpieza y tokenización
# --------------------------------------------------------------------------- #
def test_clean_text_only_lowercase_letters_and_spaces() -> None:
    out = clean_text("Hello, WORLD!! 123 it's\tnew-line\nok")
    assert set(out) <= set("abcdefghijklmnopqrstuvwxyz ")
    assert out.split() == ["hello", "world", "it", "s", "new", "line", "ok"]


def test_clean_text_non_ascii_becomes_separator() -> None:
    assert clean_text("Café Ñandú").split() == ["caf", "and"]


def test_tokenize_corpus_matches_hand_computed(tokenized: list[list[str]]) -> None:
    assert tokenized == EXPECTED_TOKENS


def test_tokens_have_no_digits_punctuation_or_stopwords(
    tokenized: list[list[str]],
) -> None:
    for tokens in tokenized:
        for tok in tokens:
            assert tok.isascii() and tok.isalpha() and tok.islower()
            assert tok not in STOPWORDS


def test_tokenize_single_equals_corpus_version() -> None:
    assert [tokenize(d) for d in CORPUS] == tokenize_corpus(CORPUS)


def test_stopwords_is_fixed_frozenset() -> None:
    assert isinstance(STOPWORDS, frozenset)
    assert {"the", "is", "it", "and", "a", "don", "t"} <= STOPWORDS


# --------------------------------------------------------------------------- #
# Vocabulario
# --------------------------------------------------------------------------- #
def test_vocabulary_deterministic_tie_break(tokenized: list[list[str]]) -> None:
    vocab4 = build_vocabulary(tokenized, top_k=4)
    # zebra(4), mango(3), luego empate a 2 -> kiwi antes que pear.
    assert list(vocab4.items()) == [("zebra", 0), ("mango", 1), ("kiwi", 2), ("pear", 3)]


def test_vocabulary_top_k_truncation(vocab3: dict[str, int]) -> None:
    assert vocab3 == {"zebra": 0, "mango": 1, "kiwi": 2}


def test_vocabulary_independent_of_document_order(tokenized: list[list[str]]) -> None:
    assert build_vocabulary(tokenized[::-1], top_k=4) == build_vocabulary(tokenized, top_k=4)


def test_vocabulary_top_k_larger_than_unique_terms(tokenized: list[list[str]]) -> None:
    assert len(build_vocabulary(tokenized, top_k=1000)) == 4


# --------------------------------------------------------------------------- #
# TF, DF, IDF y TF-IDF
# --------------------------------------------------------------------------- #
def test_tf_relative_and_df(tokenized: list[list[str]], vocab3: dict[str, int]) -> None:
    tf, df = compute_tf_matrix(tokenized, vocab3)
    assert tf.dtype == np.float32
    assert df.dtype == np.int32
    np.testing.assert_array_equal(df, EXPECTED_DF)
    np.testing.assert_allclose(tf, EXPECTED_TF, rtol=RTOL, atol=ATOL)


def test_tf_denominator_counts_out_of_vocab_tokens(
    tokenized: list[list[str]], vocab3: dict[str, int]
) -> None:
    # 'pear' no está en el vocabulario, pero total_tokens(D0) = 5, no 3.
    tf, _ = compute_tf_matrix(tokenized, vocab3)
    assert tf[0, 0] == pytest.approx(0.6, rel=RTOL)
    assert tf[0].sum() == pytest.approx(0.6, rel=RTOL)


def test_idf_classic() -> None:
    idf = compute_idf(EXPECTED_DF.astype(np.int32), n_docs=4)
    assert idf.dtype == np.float32
    np.testing.assert_allclose(idf, EXPECTED_IDF, rtol=RTOL, atol=ATOL)


def test_idf_zero_df_is_finite() -> None:
    idf = compute_idf(np.array([0, 2], dtype=np.int32), n_docs=4)
    assert np.all(np.isfinite(idf))
    assert idf[0] == 0.0


def test_tfidf_values(tokenized: list[list[str]], vocab3: dict[str, int]) -> None:
    m = compute_tfidf(tokenized, vocab3)
    assert m.shape == (4, 3)
    assert m.dtype == np.float32
    np.testing.assert_allclose(m, EXPECTED_TFIDF, rtol=RTOL, atol=ATOL)


def test_empty_document_row_is_zero_without_nan_inf(
    tokenized: list[list[str]], vocab3: dict[str, int]
) -> None:
    m = compute_tfidf(tokenized, vocab3)
    assert np.all(np.isfinite(m))
    assert not np.any(m[3])


def test_all_documents_empty() -> None:
    toks = tokenize_corpus(["123 !!!", "the and is", ""])
    vocab = build_vocabulary(toks)
    m = compute_tfidf(toks, vocab)
    assert vocab == {}
    assert m.shape == (3, 0) and m.dtype == np.float32


# --------------------------------------------------------------------------- #
# Extremo a extremo (Parquet -> matriz)
# --------------------------------------------------------------------------- #
def test_run_v1_pipeline_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "toy.parquet"
    pq.write_table(pa.table({"text": CORPUS + [None]}), path)

    assert load_corpus(str(path))[-1] == ""
    matrix, vocab, timings = run_v1_pipeline(str(path), top_k=3)

    assert vocab == {"zebra": 0, "mango": 1, "kiwi": 2}
    assert matrix.dtype == np.float32 and matrix.shape == (5, 3)
    assert np.all(np.isfinite(matrix))
    # Con N = 5 el IDF cambia: ln(5/2), ln(5/2), ln(5/1).
    idf5 = np.array([math.log(5 / 2), math.log(5 / 2), math.log(5)])
    expected = np.vstack([EXPECTED_TF, np.zeros((1, 3))]) * idf5
    np.testing.assert_allclose(matrix, expected, rtol=RTOL, atol=ATOL)

    assert set(timings) == {"load", "tokenize", "vocab", "tfidf", "total"}
    assert all(v >= 0.0 for v in timings.values())
    stages = timings["load"] + timings["tokenize"] + timings["vocab"] + timings["tfidf"]
    assert timings["total"] == pytest.approx(stages, rel=1e-9, abs=1e-9)
