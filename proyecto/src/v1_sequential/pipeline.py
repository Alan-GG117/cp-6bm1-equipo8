"""V1 — Pipeline TF-IDF secuencial (línea base, 1 hilo).

Etapas separadas para perfilado (método de Foster):
    1. load_corpus      -> lectura del Parquet
    2. tokenize_corpus  -> limpieza + split + stopwords
    3. build_vocabulary -> Top-K global con desempate (-freq, término)
    4. compute_tfidf    -> TF relativo, IDF clásico ln(N/df), producto in-place

Para medición estrictamente secuencial ejecutar con
``OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1``.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

from src.common.stopwords import STOPWORDS
from src.common.text_utils import clean_text

STAGES: tuple[str, ...] = ("load", "tokenize", "vocab", "tfidf")


def load_corpus(path: str) -> list[str]:
    """Lee secuencialmente la columna ``text`` de un archivo Parquet."""
    table = pq.read_table(path, columns=["text"], use_threads=False)
    docs: list[str] = table.column("text").to_pylist()
    # Valores nulos se tratan como documento vacío.
    return [d if d is not None else "" for d in docs]


def tokenize_corpus(docs: list[str]) -> list[list[str]]:
    """Tokeniza cada documento: minúsculas, solo [a-z], ``.split()``, sin stopwords."""
    stop = STOPWORDS
    clean = clean_text
    return [[t for t in clean(doc).split() if t not in stop] for doc in docs]


def build_vocabulary(
    tokenized_docs: list[list[str]], top_k: int = 1000
) -> dict[str, int]:
    """Selecciona los ``top_k`` términos más frecuentes del corpus global.

    Orden determinista por ``(-frecuencia_global, término)``; el valor del
    diccionario es el índice de columna en la matriz TF-IDF.
    """
    counter: Counter[str] = Counter()
    for tokens in tokenized_docs:
        counter.update(tokens)
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return {term: idx for idx, (term, _) in enumerate(ranked)}


def compute_tf_matrix(
    tokenized_docs: list[list[str]], vocab: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Construye la matriz TF relativa ``(N, K)`` float32 y el vector ``df`` int32.

    TF(t, d) = f_{t,d} / total_tokens(d), donde total_tokens(d) cuenta todos los
    tokens válidos del documento (estén o no en el vocabulario). Si es 0, la
    fila queda en ceros.
    """
    n_docs = len(tokenized_docs)
    k = len(vocab)
    matrix = np.zeros((n_docs, k), dtype=np.float32)
    df = np.zeros(k, dtype=np.int32)
    get = vocab.get

    for i, tokens in enumerate(tokenized_docs):
        n_tokens = len(tokens)
        if n_tokens == 0:
            continue
        local: dict[int, int] = {}
        for tok in tokens:
            j = get(tok)
            if j is not None:
                local[j] = local.get(j, 0) + 1
        if not local:
            continue
        row = matrix[i]
        for j, count in local.items():
            row[j] = count / n_tokens
            df[j] += 1
    return matrix, df


def compute_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
    """IDF clásico ``ln(N / df)`` en float32 (términos con df=0 reciben 0)."""
    idf = np.zeros(df.shape[0], dtype=np.float64)
    mask = df > 0
    idf[mask] = np.log(n_docs / df[mask].astype(np.float64))
    return idf.astype(np.float32)


def compute_tfidf(
    tokenized_docs: list[list[str]], vocab: dict[str, int]
) -> np.ndarray:
    """Calcula la matriz TF-IDF densa ``(N, K)`` float32 (sin normalización L2)."""
    matrix, df = compute_tf_matrix(tokenized_docs, vocab)
    idf = compute_idf(df, len(tokenized_docs))
    matrix *= idf  # in-place: no duplica la matriz en RAM
    return matrix


def run_v1_pipeline(
    path: str, top_k: int = 1000
) -> tuple[np.ndarray, dict[str, int], dict[str, float]]:
    """Ejecuta las 4 etapas y devuelve ``(matriz, vocabulario, tiempos_s)``.

    ``tiempos_s`` contiene ``load``, ``tokenize``, ``vocab``, ``tfidf`` y ``total``
    medidos con ``time.perf_counter()``.
    """
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    docs = load_corpus(path)
    t1 = time.perf_counter()
    timings["load"] = t1 - t0

    tokenized = tokenize_corpus(docs)
    del docs  # liberar los textos crudos antes de construir la matriz
    t2 = time.perf_counter()
    timings["tokenize"] = t2 - t1

    vocab = build_vocabulary(tokenized, top_k=top_k)
    t3 = time.perf_counter()
    timings["vocab"] = t3 - t2

    matrix = compute_tfidf(tokenized, vocab)
    t4 = time.perf_counter()
    timings["tfidf"] = t4 - t3

    timings["total"] = t4 - t0
    return matrix, vocab, timings
