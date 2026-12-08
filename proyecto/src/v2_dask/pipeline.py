"""V2 - Pipeline TF-IDF Map-Reduce con Dask Distributed.

La fase Map tokeniza particiones contiguas y calcula contadores locales. Una
reduccion en arbol obtiene el vocabulario global determinista. Finalmente, cada
worker construye su bloque TF y su vector DF; el cliente ensambla los bloques en
orden y aplica el IDF ``float32`` in-place para conservar el contrato de V1.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
from distributed import Client, Future, LocalCluster, wait

from src.common.stopwords import STOPWORDS
from src.common.text_utils import clean_text
from src.v1_sequential.pipeline import compute_idf, load_corpus

V2_STAGES: tuple[str, ...] = ("load", "map", "reduce_vocab", "tfidf")

PartitionState = tuple[list[list[str]], Counter[str]]


def partition_corpus(docs: list[str], npartitions: int) -> list[list[str]]:
    """Divide ``docs`` en bloques contiguos, balanceados y no vacios."""
    if npartitions < 1:
        raise ValueError("npartitions debe ser al menos 1")
    if not docs:
        return []
    count = min(npartitions, len(docs))
    return [
        docs[i * len(docs) // count : (i + 1) * len(docs) // count]
        for i in range(count)
    ]


def map_partition(docs: list[str]) -> PartitionState:
    """Tokeniza una particion y devuelve tokens y frecuencias locales."""
    stop = STOPWORDS
    clean = clean_text
    tokenized: list[list[str]] = []
    counter: Counter[str] = Counter()
    for doc in docs:
        tokens = [token for token in clean(doc).split() if token not in stop]
        tokenized.append(tokens)
        counter.update(tokens)
    return tokenized, counter


def _counter_from_state(state: PartitionState) -> Counter[str]:
    """Extrae el contador local sin transferir los tokens al cliente."""
    return state[1]


def merge_counters(left: Counter[str], right: Counter[str]) -> Counter[str]:
    """Combina dos contadores sin modificar los objetos de entrada."""
    merged = left.copy()
    merged.update(right)
    return merged


def build_vocabulary_from_counter(
    counter: Counter[str], top_k: int = 1000
) -> dict[str, int]:
    """Construye el Top-K con el desempate inmutable ``(-freq, termino)``."""
    if top_k < 0:
        raise ValueError("top_k no puede ser negativo")
    ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return {term: index for index, (term, _) in enumerate(ranked)}


def build_tf_partition(
    state: PartitionState, vocab: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Construye el bloque TF ``float32`` y el DF local ``int32``."""
    tokenized_docs = state[0]
    matrix = np.zeros((len(tokenized_docs), len(vocab)), dtype=np.float32)
    df = np.zeros(len(vocab), dtype=np.int32)
    get_index = vocab.get

    for row_index, tokens in enumerate(tokenized_docs):
        if not tokens:
            continue
        local: dict[int, int] = {}
        for token in tokens:
            column = get_index(token)
            if column is not None:
                local[column] = local.get(column, 0) + 1
        row = matrix[row_index]
        for column, count in local.items():
            row[column] = count / len(tokens)
            df[column] += 1
    return matrix, df


def _reduce_counter_futures(
    client: Client, counters: list[Future]
) -> Future:
    """Reduce contadores en arbol para evitar un cuello de botella lineal."""
    level = counters
    while len(level) > 1:
        next_level: list[Future] = []
        for index in range(0, len(level), 2):
            if index + 1 == len(level):
                next_level.append(level[index])
            else:
                next_level.append(
                    client.submit(
                        merge_counters,
                        level[index],
                        level[index + 1],
                        pure=False,
                    )
                )
        level = next_level
    return level[0]


def _worker_count(client: Client) -> int:
    """Obtiene el numero de workers vivos del scheduler."""
    client.wait_for_workers(1)
    return max(1, len(client.scheduler_info()["workers"]))


def run_v2_from_docs(
    docs: list[str],
    client: Client,
    top_k: int = 1000,
    npartitions: int | None = None,
    *,
    consume_docs: bool = False,
    load_seconds: float = 0.0,
) -> tuple[np.ndarray, dict[str, int], dict[str, float]]:
    """Ejecuta V2 sobre documentos ya cargados usando un ``Client`` activo.

    ``consume_docs=True`` vacia la lista de entrada despues de completar el Map;
    lo usa :func:`run_v2_pipeline` para liberar los textos crudos antes de crear
    la matriz densa. El valor predeterminado no sorprende a quien llama la API.
    """
    started = time.perf_counter() - load_seconds
    timings: dict[str, float] = {"load": load_seconds}
    n_docs = len(docs)
    if n_docs == 0:
        timings.update({"map": 0.0, "reduce_vocab": 0.0, "tfidf": 0.0})
        timings["total"] = time.perf_counter() - started
        return np.zeros((0, 0), dtype=np.float32), {}, timings

    partitions = npartitions or 4 * _worker_count(client)
    chunks = partition_corpus(docs, partitions)
    chunk_sizes = [len(chunk) for chunk in chunks]

    map_started = time.perf_counter()
    states = client.map(map_partition, chunks, pure=False)
    wait(states)
    timings["map"] = time.perf_counter() - map_started

    if consume_docs:
        docs.clear()
    chunks.clear()

    reduce_started = time.perf_counter()
    counter_futures = client.map(_counter_from_state, states, pure=False)
    global_counter = client.gather(_reduce_counter_futures(client, counter_futures))
    vocab = build_vocabulary_from_counter(global_counter, top_k=top_k)
    timings["reduce_vocab"] = time.perf_counter() - reduce_started

    tfidf_started = time.perf_counter()
    # ``Client.scatter`` interpreta un dict como una coleccion de objetos. El
    # contenedor de un elemento fuerza un unico Future para el vocabulario.
    vocab_future = client.scatter([vocab], broadcast=True)[0]
    block_futures = client.map(
        build_tf_partition, states, vocab=vocab_future, pure=False
    )

    matrix = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    df = np.zeros(len(vocab), dtype=np.int32)
    offset = 0
    for block_future, block_size in zip(block_futures, chunk_sizes, strict=True):
        block, block_df = client.gather(block_future)
        matrix[offset : offset + block_size] = block
        df += block_df
        offset += block_size
        del block, block_df

    idf = compute_idf(df, n_docs)
    matrix *= idf
    timings["tfidf"] = time.perf_counter() - tfidf_started
    timings["total"] = time.perf_counter() - started

    client.cancel(states + counter_futures + block_futures, force=True)
    vocab_future.release()
    return matrix, vocab, timings


def run_v2_pipeline(
    path: str,
    top_k: int = 1000,
    n_workers: int = 1,
    npartitions: int | None = None,
    client: Client | None = None,
    cluster_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, int], dict[str, float]]:
    """Carga un Parquet y ejecuta V2; crea un cluster local si hace falta.

    El cluster predeterminado usa procesos y un hilo por worker para evitar el
    GIL durante limpieza, tokenizacion y conteo de strings.
    """
    if n_workers < 1:
        raise ValueError("n_workers debe ser al menos 1")

    owned_cluster: LocalCluster | None = None
    owned_client = False
    if client is None:
        options: dict[str, Any] = {
            "n_workers": n_workers,
            "threads_per_worker": 1,
            "processes": True,
            "dashboard_address": None,
        }
        options.update(cluster_kwargs or {})
        owned_cluster = LocalCluster(**options)
        client = Client(owned_cluster)
        owned_client = True

    try:
        load_started = time.perf_counter()
        docs = load_corpus(path)
        load_seconds = time.perf_counter() - load_started
        return run_v2_from_docs(
            docs,
            client,
            top_k=top_k,
            npartitions=npartitions,
            consume_docs=True,
            load_seconds=load_seconds,
        )
    finally:
        if owned_client:
            client.close()
        if owned_cluster is not None:
            owned_cluster.close()
