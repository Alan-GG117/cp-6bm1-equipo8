"""V3 — Pipeline TF-IDF acelerado en GPU con CuPy.

Etapas separadas para perfilado y contraste contra V1/V2:
    1. load     -> lectura secuencial del Parquet en CPU
    2. tokenize -> limpieza y filtrado de stopwords en CPU (contrato común)
    3. vocab    -> Top-K global con desempate (-freq, término) en CPU
    4. pack_csr -> codificación de frecuencias válidas a formato CSR en CPU
    5. gpu_tfidf -> transferencia H2D, cálculo TF/DF/IDF in-place en GPU y D2H

Todas las mediciones de tiempo en GPU ejecutan ``cp.cuda.Stream.null.synchronize()``
antes de detener el cronómetro para capturar la ejecución real asíncrona.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np  # pyright: ignore[reportMissingImports]

from src.v1_sequential.pipeline import (
    build_vocabulary,
    load_corpus,
    tokenize_corpus,
)

try:
    import cupy as cp  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
except ImportError:  # pragma: no cover - entornos sin GPU NVIDIA (p. ej. WSL2 local)
    cp = None  # type: ignore[assignment]

V3_STAGES: tuple[str, ...] = ("load", "tokenize", "vocab", "pack_csr", "gpu_tfidf")

# Kernel CUDA elemento-a-elemento para expandir frecuencias CSR a matriz densa TF
_CSR_TO_DENSE_TF_KERNEL_CODE = r"""
extern "C" __global__
void csr_to_dense_tf(
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const int* __restrict__ counts,
    const float* __restrict__ doc_lengths,
    float* __restrict__ tf_matrix,
    const int n_docs,
    const int k_terms
) {
    int doc_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (doc_id >= n_docs) return;

    float denom = doc_lengths[doc_id];
    if (denom <= 0.0f) return;

    int start = indptr[doc_id];
    int end = indptr[doc_id + 1];
    long long row_offset = (long long)doc_id * (long long)k_terms;

    for (int idx = start; idx < end; ++idx) {
        int col = indices[idx];
        tf_matrix[row_offset + col] = (float)counts[idx] / denom;
    }
}
"""

_COMPILED_KERNEL: Any = None


def is_cupy_available() -> bool:
    """Indica si CuPy está instalado y existe al menos una GPU CUDA accesible."""
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def require_cupy() -> Any:
    """Devuelve el módulo ``cupy`` o lanza ``RuntimeError`` con guía clara."""
    if not is_cupy_available():
        raise RuntimeError(
            "No se detectó CuPy con una GPU CUDA activa. "
            "Ejecuta V3 en Google Colab (Entorno de ejecución -> GPU T4) "
            "con cupy-cuda12x instalado."
        )
    return cp


def get_gpu_device_info() -> dict[str, Any]:
    """Obtiene metadatos del dispositivo CUDA activo para reproducibilidad."""
    cupy_mod = require_cupy()
    device = cupy_mod.cuda.Device(0)
    props = cupy_mod.cuda.runtime.getDeviceProperties(device.id)
    free_mem, total_mem = cupy_mod.cuda.runtime.memGetInfo()
    name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
    return {
        "device_id": int(device.id),
        "device_name": name,
        "compute_capability": f"{props['major']}.{props['minor']}",
        "multiprocessors": int(props["multiProcessorCount"]),
        "total_vram_mb": round(total_mem / (1024 ** 2), 2),
        "free_vram_mb": round(free_mem / (1024 ** 2), 2),
        "cupy_version": cupy_mod.__version__,
        "cuda_runtime_version": int(cupy_mod.cuda.runtime.runtimeGetVersion()),
    }


def _get_tf_kernel() -> Any:
    """Compila y cachea el kernel CUDA ``csr_to_dense_tf`` una sola vez."""
    global _COMPILED_KERNEL
    cupy_mod = require_cupy()
    if _COMPILED_KERNEL is None:
        _COMPILED_KERNEL = cupy_mod.RawKernel(_CSR_TO_DENSE_TF_KERNEL_CODE, "csr_to_dense_tf")
    return _COMPILED_KERNEL


def pack_corpus_csr(
    tokenized_docs: list[list[str]], vocab: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Empaqueta los conteos por documento en arreglos contiguos CSR para GPU.

    Devuelve ``(indptr, indices, counts, doc_lengths)``:
        - ``indptr``: int32 de forma ``(N + 1,)``
        - ``indices``: int32 de forma ``(nnz,)``
        - ``counts``: int32 de forma ``(nnz,)``
        - ``doc_lengths``: float32 de forma ``(N,)`` con el total de tokens válidos
          por documento (incluyendo tokens fuera del Top-K).
    """
    n_docs = len(tokenized_docs)
    indptr = np.zeros(n_docs + 1, dtype=np.int32)
    doc_lengths = np.zeros(n_docs, dtype=np.float32)

    flat_indices: list[int] = []
    flat_counts: list[int] = []
    get = vocab.get
    cursor = 0

    for i, tokens in enumerate(tokenized_docs):
        n_tokens = len(tokens)
        doc_lengths[i] = float(n_tokens)
        if n_tokens > 0 and vocab:
            local: dict[int, int] = {}
            for tok in tokens:
                col = get(tok)
                if col is not None:
                    local[col] = local.get(col, 0) + 1
            if local:
                for col, count in local.items():
                    flat_indices.append(col)
                    flat_counts.append(count)
                cursor += len(local)
        indptr[i + 1] = cursor

    indices = np.asarray(flat_indices, dtype=np.int32)
    counts = np.asarray(flat_counts, dtype=np.int32)
    return indptr, indices, counts, doc_lengths


def compute_tfidf_gpu(
    indptr: np.ndarray,
    indices: np.ndarray,
    counts: np.ndarray,
    doc_lengths: np.ndarray,
    k_terms: int,
    *,
    return_breakdown: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Calcula la matriz TF-IDF ``(N, K)`` en GPU y la devuelve en RAM (``float32``).

    Mantiene estrictamente la misma matemática que V1:
        - ``TF(t, d) = f_{t,d} / total_tokens(d)``
        - ``IDF(t) = ln(N / df(t))`` evaluado en ``float64`` y convertido a ``float32``
        - ``matrix *= idf`` ejecutado *in-place* en VRAM.
    """
    cupy_mod = require_cupy()
    n_docs = int(doc_lengths.shape[0])
    if n_docs == 0 or k_terms == 0:
        empty = np.zeros((n_docs, k_terms), dtype=np.float32)
        if return_breakdown:
            return empty, {"h2d_s": 0.0, "kernel_s": 0.0, "d2h_s": 0.0, "peak_vram_mb": 0.0}
        return empty

    kernel = _get_tf_kernel()
    mempool = cupy_mod.get_default_memory_pool()
    mempool.free_all_blocks()

    # 1. Transferencia Host -> Device (H2D)
    cupy_mod.cuda.Stream.null.synchronize()
    t_h2d_0 = time.perf_counter()
    d_indptr = cupy_mod.asarray(indptr)
    d_indices = cupy_mod.asarray(indices)
    d_counts = cupy_mod.asarray(counts)
    d_doc_lengths = cupy_mod.asarray(doc_lengths)
    cupy_mod.cuda.Stream.null.synchronize()
    t_h2d_1 = time.perf_counter()

    # 2. Cómputo paralelo en GPU (TF densa + DF + IDF + producto in-place)
    d_matrix = cupy_mod.zeros((n_docs, k_terms), dtype=cupy_mod.float32)
    threads_per_block = 256
    blocks_per_grid = (n_docs + threads_per_block - 1) // threads_per_block
    kernel(
        (blocks_per_grid,),
        (threads_per_block,),
        (
            d_indptr,
            d_indices,
            d_counts,
            d_doc_lengths,
            d_matrix,
            np.int32(n_docs),
            np.int32(k_terms),
        ),
    )

    # Conteo de documentos por término y cálculo de IDF en float64 -> float32
    d_df = cupy_mod.count_nonzero(d_matrix > 0.0, axis=0)
    d_idf = cupy_mod.zeros((k_terms,), dtype=cupy_mod.float64)
    mask = d_df > 0
    d_idf[mask] = cupy_mod.log(float(n_docs) / d_df[mask].astype(cupy_mod.float64))
    d_matrix *= d_idf.astype(cupy_mod.float32)  # producto in-place en VRAM

    cupy_mod.cuda.Stream.null.synchronize()
    t_kernel_1 = time.perf_counter()
    peak_vram_mb = mempool.total_bytes() / (1024 ** 2)

    # 3. Transferencia Device -> Host (D2H)
    host_matrix: np.ndarray = cupy_mod.asnumpy(d_matrix)
    cupy_mod.cuda.Stream.null.synchronize()
    t_d2h_1 = time.perf_counter()

    # Liberar tensores en VRAM inmediatamente
    del d_indptr, d_indices, d_counts, d_doc_lengths, d_matrix, d_df, d_idf
    mempool.free_all_blocks()

    if return_breakdown:
        return host_matrix, {
            "h2d_s": t_h2d_1 - t_h2d_0,
            "kernel_s": t_kernel_1 - t_h2d_1,
            "d2h_s": t_d2h_1 - t_kernel_1,
            "peak_vram_mb": float(peak_vram_mb),
        }
    return host_matrix


def run_v3_from_docs(
    docs: list[str],
    top_k: int = 1000,
    *,
    consume_docs: bool = False,
    load_seconds: float = 0.0,
) -> tuple[np.ndarray, dict[str, int], dict[str, float]]:
    """Ejecuta V3 sobre documentos en memoria y devuelve ``(matriz, vocab, tiempos)``."""
    require_cupy()
    started = time.perf_counter() - load_seconds
    timings: dict[str, float] = {"load": load_seconds}

    t_tok_0 = time.perf_counter()
    tokenized = tokenize_corpus(docs)
    if consume_docs:
        docs.clear()
    t_tok_1 = time.perf_counter()
    timings["tokenize"] = t_tok_1 - t_tok_0

    vocab = build_vocabulary(tokenized, top_k=top_k)
    t_voc_1 = time.perf_counter()
    timings["vocab"] = t_voc_1 - t_tok_1

    indptr, indices, counts, doc_lengths = pack_corpus_csr(tokenized, vocab)
    del tokenized
    t_pack_1 = time.perf_counter()
    timings["pack_csr"] = t_pack_1 - t_voc_1

    matrix, gpu_detail = compute_tfidf_gpu(
        indptr,
        indices,
        counts,
        doc_lengths,
        len(vocab),
        return_breakdown=True,
    )
    del indptr, indices, counts, doc_lengths
    t_gpu_1 = time.perf_counter()

    timings["gpu_tfidf"] = t_gpu_1 - t_pack_1
    timings["gpu_h2d"] = gpu_detail["h2d_s"]
    timings["gpu_kernel"] = gpu_detail["kernel_s"]
    timings["gpu_d2h"] = gpu_detail["d2h_s"]
    timings["peak_vram_mb"] = gpu_detail["peak_vram_mb"]
    timings["total"] = t_gpu_1 - started
    return matrix, vocab, timings


def run_v3_pipeline(
    path: str, top_k: int = 1000
) -> tuple[np.ndarray, dict[str, int], dict[str, float]]:
    """Carga un Parquet y ejecuta el pipeline completo V3 en GPU."""
    require_cupy()
    t0 = time.perf_counter()
    docs = load_corpus(path)
    load_seconds = time.perf_counter() - t0
    return run_v3_from_docs(
        docs,
        top_k=top_k,
        consume_docs=True,
        load_seconds=load_seconds,
    )