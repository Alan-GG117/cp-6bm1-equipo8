#!/usr/bin/env python3
"""Descarga Amazon Polarity (streaming) y genera muestras Parquet deterministas.

Salida en ``data/``:
    amazon_50k.parquet, amazon_150k.parquet, amazon_300k.parquet

Las muestras son prefijos anidados de un mismo flujo barajado con ``seed=42``
(50k ⊂ 150k ⊂ 300k), lo que hace comparables las escalas. Se usa
``streaming=True`` para no cargar los ~3.6M de reseñas en RAM; solo se
conservan en memoria los textos de la muestra más grande que falte.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = "fancyzhx/amazon_polarity"
SEED = 42
SHUFFLE_BUFFER = 10_000
SCALES: dict[str, int] = {"50k": 50_000, "150k": 150_000, "300k": 300_000}


def output_path(data_dir: Path, scale: str) -> Path:
    """Ruta del Parquet para una escala dada."""
    return data_dir / f"amazon_{scale}.parquet"


def stream_samples(n_docs: int) -> tuple[list[str], list[int]]:
    """Lee ``n_docs`` reseñas barajadas (seed fija) del split ``train`` en streaming."""
    from datasets import load_dataset  # import diferido: es pesado

    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)

    texts: list[str] = []
    labels: list[int] = []
    for i, row in enumerate(ds.take(n_docs)):
        title = row.get("title") or ""
        content = row.get("content") or ""
        texts.append(f"{title} {content}")
        labels.append(int(row["label"]))
        if (i + 1) % 50_000 == 0:
            print(f"  ... {i + 1:,}/{n_docs:,} reseñas leídas", flush=True)

    if len(texts) < n_docs:
        raise RuntimeError(f"Solo se obtuvieron {len(texts)} de {n_docs} reseñas.")
    return texts, labels


def write_parquet(path: Path, texts: list[str], labels: list[int]) -> None:
    """Escribe columnas ``text`` y ``label`` en Parquet (compresión zstd)."""
    table = pa.table(
        {"text": pa.array(texts, type=pa.string()), "label": pa.array(labels, type=pa.int8())}
    )
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)  # escritura atómica: no deja archivos a medias


def hard_exit(code: int = 0) -> None:
    """Termina el proceso sin el *teardown* del intérprete.

    Tras el streaming de ``datasets``, hilos en segundo plano de
    ``datasets``/``pyarrow`` pueden provocar ``Fatal Python error:
    PyGILState_Release`` al finalizar Python. Los Parquet ya se escribieron
    de forma atómica, así que se vacían los buffers y se sale con ``os._exit``.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()
    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    missing = {s: n for s, n in SCALES.items() if not output_path(data_dir, s).exists()}
    for scale in SCALES:
        if scale not in missing:
            print(f"[skip] {output_path(data_dir, scale)} ya existe.")
    if not missing:
        print("Todas las muestras existen; no se descarga nada.")
        return 0

    n_max = max(missing.values())
    print(f"Descargando {n_max:,} reseñas de '{DATASET_NAME}' (streaming, seed={SEED})...")
    texts, labels = stream_samples(n_max)

    for scale, n in sorted(missing.items(), key=lambda kv: kv[1]):
        path = output_path(data_dir, scale)
        write_parquet(path, texts[:n], labels[:n])
        print(f"[ok] {path} ({n:,} documentos)")

    # Solo en esta rama (hubo streaming) se evita el teardown normal del intérprete.
    hard_exit(0)
    return 0  # no se alcanza; se conserva por el tipo de retorno


if __name__ == "__main__":
    sys.exit(main())
