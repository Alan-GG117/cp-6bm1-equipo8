#!/usr/bin/env python3
"""Valida una escala completa de V2 contra V1 con ``np.allclose``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
from distributed import Client, LocalCluster  # noqa: E402

from src.v1_sequential.pipeline import run_v1_pipeline  # noqa: E402
from src.v2_dask.pipeline import run_v2_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Compara matrices V1 y V2")
    parser.add_argument("path", type=Path, help="Parquet con columna text")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--partitions-per-worker", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=1000)
    args = parser.parse_args()

    if not args.path.exists():
        parser.error(f"no existe {args.path}")
    if args.workers < 1 or args.partitions_per_worker < 1:
        parser.error("workers y partitions-per-worker deben ser positivos")

    print("Ejecutando V1...")
    v1_matrix, v1_vocab, _ = run_v1_pipeline(str(args.path), top_k=args.top_k)
    print("Ejecutando V2...")
    with LocalCluster(
        n_workers=args.workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None,
    ) as cluster:
        with Client(cluster) as client:
            v2_matrix, v2_vocab, _ = run_v2_pipeline(
                str(args.path),
                top_k=args.top_k,
                npartitions=args.workers * args.partitions_per_worker,
                client=client,
            )

    same_vocab = v1_vocab == v2_vocab
    same_matrix = np.allclose(v1_matrix, v2_matrix, rtol=1e-5, atol=1e-6)
    max_error = float(np.max(np.abs(v1_matrix - v2_matrix))) if v1_matrix.size else 0.0
    print(f"Vocabulario identico: {same_vocab}")
    print(f"Matriz allclose: {same_matrix}")
    print(f"Error absoluto maximo: {max_error:.9g}")
    return 0 if same_vocab and same_matrix else 1


if __name__ == "__main__":
    raise SystemExit(main())
