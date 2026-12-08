#!/usr/bin/env python3
"""Valida una escala completa de V3 (GPU) contra V1 con ``np.allclose``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.v1_sequential.pipeline import run_v1_pipeline  # noqa: E402
from src.v3_gpu.pipeline import get_gpu_device_info, run_v3_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Compara matrices V1 y V3 (GPU)")
    parser.add_argument("path", type=Path, help="Parquet con columna text")
    parser.add_argument("--top-k", type=int, default=1000)
    args = parser.parse_args()

    if not args.path.exists():
        parser.error(f"no existe {args.path}")

    gpu_info = get_gpu_device_info()
    print(f"GPU detectada: {gpu_info['device_name']} ({gpu_info['total_vram_mb']} MB VRAM)")

    print("Ejecutando V1 (CPU secuencial)...")
    v1_matrix, v1_vocab, t_v1 = run_v1_pipeline(str(args.path), top_k=args.top_k)

    print("Ejecutando V3 (GPU CuPy)...")
    v3_matrix, v3_vocab, t_v3 = run_v3_pipeline(str(args.path), top_k=args.top_k)

    same_vocab = v1_vocab == v3_vocab
    same_matrix = np.allclose(v1_matrix, v3_matrix, rtol=1e-5, atol=1e-6)
    max_error = float(np.max(np.abs(v1_matrix - v3_matrix))) if v1_matrix.size else 0.0

    print(f"Vocabulario idéntico: {same_vocab}")
    print(f"Matriz allclose (rtol=1e-5, atol=1e-6): {same_matrix}")
    print(f"Error absoluto máximo: {max_error:.9g}")
    print(f"Tiempo V1 total: {t_v1['total']:.3f}s | Tiempo V3 total: {t_v3['total']:.3f}s")
    print(f"Etapa TF-IDF V1: {t_v1['tfidf']:.3f}s | Etapa GPU TF-IDF V3: {t_v3['gpu_tfidf']:.3f}s")
    return 0 if same_vocab and same_matrix else 1


if __name__ == "__main__":
    raise SystemExit(main()) 