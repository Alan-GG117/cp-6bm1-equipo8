#!/usr/bin/env python3
"""Benchmark reproducible de V2 y calculo de speedup/eficiencia frente a V1.

Usa las medias ya medidas por ``benchmark_h1.py`` como linea base. Por cada
escala y numero de workers crea un ``LocalCluster`` con procesos, ejecuta al
menos cinco repeticiones y escribe ``benchmark_v2.json`` y ``benchmark_v2.csv``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import dask  # noqa: E402
import numpy as np  # noqa: E402
from distributed import Client, LocalCluster  # noqa: E402

from src.v2_dask.pipeline import V2_STAGES, run_v2_pipeline  # noqa: E402

DEFAULT_SCALES = ("50k", "150k", "300k")
DEFAULT_WORKERS = (1, 2, 4, 8)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Devuelve media y desviacion estandar muestral."""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values), std


def load_v1_baselines(path: Path) -> dict[str, dict[str, Any]]:
    """Carga el JSON de H1 y valida que contenga resultados utilizables."""
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta primero scripts/benchmark_h1.py."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results")
    if not isinstance(results, dict) or not results:
        raise ValueError(f"{path} no contiene resultados de V1")
    return results


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, float]:
    """Resume los tiempos de V2 por etapa y total."""
    summary: dict[str, float] = {}
    for metric in V2_STAGES + ("total",):
        mean, std = mean_std([run[metric] for run in runs])
        summary[f"{metric}_mean_s"] = mean
        summary[f"{metric}_std_s"] = std
    return summary


def matrix_signature(matrix: np.ndarray, vocab: dict[str, int]) -> dict[str, Any]:
    """Crea una firma compacta para contrastar corridas y resultados de H1."""
    return {
        "matrix_shape": list(matrix.shape),
        "matrix_dtype": str(matrix.dtype),
        "checksum_sum_f64": float(matrix.sum(dtype=np.float64)),
        "nnz": int(np.count_nonzero(matrix)),
        "has_nan_or_inf": bool(not np.all(np.isfinite(matrix))),
        "vocab_size": len(vocab),
        "vocab_head": list(vocab)[:20],
    }


def check_against_v1(signature: dict[str, Any], v1: dict[str, Any]) -> None:
    """Falla si la firma de V2 difiere de la registrada para V1."""
    exact_fields = ("matrix_shape", "matrix_dtype", "nnz", "vocab_size", "vocab_head")
    for field in exact_fields:
        if field in v1 and signature[field] != v1[field]:
            raise AssertionError(
                f"V2 no coincide con V1 en {field}: "
                f"{signature[field]!r} != {v1[field]!r}"
            )
    if signature["has_nan_or_inf"]:
        raise AssertionError("V2 produjo NaN o Inf")
    if "checksum_sum_f64" in v1 and not np.isclose(
        signature["checksum_sum_f64"],
        float(v1["checksum_sum_f64"]),
        rtol=1e-5,
        atol=1e-6,
    ):
        raise AssertionError("El checksum de V2 no coincide con V1")


def benchmark_configuration(
    path: Path,
    workers: int,
    partitions_per_worker: int,
    repeats: int,
    top_k: int,
    v1: dict[str, Any],
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Mide una configuracion manteniendo el cluster fuera del cronometraje."""
    runs: list[dict[str, float]] = []
    signature: dict[str, Any] | None = None
    with LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None,
    ) as cluster:
        with Client(cluster) as client:
            client.wait_for_workers(workers)
            for repetition in range(repeats):
                gc.collect()
                matrix, vocab, timings = run_v2_pipeline(
                    str(path),
                    top_k=top_k,
                    npartitions=workers * partitions_per_worker,
                    client=client,
                )
                current_signature = matrix_signature(matrix, vocab)
                check_against_v1(current_signature, v1)
                if signature is not None and current_signature != signature:
                    raise AssertionError("Las repeticiones de V2 no son deterministas")
                signature = current_signature
                runs.append(timings)
                print(
                    f"      rep {repetition + 1}/{repeats}: "
                    f"total={timings['total']:.3f}s",
                    flush=True,
                )
                del matrix, vocab
    gc.collect()
    assert signature is not None
    return runs, signature


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Escribe una fila por escala y numero de workers."""
    if not rows:
        return
    fields = [
        "scale",
        "n_docs",
        "workers",
        "threads_per_worker",
        "npartitions",
        "repeats",
        "v1_total_mean_s",
    ]
    fields += [f"{metric}_{suffix}" for metric in V2_STAGES + ("total",) for suffix in ("mean_s", "std_s")]
    fields += ["speedup", "efficiency", "checksum_sum_f64", "nnz"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark H2: V2 Dask vs V1")
    parser.add_argument("--scales", nargs="+", default=list(DEFAULT_SCALES))
    parser.add_argument("--workers", nargs="+", type=int, default=list(DEFAULT_WORKERS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--partitions-per-worker", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--v1-results",
        type=Path,
        default=PROJECT_ROOT / "results" / "h1" / "benchmark_v1.json",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "results" / "h2"
    )
    args = parser.parse_args()

    if args.repeats < 5:
        print("ADVERTENCIA: la rubrica exige al menos 5 repeticiones.", file=sys.stderr)
    if any(workers < 1 for workers in args.workers):
        parser.error("todos los valores de --workers deben ser positivos")
    if args.partitions_per_worker < 1:
        parser.error("--partitions-per-worker debe ser positivo")

    baselines = load_v1_baselines(args.v1_results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "version": "V2-dask-map-reduce",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "dask": dask.__version__,
            "platform": platform.platform(),
        },
        "config": {
            "repeats": args.repeats,
            "top_k": args.top_k,
            "partitions_per_worker": args.partitions_per_worker,
            "scales": args.scales,
            "workers": args.workers,
        },
        "results": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for scale in args.scales:
        data_path = args.data_dir / f"amazon_{scale}.parquet"
        if scale not in baselines:
            print(f"[skip] V1 no contiene la escala {scale}.", file=sys.stderr)
            continue
        if not data_path.exists():
            print(f"[skip] No existe {data_path}.", file=sys.stderr)
            continue

        v1 = baselines[scale]
        v1_total = float(v1["summary"]["total_mean_s"])
        scale_results: dict[str, Any] = {}
        print(f"\n=== Escala {scale} ===", flush=True)

        for workers in args.workers:
            print(f"  workers={workers}", flush=True)
            runs, signature = benchmark_configuration(
                data_path,
                workers,
                args.partitions_per_worker,
                args.repeats,
                args.top_k,
                v1,
            )
            summary = summarize_runs(runs)
            speedup = v1_total / summary["total_mean_s"]
            efficiency = speedup / workers
            entry = {
                "workers": workers,
                "threads_per_worker": 1,
                "npartitions": workers * args.partitions_per_worker,
                "runs": runs,
                "summary": summary,
                "v1_total_mean_s": v1_total,
                "speedup": speedup,
                "efficiency": efficiency,
                **signature,
            }
            scale_results[str(workers)] = entry
            csv_rows.append(
                {
                    "scale": scale,
                    "n_docs": signature["matrix_shape"][0],
                    "workers": workers,
                    "threads_per_worker": 1,
                    "npartitions": workers * args.partitions_per_worker,
                    "repeats": args.repeats,
                    "v1_total_mean_s": v1_total,
                    **summary,
                    "speedup": speedup,
                    "efficiency": efficiency,
                    **signature,
                }
            )
            print(f"    speedup={speedup:.3f} eficiencia={efficiency:.3f}")

            report["results"][scale] = scale_results
            (args.out_dir / "benchmark_v2.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            write_csv(args.out_dir / "benchmark_v2.csv", csv_rows)

    if not report["results"]:
        print("No se ejecuto ninguna configuracion.", file=sys.stderr)
        return 1
    print(f"\nResultados guardados en {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
