#!/usr/bin/env python3
"""Benchmark y perfilado de V1 (secuencial) para el hito H1.

Por escala (50k, 150k, 300k):
    * 5 repeticiones cronometradas (``gc.collect()`` entre corridas) con tiempo
      total y por etapa -> media y desviación estándar muestral.
    * 1 corrida dedicada con ``cProfile`` -> ``profile_<escala>.prof`` + ``.txt``
      (Top-20 por cumtime y tottime).
    * 1 corrida dedicada con ``tracemalloc`` -> pico de RAM en MB.
Las corridas de perfilado van aparte para no distorsionar los tiempos.

Salida: ``results/h1/benchmark_v1.json`` y ``results/h1/benchmark_v1.csv``.

Uso:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python scripts/benchmark_h1.py
"""

from __future__ import annotations

import os
import sys

# --- Verificación obligatoria ANTES de importar NumPy -----------------------
REQUIRED_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
OPTIONAL_ENV = ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_bad = [v for v in REQUIRED_ENV if os.environ.get(v) != "1"]
if _bad:
    sys.exit(
        "ERROR: V1 debe ser estrictamente secuencial. Exporta "
        + " ".join(f"{v}=1" for v in REQUIRED_ENV + OPTIONAL_ENV)
        + f" (faltan/incorrectas: {', '.join(_bad)})."
    )
for _v in OPTIONAL_ENV:
    if os.environ.get(_v) != "1":
        print(f"ADVERTENCIA: {_v} no está fijada a 1.", file=sys.stderr)

import argparse  # noqa: E402
import cProfile  # noqa: E402
import csv  # noqa: E402
import gc  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import pstats  # noqa: E402
import statistics  # noqa: E402
import tracemalloc  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.v1_sequential.pipeline import STAGES, run_v1_pipeline  # noqa: E402

DEFAULT_SCALES = ("50k", "150k", "300k")
METRICS = STAGES + ("total",)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Media y desviación estándar muestral (ddof=1)."""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values), std


def timed_runs(path: Path, repeats: int, top_k: int) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Ejecuta ``repeats`` corridas cronometradas; devuelve tiempos e info de la matriz."""
    runs: list[dict[str, float]] = []
    info: dict[str, Any] = {}
    for r in range(repeats):
        gc.collect()
        matrix, vocab, timings = run_v1_pipeline(str(path), top_k=top_k)
        runs.append(timings)
        if r == 0:
            info = {
                "n_docs": int(matrix.shape[0]),
                "vocab_size": len(vocab),
                "matrix_shape": list(matrix.shape),
                "matrix_dtype": str(matrix.dtype),
                "matrix_mb": matrix.nbytes / 2**20,
                "checksum_sum_f64": float(matrix.sum(dtype=np.float64)),
                "nnz": int(np.count_nonzero(matrix)),
                "has_nan_or_inf": bool(not np.all(np.isfinite(matrix))),
                "vocab_head": list(vocab)[:20],
            }
        print(f"    rep {r + 1}/{repeats}: total={timings['total']:.3f}s "
              + " ".join(f"{s}={timings[s]:.3f}" for s in STAGES), flush=True)
        del matrix, vocab
    gc.collect()
    return runs, info


def profile_run(path: Path, top_k: int, out_dir: Path, scale: str) -> None:
    """Corrida dedicada con cProfile: guarda ``.prof`` y resumen Top-20 ``.txt``."""
    gc.collect()
    prof_path = out_dir / f"profile_{scale}.prof"
    txt_path = out_dir / f"profile_{scale}.txt"
    profiler = cProfile.Profile()
    profiler.enable()
    result = run_v1_pipeline(str(path), top_k=top_k)
    profiler.disable()
    del result
    profiler.dump_stats(str(prof_path))

    buf = io.StringIO()
    for key in ("cumulative", "tottime"):
        buf.write(f"===== Top-20 por {key} — escala {scale} =====\n")
        pstats.Stats(profiler, stream=buf).strip_dirs().sort_stats(key).print_stats(20)
        buf.write("\n")
    txt_path.write_text(buf.getvalue(), encoding="utf-8")
    del profiler
    gc.collect()
    print(f"    cProfile -> {prof_path.name}, {txt_path.name}", flush=True)


def memory_run(path: Path, top_k: int) -> float:
    """Corrida dedicada con tracemalloc; devuelve el pico de memoria en MB."""
    gc.collect()
    tracemalloc.start()
    result = run_v1_pipeline(str(path), top_k=top_k)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    gc.collect()
    peak_mb = peak / 2**20
    print(f"    tracemalloc pico = {peak_mb:.1f} MB", flush=True)
    return peak_mb


def summarize(runs: list[dict[str, float]]) -> dict[str, Any]:
    """Media, desviación estándar y porcentaje del total por etapa."""
    summary: dict[str, Any] = {}
    for m in METRICS:
        mu, sd = mean_std([r[m] for r in runs])
        summary[f"{m}_mean_s"] = mu
        summary[f"{m}_std_s"] = sd
    total = summary["total_mean_s"]
    for s in STAGES:
        summary[f"{s}_pct"] = 100.0 * summary[f"{s}_mean_s"] / total if total > 0 else 0.0
    return summary


def environment_info() -> dict[str, Any]:
    """Metadatos de reproducibilidad."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "thread_env": {v: os.environ.get(v) for v in REQUIRED_ENV + OPTIONAL_ENV},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Exporta una fila por escala."""
    fields = ["scale", "n_docs", "vocab_size", "repeats"]
    fields += [f"{m}_{k}" for m in METRICS for k in ("mean_s", "std_s")]
    fields += [f"{s}_pct" for s in STAGES]
    fields += ["peak_mem_mb", "matrix_mb", "checksum_sum_f64"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark V1 (H1)")
    parser.add_argument("--scales", nargs="+", default=list(DEFAULT_SCALES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "h1")
    parser.add_argument("--no-profile", action="store_true", help="Omite cProfile")
    parser.add_argument("--no-memory", action="store_true", help="Omite tracemalloc")
    args = parser.parse_args()

    if args.repeats < 5:
        print("ADVERTENCIA: el protocolo exige al menos 5 repeticiones.", file=sys.stderr)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "version": "V1-secuencial",
        "environment": environment_info(),
        "config": {"repeats": args.repeats, "top_k": args.top_k, "scales": args.scales},
        "results": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for scale in args.scales:
        path = args.data_dir / f"amazon_{scale}.parquet"
        if not path.exists():
            print(f"[skip] {path} no existe (ejecuta scripts/prepare_data.py).", file=sys.stderr)
            continue
        print(f"\n=== Escala {scale} ({path.name}) ===", flush=True)

        runs, info = timed_runs(path, args.repeats, args.top_k)
        summary = summarize(runs)
        if not args.no_profile:
            profile_run(path, args.top_k, args.out_dir, scale)
        peak_mb = None if args.no_memory else memory_run(path, args.top_k)

        entry = {**info, "repeats": args.repeats, "runs": runs, "summary": summary,
                 "peak_mem_mb": peak_mb}
        report["results"][scale] = entry
        csv_rows.append({"scale": scale, **info, "repeats": args.repeats, **summary,
                         "peak_mem_mb": peak_mb})

        print("    desglose: " + ", ".join(
            f"{s}={summary[f'{s}_mean_s']:.3f}±{summary[f'{s}_std_s']:.3f}s "
            f"({summary[f'{s}_pct']:.1f}%)" for s in STAGES), flush=True)
        print(f"    total = {summary['total_mean_s']:.3f} ± {summary['total_std_s']:.3f} s")

        # Guardado incremental: si una escala falla, las anteriores quedan registradas.
        (args.out_dir / "benchmark_v1.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        write_csv(args.out_dir / "benchmark_v1.csv", csv_rows)

    if not report["results"]:
        print("No se ejecutó ninguna escala.", file=sys.stderr)
        return 1
    print(f"\nResultados en {args.out_dir}/benchmark_v1.json y benchmark_v1.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
