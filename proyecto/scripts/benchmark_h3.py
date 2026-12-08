#!/usr/bin/env python3
"""Benchmark reproducible de V3 (GPU CuPy) con calentamiento y 5 repeticiones.

Exporta ``results/h3/benchmark_v3.json`` y ``results/h3/benchmark_v3.csv`` con
tiempos reales medidos en GPU (sincronizados), desviación estándar, uso de VRAM
y comparación contra V1 (y V2 si existe ``results/h2/benchmark_v2.json``).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.v1_sequential.pipeline import run_v1_pipeline  # noqa: E402
from src.v3_gpu.pipeline import (  # noqa: E402
    V3_STAGES,
    get_gpu_device_info,
    run_v3_pipeline,
)

DEFAULT_SCALES = ("50k", "150k", "300k")
EXTRA_METRICS: tuple[str, ...] = ("gpu_h2d", "gpu_kernel", "gpu_d2h", "peak_vram_mb")


def mean_std(values: list[float]) -> tuple[float, float]:
    """Devuelve media y desviación estándar muestral."""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values), std


def load_json_if_exists(path: Path) -> dict[str, Any]:
    """Carga ``results`` de un JSON previo si existe."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results")
    return results if isinstance(results, dict) else {}


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, float]:
    """Resume media y desviación estándar de cada etapa y total."""
    summary: dict[str, float] = {}
    for metric in V3_STAGES + EXTRA_METRICS + ("total",):
        mean, std = mean_std([run[metric] for run in runs])
        summary[f"{metric}_mean_s" if metric != "peak_vram_mb" else "peak_vram_mean_mb"] = mean
        summary[f"{metric}_std_s" if metric != "peak_vram_mb" else "peak_vram_std_mb"] = std
    return summary


def matrix_signature(matrix: np.ndarray, vocab: dict[str, int]) -> dict[str, Any]:
    """Firma compacta para verificar determinismo y equivalencia contra V1."""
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
    """Valida que la matriz generada en GPU coincida con la firma de H1."""
    for field in ("matrix_shape", "matrix_dtype", "nnz", "vocab_size", "vocab_head"):
        if field in v1 and signature[field] != v1[field]:
            raise AssertionError(
                f"V3 no coincide con V1 en {field}: {signature[field]!r} != {v1[field]!r}"
            )
    if signature["has_nan_or_inf"]:
        raise AssertionError("V3 produjo NaN o Inf")
    if "checksum_sum_f64" in v1 and not np.isclose(
        signature["checksum_sum_f64"],
        float(v1["checksum_sum_f64"]),
        rtol=1e-5,
        atol=1e-6,
    ):
        raise AssertionError(
            f"Checksum V3 ({signature['checksum_sum_f64']}) != V1 ({v1['checksum_sum_f64']})"
        )


def measure_local_v1_if_needed(
    data_path: Path, top_k: int, repeats: int
) -> dict[str, Any]:
    """Ejecuta V1 en el mismo entorno (p. ej. CPU de Colab) para comparación justa."""
    runs: list[dict[str, float]] = []
    sig: dict[str, Any] | None = None
    for rep in range(repeats):
        gc.collect()
        mat, voc, tim = run_v1_pipeline(str(data_path), top_k=top_k)
        if sig is None:
            sig = matrix_signature(mat, voc)
        runs.append(tim)
        print(f"    [V1 local] rep {rep + 1}/{repeats}: total={tim['total']:.3f}s", flush=True)
        del mat, voc
    assert sig is not None
    summary: dict[str, float] = {}
    for stage in ("load", "tokenize", "vocab", "tfidf", "total"):
        m, s = mean_std([r[stage] for r in runs])
        summary[f"{stage}_mean_s"] = m
        summary[f"{stage}_std_s"] = s
    return {"summary": summary, **sig}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Escribe tabla resumen en CSV."""
    if not rows:
        return
    fields = [
        "scale",
        "n_docs",
        "gpu_name",
        "gpu_sms",
        "repeats",
        "v1_ref_total_mean_s",
        "v1_ref_tfidf_mean_s",
        "v1_local_total_mean_s",
        "v1_local_tfidf_mean_s",
        "load_mean_s",
        "load_std_s",
        "tokenize_mean_s",
        "tokenize_std_s",
        "vocab_mean_s",
        "vocab_std_s",
        "pack_csr_mean_s",
        "pack_csr_std_s",
        "gpu_tfidf_mean_s",
        "gpu_tfidf_std_s",
        "gpu_h2d_mean_s",
        "gpu_kernel_mean_s",
        "gpu_d2h_mean_s",
        "total_mean_s",
        "total_std_s",
        "peak_vram_mean_mb",
        "speedup_total_vs_v1_ref",
        "speedup_total_vs_v1_local",
        "speedup_tfidf_vs_v1_ref",
        "speedup_tfidf_vs_v1_local",
        "efficiency_sm_tfidf",
        "checksum_sum_f64",
        "nnz",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark H3: V3 GPU (CuPy)")
    parser.add_argument("--scales", nargs="+", default=list(DEFAULT_SCALES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument(
        "--measure-local-v1",
        action="store_true",
        help="Mide también V1 en la CPU local (Colab) además de leer benchmark_v1.json",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--v1-results",
        type=Path,
        default=PROJECT_ROOT / "results" / "h1" / "benchmark_v1.json",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "results" / "h3"
    )
    args = parser.parse_args()

    if args.repeats < 5:
        print("ADVERTENCIA: la rúbrica exige al menos 5 repeticiones.", file=sys.stderr)

    gpu_info = get_gpu_device_info()
    v1_baselines = load_json_if_exists(args.v1_results)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "version": "V3-gpu-cupy",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu": gpu_info,
        },
        "config": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "top_k": args.top_k,
            "scales": args.scales,
        },
        "results": {},
    }
    csv_rows: list[dict[str, Any]] = []

    print(
        f"GPU activa: {gpu_info['device_name']} | "
        f"SMs={gpu_info['multiprocessors']} | "
        f"VRAM={gpu_info['total_vram_mb']} MB | "
        f"CuPy={gpu_info['cupy_version']}",
        flush=True,
    )

    for scale in args.scales:
        data_path = args.data_dir / f"amazon_{scale}.parquet"
        if not data_path.exists():
            print(f"[skip] No existe {data_path}.", file=sys.stderr)
            continue

        print(f"\n=== Escala {scale} ===", flush=True)
        v1_ref = v1_baselines.get(scale)
        v1_local = (
            measure_local_v1_if_needed(data_path, args.top_k, args.repeats)
            if args.measure_local_v1 or v1_ref is None
            else None
        )
        reference_sig = v1_ref or v1_local
        assert reference_sig is not None

        # Calentamiento (JIT del kernel CUDA + inicialización del pool de memoria)
        for w in range(args.warmup):
            gc.collect()
            mat_w, voc_w, tim_w = run_v3_pipeline(str(data_path), top_k=args.top_k)
            check_against_v1(matrix_signature(mat_w, voc_w), reference_sig)
            print(f"  [warmup {w + 1}/{args.warmup}] total={tim_w['total']:.3f}s", flush=True)
            del mat_w, voc_w

        runs: list[dict[str, float]] = []
        signature: dict[str, Any] | None = None
        for rep in range(args.repeats):
            gc.collect()
            matrix, vocab, timings = run_v3_pipeline(str(data_path), top_k=args.top_k)
            current_sig = matrix_signature(matrix, vocab)
            check_against_v1(current_sig, reference_sig)
            if signature is not None and current_sig != signature:
                raise AssertionError("Las repeticiones de V3 no son deterministas")
            signature = current_sig
            runs.append(timings)
            print(
                f"  rep {rep + 1}/{args.repeats}: "
                f"total={timings['total']:.3f}s "
                f"(pack={timings['pack_csr']:.3f}s, gpu={timings['gpu_tfidf']:.4f}s)",
                flush=True,
            )
            del matrix, vocab

        assert signature is not None
        summary = summarize_runs(runs)
        sms = int(gpu_info["multiprocessors"])

        v1_ref_total = float(v1_ref["summary"]["total_mean_s"]) if v1_ref else None
        v1_ref_tfidf = float(v1_ref["summary"]["tfidf_mean_s"]) if v1_ref else None
        v1_loc_total = float(v1_local["summary"]["total_mean_s"]) if v1_local else None
        v1_loc_tfidf = float(v1_local["summary"]["tfidf_mean_s"]) if v1_local else None

        sp_total_ref = (v1_ref_total / summary["total_mean_s"]) if v1_ref_total else None
        sp_total_loc = (v1_loc_total / summary["total_mean_s"]) if v1_loc_total else None
        sp_tfidf_ref = (v1_ref_tfidf / summary["gpu_tfidf_mean_s"]) if v1_ref_tfidf else None
        sp_tfidf_loc = (v1_loc_tfidf / summary["gpu_tfidf_mean_s"]) if v1_loc_tfidf else None

        base_sp_tfidf = sp_tfidf_loc or sp_tfidf_ref or 0.0
        eff_sm_tfidf = base_sp_tfidf / sms if sms > 0 else 0.0

        entry = {
            "runs": runs,
            "summary": summary,
            "v1_ref_total_mean_s": v1_ref_total,
            "v1_ref_tfidf_mean_s": v1_ref_tfidf,
            "v1_local_total_mean_s": v1_loc_total,
            "v1_local_tfidf_mean_s": v1_loc_tfidf,
            "speedup_total_vs_v1_ref": sp_total_ref,
            "speedup_total_vs_v1_local": sp_total_loc,
            "speedup_tfidf_vs_v1_ref": sp_tfidf_ref,
            "speedup_tfidf_vs_v1_local": sp_tfidf_loc,
            "efficiency_sm_tfidf": eff_sm_tfidf,
            **signature,
        }
        report["results"][scale] = entry

        csv_rows.append(
            {
                "scale": scale,
                "n_docs": signature["matrix_shape"][0],
                "gpu_name": gpu_info["device_name"],
                "gpu_sms": sms,
                "repeats": args.repeats,
                "v1_ref_total_mean_s": v1_ref_total,
                "v1_ref_tfidf_mean_s": v1_ref_tfidf,
                "v1_local_total_mean_s": v1_loc_total,
                "v1_local_tfidf_mean_s": v1_loc_tfidf,
                **summary,
                "speedup_total_vs_v1_ref": sp_total_ref,
                "speedup_total_vs_v1_local": sp_total_loc,
                "speedup_tfidf_vs_v1_ref": sp_tfidf_ref,
                "speedup_tfidf_vs_v1_local": sp_tfidf_loc,
                "efficiency_sm_tfidf": eff_sm_tfidf,
                **signature,
            }
        )

        (args.out_dir / "benchmark_v3.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        write_csv(args.out_dir / "benchmark_v3.csv", csv_rows)

    if not report["results"]:
        print("No se ejecutó ninguna escala.", file=sys.stderr)
        return 1

    print(f"\nResultados reales guardados en {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())