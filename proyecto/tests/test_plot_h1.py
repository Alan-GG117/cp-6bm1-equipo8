"""Pruebas del generador de gráficas H1."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_h1.py"
SPEC = importlib.util.spec_from_file_location("plot_h1", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
plot_h1 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = plot_h1
SPEC.loader.exec_module(plot_h1)


def test_generate_plots_from_benchmark_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "benchmark_v1.csv"
    fields = [
        "scale",
        "n_docs",
        "total_mean_s",
        "total_std_s",
        "peak_mem_mb",
        "matrix_mb",
        "load_pct",
        "tokenize_pct",
        "vocab_pct",
        "tfidf_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "scale": "50k",
                    "n_docs": 50_000,
                    "total_mean_s": 1.5,
                    "total_std_s": 0.1,
                    "peak_mem_mb": 300,
                    "matrix_mb": 190,
                    "load_pct": 10,
                    "tokenize_pct": 30,
                    "vocab_pct": 25,
                    "tfidf_pct": 35,
                },
                {
                    "scale": "100k",
                    "n_docs": 100_000,
                    "total_mean_s": 3.0,
                    "total_std_s": 0.2,
                    "peak_mem_mb": 600,
                    "matrix_mb": 380,
                    "load_pct": 5,
                    "tokenize_pct": 35,
                    "vocab_pct": 25,
                    "tfidf_pct": 35,
                },
            ]
        )

    outputs = plot_h1.generate_plots(csv_path, tmp_path / "plots")
    assert len(outputs) == 3
    assert all(path.exists() and path.stat().st_size > 10_000 for path in outputs)
