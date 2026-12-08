#!/usr/bin/env python3
"""Genera las graficas de resultados de H1 a partir de benchmark_v1.csv.

Salidas predeterminadas en ``results/h1/plots/``:

- ``h1_escalabilidad_tiempo.png``
- ``h1_distribucion_etapas.png``
- ``h1_consumo_memoria.png``
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "results" / "h1" / "benchmark_v1.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "h1" / "plots"
STAGES = ("load", "tokenize", "vocab", "tfidf")
STAGE_LABELS = {
    "load": "Carga",
    "tokenize": "Tokenización",
    "vocab": "Vocabulario",
    "tfidf": "TF-IDF",
}
STAGE_COLORS = {
    "load": "#4C78A8",
    "tokenize": "#F58518",
    "vocab": "#54A24B",
    "tfidf": "#E45756",
}


@dataclass(frozen=True)
class BenchmarkRow:
    """Métricas de una escala del benchmark V1."""

    scale: str
    n_docs: int
    total_mean_s: float
    total_std_s: float
    peak_mem_mb: float
    matrix_mb: float
    stage_pct: dict[str, float]


def load_benchmark(path: Path) -> list[BenchmarkRow]:
    """Carga y valida el CSV generado por ``benchmark_h1.py``."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el benchmark H1: {path}")

    required = {
        "scale",
        "n_docs",
        "total_mean_s",
        "total_std_s",
        "peak_mem_mb",
        "matrix_mb",
        *(f"{stage}_pct" for stage in STAGES),
    }
    rows: list[BenchmarkRow] = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Faltan columnas en {path.name}: {sorted(missing)}")
        for raw in reader:
            row = BenchmarkRow(
                scale=raw["scale"],
                n_docs=int(raw["n_docs"]),
                total_mean_s=float(raw["total_mean_s"]),
                total_std_s=float(raw["total_std_s"]),
                peak_mem_mb=float(raw["peak_mem_mb"]),
                matrix_mb=float(raw["matrix_mb"]),
                stage_pct={stage: float(raw[f"{stage}_pct"]) for stage in STAGES},
            )
            if row.n_docs <= 0 or row.total_mean_s < 0 or row.peak_mem_mb < 0:
                raise ValueError(f"Fila inválida para la escala {row.scale}")
            if abs(sum(row.stage_pct.values()) - 100.0) > 0.2:
                raise ValueError(
                    f"Los porcentajes de {row.scale} no suman 100%: "
                    f"{sum(row.stage_pct.values()):.3f}%"
                )
            rows.append(row)

    if not rows:
        raise ValueError(f"{path} no contiene resultados")
    return sorted(rows, key=lambda row: row.n_docs)


def _configure_style() -> None:
    """Aplica una apariencia uniforme y legible para reporte."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "font.size": 10.5,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    """Guarda y cierra una figura con márgenes aptos para el reporte."""
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_scalability(rows: list[BenchmarkRow], output_dir: Path) -> Path:
    """Grafica tiempo promedio con desviación estándar contra documentos."""
    docs = [row.n_docs for row in rows]
    means = [row.total_mean_s for row in rows]
    stds = [row.total_std_s for row in rows]
    linear = [means[0] * n_docs / docs[0] for n_docs in docs]

    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    ax.errorbar(
        docs,
        means,
        yerr=stds,
        color="#235789",
        marker="o",
        markersize=7,
        linewidth=2.2,
        capsize=5,
        label="V1 medida (media ± DE)",
    )
    ax.plot(
        docs,
        linear,
        color="#888888",
        linestyle="--",
        linewidth=1.6,
        label="Referencia lineal desde 50k",
    )
    for x, y in zip(docs, means, strict=True):
        ax.annotate(
            f"{y:.2f} s",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Escalabilidad temporal de V1 secuencial")
    ax.set_xlabel("Número de documentos")
    ax.set_ylabel("Tiempo total promedio (s)")
    ax.set_xticks(docs, [row.scale for row in rows])
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    return _save(fig, output_dir / "h1_escalabilidad_tiempo.png")


def plot_stage_distribution(rows: list[BenchmarkRow], output_dir: Path) -> Path:
    """Grafica la distribución porcentual del tiempo por etapa."""
    labels = [row.scale for row in rows]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    bottom = [0.0] * len(rows)

    for stage in STAGES:
        values = [row.stage_pct[stage] for row in rows]
        bars = ax.bar(
            labels,
            values,
            bottom=bottom,
            color=STAGE_COLORS[stage],
            edgecolor="white",
            linewidth=0.8,
            label=STAGE_LABELS[stage],
        )
        for bar, value, base in zip(bars, values, bottom, strict=True):
            if value >= 6:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottom = [base + value for base, value in zip(bottom, values, strict=True)]

    ax.set_title("Distribución del tiempo de V1 por etapa")
    ax.set_xlabel("Tamaño del corpus")
    ax.set_ylabel("Porcentaje del tiempo total")
    ax.set_ylim(0, 100)
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", visible=False)
    return _save(fig, output_dir / "h1_distribucion_etapas.png")


def plot_memory(rows: list[BenchmarkRow], output_dir: Path) -> Path:
    """Grafica el pico de RAM y el tamaño de la matriz contra documentos."""
    docs = [row.n_docs for row in rows]
    peaks = [row.peak_mem_mb for row in rows]
    matrices = [row.matrix_mb for row in rows]

    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    ax.plot(
        docs,
        peaks,
        color="#8F2D56",
        marker="o",
        markersize=7,
        linewidth=2.2,
        label="Pico total medido",
    )
    ax.plot(
        docs,
        matrices,
        color="#2A9D8F",
        marker="s",
        markersize=6,
        linewidth=1.8,
        linestyle="--",
        label="Tamaño de la matriz TF-IDF",
    )
    ax.fill_between(docs, matrices, peaks, color="#8F2D56", alpha=0.08)
    for x, y in zip(docs, peaks, strict=True):
        ax.annotate(
            f"{y:,.0f} MB",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Consumo de memoria de V1 secuencial")
    ax.set_xlabel("Número de documentos")
    ax.set_ylabel("Memoria (MB)")
    ax.set_xticks(docs, [row.scale for row in rows])
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    return _save(fig, output_dir / "h1_consumo_memoria.png")


def generate_plots(input_path: Path, output_dir: Path) -> list[Path]:
    """Genera las tres figuras obligatorias de H1."""
    rows = load_benchmark(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    return [
        plot_scalability(rows, output_dir),
        plot_stage_distribution(rows, output_dir),
        plot_memory(rows, output_dir),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    for path in generate_plots(args.input, args.output_dir):
        print(f"[ok] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
