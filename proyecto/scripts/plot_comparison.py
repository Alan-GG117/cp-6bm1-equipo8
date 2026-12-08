#!/usr/bin/env python3
"""Genera las gráficas comparativas V1 vs. V2 vs. V3 a partir de los CSV de H1, H2 y H3.

Entradas predeterminadas:

- ``results/h1/benchmark_v1.csv``  (V1 secuencial, Ryzen 7 6800H)
- ``results/h2/benchmark_v2.csv``  (V2 Dask, Ryzen 7 6800H)
- ``results/h3/benchmark_v3.csv``  (V3 GPU Tesla T4 y V1 local en la CPU de Colab)

Salidas en ``results/comparison/plots/`` (300 dpi):

- ``comp_end_to_end.png``: tiempo total por escala y versión.
- ``comp_tfidf_stage.png``: tiempo de la etapa TF-IDF por escala y versión.
- ``comp_v3_breakdown_300k.png``: desglose de V3 en la escala mayor.
- ``comp_memory_vram.png``: pico de RAM de V1, matriz ``float32`` y pico de VRAM de V3.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
DEFAULT_V1 = RESULTS / "h1" / "benchmark_v1.csv"
DEFAULT_V2 = RESULTS / "h2" / "benchmark_v2.csv"
DEFAULT_V3 = RESULTS / "h3" / "benchmark_v3.csv"
DEFAULT_OUTPUT = RESULTS / "comparison" / "plots"
DPI = 300
V2_WORKERS = 8

# Cada serie conserva su color en todas las figuras; la trama "//" marca el entorno Colab.
COLORS = {
    "v1_ryzen": "#257de0",
    "v2_ryzen": "#f47230",
    "v1_colab": "#00b894",
    "v3_total": "#f2a600",
    "v3_kernel": "#ee7fac",
}
NEUTRAL = "#9c9c9c"
NEUTRAL_LIGHT = "#cfcfcf"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
COLAB_HATCH = "//"
V3_CPU_STAGES = ("load", "tokenize", "vocab", "pack_csr")


@dataclass(frozen=True)
class Series:
    """Serie de barras: valores por escala y desviación estándar opcional."""

    key: str
    label: str
    means: list[float]
    stds: list[float] | None
    colab: bool


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    """Lee un CSV de resultados y valida que contenga las columnas necesarias."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de resultados: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Faltan columnas en {path.name}: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} no contiene resultados")
    return rows


@dataclass(frozen=True)
class Benchmarks:
    """Resultados de las tres versiones indexados por escala."""

    scales: list[str]
    v1: dict[str, dict[str, str]]
    v2: dict[str, dict[str, str]]
    v3: dict[str, dict[str, str]]

    def col(self, version: str, column: str) -> list[float]:
        """Devuelve una columna numérica de una versión en el orden de las escalas."""
        table = getattr(self, version)
        return [float(table[scale][column]) for scale in self.scales]


def load_benchmarks(v1_path: Path, v2_path: Path, v3_path: Path) -> Benchmarks:
    """Carga los tres CSV y verifica que V2 y V3 reproduzcan el checksum de V1."""
    v1_rows = read_csv(
        v1_path,
        {"scale", "n_docs", "total_mean_s", "total_std_s", "tfidf_mean_s", "tfidf_std_s",
         "peak_mem_mb", "matrix_mb", "vocab_size", "checksum_sum_f64"},
    )
    v2_rows = read_csv(
        v2_path,
        {"scale", "workers", "total_mean_s", "total_std_s", "tfidf_mean_s", "tfidf_std_s",
         "checksum_sum_f64", "nnz"},
    )
    v3_rows = read_csv(
        v3_path,
        {"scale", "n_docs", "v1_local_total_mean_s", "v1_local_tfidf_mean_s",
         *(f"{s}_mean_s" for s in V3_CPU_STAGES), "gpu_tfidf_mean_s", "gpu_tfidf_std_s",
         "gpu_h2d_mean_s", "gpu_kernel_mean_s", "gpu_d2h_mean_s", "total_mean_s",
         "total_std_s", "peak_vram_mean_mb", "checksum_sum_f64", "nnz"},
    )

    v1 = {row["scale"]: row for row in v1_rows}
    v2 = {row["scale"]: row for row in v2_rows if int(row["workers"]) == V2_WORKERS}
    v3 = {row["scale"]: row for row in v3_rows}
    scales = sorted(set(v1) & set(v2) & set(v3), key=lambda s: int(v1[s]["n_docs"]))
    if not scales:
        raise ValueError("No hay escalas comunes entre V1, V2 y V3")

    for scale in scales:
        reference = float(v1[scale]["checksum_sum_f64"])
        for name, table in (("V2", v2), ("V3", v3)):
            if abs(float(table[scale]["checksum_sum_f64"]) - reference) > 1e-6:
                raise ValueError(f"El checksum de {name} en {scale} no coincide con V1")
        if v2[scale]["nnz"] != v3[scale]["nnz"]:
            raise ValueError(f"nnz distinto entre V2 y V3 en {scale}")
    return Benchmarks(scales=scales, v1=v1, v2=v2, v3=v3)


def _configure_style() -> None:
    """Aplica una apariencia uniforme y legible para reporte."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": DPI,
            "font.size": 10.5,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "hatch.color": "white",
            "hatch.linewidth": 1.2,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    """Guarda y cierra una figura con fondo blanco."""
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _fmt_seconds(value: float) -> str:
    """Formatea segundos como ms por debajo de 1 s."""
    return f"{value * 1000:.0f} ms" if value < 1 else f"{value:.2f} s"


def _grouped_bars(
    ax: plt.Axes, scales: list[str], series: list[Series], *, log: bool = False
) -> list[list[float]]:
    """Dibuja barras agrupadas por escala y devuelve las posiciones x de cada serie."""
    width = 0.8 / len(series)
    positions: list[list[float]] = []
    for index, item in enumerate(series):
        xs = [i + (index - (len(series) - 1) / 2) * width for i in range(len(scales))]
        positions.append(xs)
        ax.bar(
            xs,
            item.means,
            width=width,
            yerr=item.stds,
            capsize=3,
            color=COLORS.get(item.key, NEUTRAL),
            hatch=COLAB_HATCH if item.colab else None,
            edgecolor="white",
            linewidth=1.5,
            error_kw={"ecolor": TEXT_SECONDARY, "lw": 1},
            label=item.label,
        )
        for x, value, std in zip(xs, item.means, item.stds or [0.0] * len(xs), strict=True):
            top = value * 1.12 if log else value + std
            ax.text(
                x, top, f" {_fmt_seconds(value)}", ha="center", va="bottom",
                fontsize=7.5, color=TEXT_PRIMARY, rotation=90,
            )
    ax.set_xticks(range(len(scales)), scales)
    ax.set_xlabel("Tamaño del corpus")
    ax.grid(axis="x", visible=False)
    return positions


def _environment_legend(ax: plt.Axes, **kwargs: object) -> None:
    """Agrega a la leyenda la clave de entorno (sólido = Ryzen, trama = Colab)."""
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Patch(facecolor=NEUTRAL, edgecolor="white", label="Sólido: Ryzen 7 6800H (WSL2)"),
        Patch(facecolor=NEUTRAL, edgecolor="white", hatch=COLAB_HATCH,
              label="Trama: Google Colab (CPU / T4)"),
    ]
    labels += [h.get_label() for h in handles[-2:]]
    ax.legend(handles, labels, **kwargs)


def plot_end_to_end(data: Benchmarks, output_dir: Path) -> Path:
    """Compara el tiempo total extremo a extremo de cada versión por escala."""
    series = [
        Series("v1_ryzen", "V1 secuencial (Ryzen)", data.col("v1", "total_mean_s"),
               data.col("v1", "total_std_s"), colab=False),
        Series("v2_ryzen", f"V2 Dask {V2_WORKERS} workers (Ryzen)",
               data.col("v2", "total_mean_s"), data.col("v2", "total_std_s"), colab=False),
        Series("v1_colab", "V1 local (CPU Colab, sin DE registrada)",
               data.col("v3", "v1_local_total_mean_s"), None, colab=True),
        Series("v3_total", "V3 GPU (Colab T4)", data.col("v3", "total_mean_s"),
               data.col("v3", "total_std_s"), colab=True),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    _grouped_bars(ax, data.scales, series)
    ax.set_ylim(0, max(max(s.means) for s in series) * 1.22)
    ax.set_ylabel("Tiempo total promedio (s)")
    ax.set_title("Tiempo extremo a extremo: V1 vs. V2 vs. V3 (media ± DE, 5 corridas)")
    _environment_legend(ax, loc="upper left", fontsize=9)
    return _save(fig, output_dir / "comp_end_to_end.png")


def plot_tfidf_stage(data: Benchmarks, output_dir: Path) -> Path:
    """Compara la etapa TF-IDF entre versiones con eje logarítmico."""
    v1_local = data.col("v3", "v1_local_tfidf_mean_s")
    v1_ryzen = data.col("v1", "tfidf_mean_s")
    v3_total = data.col("v3", "gpu_tfidf_mean_s")
    v3_kernel = data.col("v3", "gpu_kernel_mean_s")
    series = [
        Series("v1_colab", "V1 local (CPU Colab)", v1_local, None, colab=True),
        Series("v1_ryzen", "V1 secuencial (Ryzen)", v1_ryzen, data.col("v1", "tfidf_std_s"),
               colab=False),
        Series("v2_ryzen", f"V2 Dask {V2_WORKERS}w (Ryzen, incl. ensamblado)",
               data.col("v2", "tfidf_mean_s"), data.col("v2", "tfidf_std_s"), colab=False),
        Series("v3_total", "V3 GPU total (H2D + kernel + D2H)", v3_total,
               data.col("v3", "gpu_tfidf_std_s"), colab=True),
        Series("v3_kernel", "V3 GPU solo kernel", v3_kernel, None, colab=True),
    ]
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    _grouped_bars(ax, data.scales, series, log=True)
    ax.set_yscale("log")
    ax.set_ylim(min(v3_kernel) / 2, max(v1_local) * 80)
    ax.set_ylabel("Tiempo de la etapa TF-IDF (s, escala log)")
    ax.set_title("Etapa TF-IDF: CPU vs. GPU (media de 5 corridas)")

    big = data.scales[-1]
    notes = [
        f"Speedup TF-IDF en {big}:",
        f"  V3 total vs. V1 local: {v1_local[-1] / v3_total[-1]:.2f}×",
        f"  V3 total vs. V1 Ryzen: {v1_ryzen[-1] / v3_total[-1]:.2f}×",
        f"  Solo kernel vs. V1 local: {v1_local[-1] / v3_kernel[-1]:.1f}×",
        f"  Solo kernel vs. V1 Ryzen: {v1_ryzen[-1] / v3_kernel[-1]:.1f}×",
    ]
    ax.text(
        0.99, 0.97, "\n".join(notes), transform=ax.transAxes, ha="right", va="top",
        fontsize=9, color=TEXT_PRIMARY, family="monospace",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    _environment_legend(ax, loc="upper left", fontsize=8.5)
    return _save(fig, output_dir / "comp_tfidf_stage.png")


def _hbar_with_labels(
    ax: plt.Axes, labels: list[str], values: list[float], colors: list[str],
    total: float, unit_ms: bool,
) -> None:
    """Barras horizontales anotadas con valor absoluto y porcentaje del total."""
    ys = list(range(len(labels)))[::-1]
    ax.barh(ys, values, color=colors, edgecolor="white", linewidth=1.5, height=0.65)
    for y, value in zip(ys, values, strict=True):
        text = f"{value * 1000:.1f} ms" if unit_ms else f"{value:.2f} s"
        ax.text(
            value + total * 0.01, y, f"{text} ({100 * value / total:.1f}%)",
            va="center", ha="left", fontsize=9.5, color=TEXT_PRIMARY,
        )
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, max(values) * 1.45)
    ax.grid(axis="y", visible=False)


def plot_v3_breakdown(data: Benchmarks, output_dir: Path) -> Path:
    """Desglose de V3 en la escala mayor: etapas CPU vs. GPU e interior de gpu_tfidf."""
    scale = data.scales[-1]
    row = data.v3[scale]
    total = float(row["total_mean_s"])
    cpu = [float(row[f"{s}_mean_s"]) for s in V3_CPU_STAGES]
    gpu = float(row["gpu_tfidf_mean_s"])
    h2d, kernel, d2h = (float(row[f"gpu_{p}_mean_s"]) for p in ("h2d", "kernel", "d2h"))
    other = max(gpu - h2d - kernel - d2h, 0.0)
    matrix_bytes = int(row["n_docs"]) * int(data.v1[scale]["vocab_size"]) * 4
    bandwidth_gbs = matrix_bytes / d2h / 1e9

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    _hbar_with_labels(
        ax_l,
        [*(f"{s} (CPU)" for s in V3_CPU_STAGES), "gpu_tfidf (GPU)"],
        [*cpu, gpu],
        [NEUTRAL] * len(cpu) + [COLORS["v3_total"]],
        total,
        unit_ms=False,
    )
    ax_l.set_xlabel("Tiempo promedio (s)")
    ax_l.set_title(
        f"Tiempo total de V3 ({total:.2f} s): CPU {100 * sum(cpu) / total:.2f}% "
        f"| GPU {100 * gpu / total:.2f}%",
        fontsize=11.5,
    )

    _hbar_with_labels(
        ax_r,
        ["H2D (CSR → VRAM)", "Kernel (TF + DF + IDF)", "D2H (matriz → RAM)",
         "Otros (pool de memoria)"],
        [h2d, kernel, d2h, other],
        [NEUTRAL, COLORS["v3_kernel"], NEUTRAL, NEUTRAL_LIGHT],
        gpu,
        unit_ms=True,
    )
    ax_r.set_xlabel("Tiempo promedio (ms)")
    ax_r.xaxis.set_major_formatter(lambda x, _pos: f"{x * 1000:.0f}")
    ax_r.set_title(f"Interior de gpu_tfidf ({gpu * 1000:.1f} ms)", fontsize=11.5)
    ax_r.text(
        0.98, 0.04,
        f"D2H: {matrix_bytes / 1e9:.2f} GB a ≈{bandwidth_gbs:.2f} GB/s\n"
        f"D2H / kernel = {d2h / kernel:.1f}×",
        transform=ax_r.transAxes, ha="right", va="bottom", fontsize=9.5,
        color=TEXT_PRIMARY,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    fig.suptitle(f"Desglose de V3 en {scale} (Tesla T4, media de 5 corridas)",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    return _save(fig, output_dir / f"comp_v3_breakdown_{scale}.png")


def plot_memory(data: Benchmarks, output_dir: Path) -> Path:
    """Compara el pico de RAM de V1, la matriz float32 y el pico de VRAM de V3."""
    groups = [
        ("V1 pico de RAM (Ryzen)", data.col("v1", "peak_mem_mb"), COLORS["v1_ryzen"], None),
        ("Matriz TF-IDF float32", data.col("v1", "matrix_mb"), NEUTRAL, None),
        ("V3 pico de VRAM (T4)", data.col("v3", "peak_vram_mean_mb"), COLORS["v3_total"],
         COLAB_HATCH),
    ]
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    for index, (label, values, color, hatch) in enumerate(groups):
        xs = [i + (index - (len(groups) - 1) / 2) * width for i in range(len(data.scales))]
        ax.bar(xs, values, width=width, color=color, hatch=hatch, edgecolor="white",
               linewidth=1.5, label=label)
        for x, value in zip(xs, values, strict=True):
            ax.text(x, value + 20, f"{value:,.0f}", ha="center", va="bottom",
                    fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_xticks(range(len(data.scales)), data.scales)
    ax.set_xlabel("Tamaño del corpus")
    ax.set_ylabel("Memoria (MiB)")
    ax.set_title("Memoria: pico de RAM de V1 vs. pico de VRAM de V3")
    ax.set_ylim(0, max(max(v) for _, v, _, _ in groups) * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    return _save(fig, output_dir / "comp_memory_vram.png")


def generate_plots(v1_path: Path, v2_path: Path, v3_path: Path, output_dir: Path) -> list[Path]:
    """Genera las cuatro figuras comparativas."""
    data = load_benchmarks(v1_path, v2_path, v3_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    return [
        plot_end_to_end(data, output_dir),
        plot_tfidf_stage(data, output_dir),
        plot_v3_breakdown(data, output_dir),
        plot_memory(data, output_dir),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1)
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2)
    parser.add_argument("--v3", type=Path, default=DEFAULT_V3)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    for path in generate_plots(args.v1, args.v2, args.v3, args.output_dir):
        print(f"[ok] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
