#!/usr/bin/env python3
"""Genera las gráficas de resultados de H2 a partir de benchmark_v2.csv.

Salidas predeterminadas en ``results/h2/plots/`` (300 dpi):

- ``h2_speedup.png``: speedup absoluto T_V1 / T_p contra workers.
- ``h2_efficiency.png``: eficiencia E_p = S_p / p contra workers.
- ``h2_karp_flatt.png``: fracción serial experimental (absoluta y relativa).
- ``h2_stages_300k.png``: tiempo por etapa en 300k para cada número de workers.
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
DEFAULT_INPUT = PROJECT_ROOT / "results" / "h2" / "benchmark_v2.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "h2" / "plots"
DPI = 300

# Techo de Amdahl para p = 8 calculado en H1 con f_s = 0.0286 (docs/foster_design.md).
AMDAHL_H1_CEILING = 6.67

STAGES = ("load", "map", "reduce_vocab", "tfidf")
STAGE_LABELS = {
    "load": "Carga",
    "map": "Map\n(tokenización + conteo)",
    "reduce_vocab": "Reduce\n+ vocabulario",
    "tfidf": "TF-IDF\n+ ensamblado",
}
# Paleta categórica validada (slots 1-3) para escalas; rampa secuencial para p.
SCALE_COLORS = ("#257de0", "#f47230", "#00b894")
SCALE_MARKERS = ("o", "s", "D")
WORKER_COLORS = ("#9dc8f7", "#519ced", "#2370cd", "#0e3d7e")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"


@dataclass(frozen=True)
class BenchmarkRow:
    """Métricas de una configuración (escala, workers) del benchmark V2."""

    scale: str
    n_docs: int
    workers: int
    v1_total_mean_s: float
    total_mean_s: float
    total_std_s: float
    stage_mean: dict[str, float]
    stage_std: dict[str, float]

    @property
    def speedup(self) -> float:
        """Speedup absoluto respecto a V1."""
        return self.v1_total_mean_s / self.total_mean_s

    @property
    def efficiency(self) -> float:
        """Eficiencia absoluta S_p / p."""
        return self.speedup / self.workers


def karp_flatt(speedup: float, workers: int) -> float:
    """Fracción serial experimental e = (1/S - 1/p) / (1 - 1/p), definida para p > 1."""
    if workers <= 1:
        raise ValueError("Karp-Flatt solo está definido para p > 1")
    return (1.0 / speedup - 1.0 / workers) / (1.0 - 1.0 / workers)


def load_benchmark(path: Path) -> list[BenchmarkRow]:
    """Carga y valida el CSV generado por ``benchmark_h2.py``."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el benchmark H2: {path}")

    required = {
        "scale",
        "n_docs",
        "workers",
        "v1_total_mean_s",
        "total_mean_s",
        "total_std_s",
        *(f"{stage}_mean_s" for stage in STAGES),
        *(f"{stage}_std_s" for stage in STAGES),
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
                workers=int(raw["workers"]),
                v1_total_mean_s=float(raw["v1_total_mean_s"]),
                total_mean_s=float(raw["total_mean_s"]),
                total_std_s=float(raw["total_std_s"]),
                stage_mean={s: float(raw[f"{s}_mean_s"]) for s in STAGES},
                stage_std={s: float(raw[f"{s}_std_s"]) for s in STAGES},
            )
            if row.workers <= 0 or row.total_mean_s <= 0 or row.v1_total_mean_s <= 0:
                raise ValueError(f"Fila inválida: {row.scale}, p={row.workers}")
            rows.append(row)

    if not rows:
        raise ValueError(f"{path} no contiene resultados")
    return sorted(rows, key=lambda row: (row.n_docs, row.workers))


def group_by_scale(rows: list[BenchmarkRow]) -> dict[str, list[BenchmarkRow]]:
    """Agrupa filas por escala conservando el orden por tamaño y workers."""
    groups: dict[str, list[BenchmarkRow]] = {}
    for row in rows:
        groups.setdefault(row.scale, []).append(row)
    return groups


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
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    """Guarda y cierra una figura con fondo blanco."""
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _workers_axis(ax: plt.Axes, workers: list[int]) -> None:
    """Configura el eje x con los valores discretos de p."""
    ax.set_xticks(workers, [str(p) for p in workers])
    ax.set_xlabel("Número de workers (p)")
    ax.grid(axis="x", visible=False)


def plot_speedup(groups: dict[str, list[BenchmarkRow]], output_dir: Path) -> Path:
    """Grafica speedup absoluto contra workers con referencias ideal y de Amdahl."""
    workers = sorted({row.workers for rows in groups.values() for row in rows})
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.plot(
        workers, workers, color=TEXT_SECONDARY, linestyle=":", linewidth=1.6,
        label="Speedup ideal (S = p)",
    )
    ax.axhline(
        AMDAHL_H1_CEILING, color=TEXT_SECONDARY, linestyle="--", linewidth=1.4,
        label=f"Techo de Amdahl H1 en p=8 ({AMDAHL_H1_CEILING:.2f}×)",
    )
    ax.axhline(1.0, color="#bbbbbb", linewidth=1.0)
    for (scale, rows), color, marker in zip(
        groups.items(), SCALE_COLORS, SCALE_MARKERS, strict=False
    ):
        ps = [row.workers for row in rows]
        ss = [row.speedup for row in rows]
        ax.plot(ps, ss, color=color, marker=marker, markersize=8, linewidth=2, label=scale)
    last = list(groups.values())[-1][-1]
    ax.annotate(
        f"{last.speedup:.2f}× ({last.scale}, p={last.workers})",
        (last.workers, last.speedup),
        xytext=(-8, 12),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        color=TEXT_PRIMARY,
    )
    ax.set_title("Speedup absoluto de V2 (Dask) respecto a V1")
    ax.set_ylabel("Speedup  $T_{V1} / T_p$")
    ax.set_ylim(0, max(workers) + 0.5)
    _workers_axis(ax, workers)
    ax.legend(loc="upper left")
    return _save(fig, output_dir / "h2_speedup.png")


def plot_efficiency(groups: dict[str, list[BenchmarkRow]], output_dir: Path) -> Path:
    """Grafica eficiencia E_p = S_p / p contra workers."""
    workers = sorted({row.workers for rows in groups.values() for row in rows})
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.axhline(1.0, color=TEXT_SECONDARY, linestyle=":", linewidth=1.6, label="Eficiencia ideal")
    for (scale, rows), color, marker in zip(
        groups.items(), SCALE_COLORS, SCALE_MARKERS, strict=False
    ):
        ax.plot(
            [row.workers for row in rows],
            [row.efficiency for row in rows],
            color=color, marker=marker, markersize=8, linewidth=2, label=scale,
        )
    ax.set_title("Eficiencia de V2 (Dask)")
    ax.set_ylabel("Eficiencia  $E_p = S_p / p$")
    ax.set_ylim(0, 1.1)
    _workers_axis(ax, workers)
    ax.legend(loc="upper right")
    return _save(fig, output_dir / "h2_efficiency.png")


def plot_karp_flatt(groups: dict[str, list[BenchmarkRow]], output_dir: Path) -> Path:
    """Grafica la métrica de Karp-Flatt absoluta (vs V1) y relativa (vs V2 con p=1)."""
    fig, (ax_abs, ax_rel) = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    workers: list[int] = []
    for (scale, rows), color, marker in zip(
        groups.items(), SCALE_COLORS, SCALE_MARKERS, strict=False
    ):
        base = next((row for row in rows if row.workers == 1), None)
        multi = [row for row in rows if row.workers > 1]
        ps = [row.workers for row in multi]
        workers = sorted(set(workers) | set(ps))
        e_abs = [karp_flatt(row.speedup, row.workers) for row in multi]
        style = {"color": color, "marker": marker, "markersize": 8, "linewidth": 2}
        ax_abs.plot(ps, e_abs, label=scale, **style)
        if base is not None:
            e_rel = [
                karp_flatt(base.total_mean_s / row.total_mean_s, row.workers)
                for row in multi
            ]
            ax_rel.plot(ps, e_rel, label=scale, **style)
            if scale == list(groups)[-1]:
                for p, e in zip(ps, e_rel, strict=True):
                    ax_rel.annotate(
                        f"{e:.3f}", (p, e), xytext=(0, -12), textcoords="offset points",
                        ha="center", va="top", fontsize=9, color=TEXT_PRIMARY,
                    )
        if scale == list(groups)[-1]:
            for p, e in zip(ps, e_abs, strict=True):
                # En p=2 la curva de 50k queda justo encima; ahí la etiqueta va abajo.
                above = p != ps[0]
                ax_abs.annotate(
                    f"{e:.3f}", (p, e), xytext=(0, 12 if above else -12),
                    textcoords="offset points", ha="center",
                    va="bottom" if above else "top", fontsize=9, color=TEXT_PRIMARY,
                )

    ax_abs.set_title("e absoluto ($S_p = T_{V1} / T_p$)")
    ax_rel.set_title("e relativo ($S_p = T_1^{V2} / T_p$)")
    ax_abs.set_ylabel("Fracción serial experimental  e")
    for ax in (ax_abs, ax_rel):
        _workers_axis(ax, workers)
        ax.set_ylim(0, 0.7)
        ax.legend(loc="lower right")
    fig.suptitle("Métrica de Karp-Flatt de V2 (Dask)", fontweight="bold", fontsize=13)
    fig.tight_layout()
    return _save(fig, output_dir / "h2_karp_flatt.png")


def plot_stages(rows: list[BenchmarkRow], output_dir: Path, scale: str = "300k") -> Path:
    """Compara el tiempo por etapa entre números de workers para una escala."""
    selected = sorted((row for row in rows if row.scale == scale), key=lambda r: r.workers)
    if not selected:
        raise ValueError(f"No hay resultados para la escala {scale}")

    n_groups = len(selected)
    width = 0.8 / n_groups
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    for index, (row, color) in enumerate(zip(selected, WORKER_COLORS, strict=False)):
        xs = [stage_idx + (index - (n_groups - 1) / 2) * width for stage_idx in range(len(STAGES))]
        values = [row.stage_mean[s] for s in STAGES]
        errors = [row.stage_std[s] for s in STAGES]
        ax.bar(
            xs, values, width=width, yerr=errors, capsize=3, color=color,
            edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT_SECONDARY, "lw": 1},
            label=f"p = {row.workers}  (total {row.total_mean_s:.2f} s)",
        )
        for x, value, error in zip(xs, values, errors, strict=True):
            ax.text(
                x, value + error + 0.08, f"{value:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=TEXT_PRIMARY, rotation=90,
            )

    first, last = selected[0], selected[-1]
    notes = [
        f"map: {first.stage_mean['map']:.2f} s → {last.stage_mean['map']:.2f} s "
        f"({first.stage_mean['map'] / last.stage_mean['map']:.2f}×)",
        f"reduce_vocab en p={last.workers}: "
        f"{100 * last.stage_mean['reduce_vocab'] / last.total_mean_s:.1f}% del total",
        f"tfidf en p={last.workers}: "
        f"{100 * last.stage_mean['tfidf'] / last.total_mean_s:.1f}% del total",
    ]
    ax.text(
        0.98, 0.97, "\n".join(notes), transform=ax.transAxes, ha="right", va="top",
        fontsize=9.5, color=TEXT_PRIMARY,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    ax.set_xticks(range(len(STAGES)), [STAGE_LABELS[s] for s in STAGES])
    ax.set_ylabel("Tiempo promedio (s)")
    ax.set_title(f"Tiempo por etapa de V2 en {scale} (media ± DE)")
    ax.set_ylim(0, max(r.stage_mean[s] for r in selected for s in STAGES) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.16))
    return _save(fig, output_dir / f"h2_stages_{scale}.png")


def generate_plots(input_path: Path, output_dir: Path) -> list[Path]:
    """Genera las cuatro figuras de H2."""
    rows = load_benchmark(input_path)
    groups = group_by_scale(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    return [
        plot_speedup(groups, output_dir),
        plot_efficiency(groups, output_dir),
        plot_karp_flatt(groups, output_dir),
        plot_stages(rows, output_dir, scale=list(groups)[-1]),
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
