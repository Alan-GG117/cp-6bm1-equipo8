#!/usr/bin/env bash
# Ejecuta H1 completo: datos + benchmark V1 secuencial + gráficas.
# Uso: ./scripts/run_h1_at_home.sh [argumentos extra para benchmark_h1.py]
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# shellcheck disable=SC1091
source .venv/bin/activate

echo ">>> [1/3] Preparando datos (se omiten los .parquet existentes)"
python scripts/prepare_data.py

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo ">>> [2/3] Benchmark V1 (1 hilo)"
python scripts/benchmark_h1.py "$@"

echo ">>> [3/3] Generando gráficas H1"
python scripts/plot_h1.py

echo ">>> H1 completado. Resultados en results/h1/ y results/h1/plots/"
