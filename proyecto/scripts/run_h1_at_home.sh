#!/usr/bin/env bash
# Ejecuta H1 completo: preparación de datos + benchmark V1 estrictamente secuencial.
# Uso: ./scripts/run_h1_at_home.sh [argumentos extra para benchmark_h1.py]
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# shellcheck disable=SC1091
source .venv/bin/activate

echo ">>> [1/2] Preparando datos (se omiten los .parquet existentes)"
python scripts/prepare_data.py

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo ">>> [2/2] Benchmark V1 (1 hilo)"
python scripts/benchmark_h1.py "$@"

echo ">>> H1 completado. Resultados en results/h1/"
