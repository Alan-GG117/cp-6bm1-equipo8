#!/usr/bin/env bash
# Ejecuta H2 completo: datos, pruebas, validacion V1/V2 y benchmark de Dask.
# Uso: bash scripts/run_h2_at_home.sh [argumentos extra para benchmark_h2.py]
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ ! -f .venv/bin/activate ]]; then
    echo "ERROR: no existe .venv/. Crea el entorno e instala requirements.txt." >&2
    echo "  python3 -m venv .venv" >&2
    echo "  source .venv/bin/activate" >&2
    echo "  pip install -r requirements.txt" >&2
    exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# Evita que cada proceso de Dask cree, a su vez, hilos internos de BLAS.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo ">>> [1/6] Instalando/actualizando dependencias del proyecto"
python -m pip install -r requirements.txt

echo ">>> [2/6] Preparando datos (se omiten los .parquet existentes)"
python scripts/prepare_data.py

echo ">>> [3/6] Ejecutando pruebas de V1 y V2"
pytest -q

if [[ ! -f results/h1/benchmark_v1.json ]]; then
    echo ">>> [4/6] No hay linea base H1; ejecutando benchmark V1"
    python scripts/benchmark_h1.py
else
    echo ">>> [4/6] Linea base H1 encontrada"
fi

echo ">>> [5/6] Validando matriz completa V1 vs V2 en 50k"
python scripts/validate_v2.py data/amazon_50k.parquet --workers 4

echo ">>> [6/6] Benchmark V2 (1, 2, 4 y 8 procesos; 5 repeticiones)"
python scripts/benchmark_h2.py "$@"

echo ">>> H2 completado. Resultados en results/h2/"
