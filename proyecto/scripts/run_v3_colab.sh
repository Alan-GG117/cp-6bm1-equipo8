#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "=== 1. Verificando GPU NVIDIA ==="
nvidia-smi

echo "=== 2. Instalando dependencias de proyecto + CuPy ==="
python3 -m pip install -q -r requirements.txt
python3 -m pip install -q cupy-cuda12x

echo "=== 3. Preparando datasets Parquet si faltan ==="
python3 scripts/prepare_data.py

echo "=== 4. Ejecutando pruebas de corrección (V1 y V3) ==="
pytest tests/test_v1_correctness.py tests/test_v3_correctness.py

echo "=== 5. Validación numérica estricta V1 vs V3 (50k) ==="
python3 scripts/validate_v3.py data/amazon_50k.parquet

echo "=== 6. Ejecutando benchmark V3 (warmup + 5 repeticiones) ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python3 scripts/benchmark_h3.py --measure-local-v1

echo "=== Listo. Descarga results/h3/benchmark_v3.json y benchmark_v3.csv ==="