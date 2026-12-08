# Proyecto integrador — TF-IDF paralelo con Map-Reduce (Cómputo Paralelo 6BM1)

Procesamiento de un corpus de reseñas (*Amazon Polarity*): tokenización, conteo de frecuencias y TF-IDF en tres versiones equivalentes:

| Versión | Descripción | Estado |
| :--- | :--- | :--- |
| V1 | Secuencial (Python + NumPy, 1 hilo) | H1 cerrado |
| V2 | Map-Reduce con Dask (memoria compartida) | Pendiente |
| V3 | GPU (CuPy / Numba en Google Colab) | Pendiente |

El contrato algorítmico (tokenización, vocabulario Top-1,000, fórmulas TF / IDF / TF-IDF) está en [`CLAUDE.md`](CLAUDE.md) y el diseño paralelo (método de Foster) en [`docs/foster_design.md`](docs/foster_design.md).

## Estructura

```
proyecto/
├── src/common/            # stopwords fijas y limpieza de texto (compartido por V1/V2/V3)
├── src/v1_sequential/     # pipeline V1
├── tests/                 # pruebas de corrección (pytest)
├── scripts/
│   ├── prepare_data.py    # descarga en streaming y genera data/amazon_{50k,150k,300k}.parquet
│   ├── benchmark_h1.py    # benchmark V1 (5 repeticiones, cProfile, tracemalloc)
│   └── run_h1_at_home.sh  # prepara datos + benchmark V1 con 1 hilo
├── docs/foster_design.md  # diseño PCAM y resultados de perfilado H1
└── results/h1/            # CSV/JSON del benchmark y perfiles top-20
```

## Entorno de medición (V1 / V2)

| Campo | Valor |
| :--- | :--- |
| CPU | AMD Ryzen 7 6800H (8 núcleos físicos / 16 hilos lógicos) |
| RAM disponible | 7.4 GB (WSL2) |
| Sistema operativo | Ubuntu 24.04 sobre WSL2 (kernel 6.18.58.1-microsoft-standard-WSL2) |
| Python / NumPy | Python 3.12.3, NumPy 2.5.5 (OpenBLAS) |
| Condiciones | Laptop conectada a la corriente, perfil de energía en modo Turbo |

### Dependencias (`requirements.txt`)

```
datasets==5.2.0
numpy==2.5.5
pyarrow==26.0.1
pytest==9.2.0
snakeviz==2.2.2
```

## Instalación

Desde `proyecto/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Pruebas

```bash
source .venv/bin/activate
pytest
```

## Reproducir H1 (benchmark V1)

Opción completa (descarga los datos si faltan y ejecuta el benchmark con 1 hilo):

```bash
./scripts/run_h1_at_home.sh
```

Paso a paso:

```bash
source .venv/bin/activate

# 1. Datos (solo la primera vez; omite los .parquet existentes)
python scripts/prepare_data.py

# 2. Benchmark V1 estrictamente secuencial
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python scripts/benchmark_h1.py
```

Opciones de `benchmark_h1.py`: `--scales 50k 150k 300k`, `--repeats 5`, `--top-k 1000`, `--no-profile`, `--no-memory`, `--data-dir`, `--out-dir`.

Salidas en `results/h1/`: `benchmark_v1.csv`, `benchmark_v1.json` y `profile_{50k,150k,300k}.txt`. Los datasets (`data/`) y los `.prof` no se versionan.

### Resultados H1 (resumen, media de 5 corridas)

| Escala | Tiempo total (s) | Pico RAM (MB) | docs/s |
| :--- | :---: | :---: | :---: |
| 50,000 | 1.477 ± 0.255 | 298.3 | ~33,854 |
| 150,000 | 4.305 ± 0.137 | 898.3 | ~34,844 |
| 300,000 | 8.609 ± 1.188 | 1,796.6 | ~34,846 |

El análisis completo (desglose por etapa, funciones más costosas, Ley de Amdahl y memoria) está en la Sección 5 de [`docs/foster_design.md`](docs/foster_design.md).
