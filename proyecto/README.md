# Proyecto integrador — TF-IDF paralelo con Map-Reduce (Cómputo Paralelo 6BM1)

Procesamiento de un corpus de reseñas (*Amazon Polarity*): tokenización, conteo de frecuencias y TF-IDF en tres versiones equivalentes:

| Versión | Descripción | Estado |
| :--- | :--- | :--- |
| V1 | Secuencial (Python + NumPy, 1 hilo) | H1 cerrado |
| V2 | Map-Reduce con Dask (memoria compartida) | H2 cerrado |
| V3 | GPU (CuPy en Google Colab, Tesla T4) | Completa; comparativa final generada |

El contrato algorítmico (tokenización, vocabulario Top-1,000, fórmulas TF / IDF / TF-IDF) está en [`CLAUDE.md`](CLAUDE.md) y el diseño paralelo (método de Foster) en [`docs/foster_design.md`](docs/foster_design.md).

## Estructura

```
proyecto/
├── src/common/            # stopwords fijas y limpieza de texto (compartido por V1/V2/V3)
├── src/v1_sequential/     # pipeline V1
├── src/v2_dask/
│   └── pipeline.py        # pipeline V2 Map-Reduce con Dask (map → reduce → TF-IDF por bloques)
├── src/v3_gpu/
│   └── pipeline.py        # pipeline V3: texto en CPU + CSR → kernel CUDA (CuPy) para TF-IDF
├── tests/
│   ├── test_v1_correctness.py
│   ├── test_v2_correctness.py   # equivalencia V2 vs V1 sobre corpus sintéticos
│   ├── test_v3_correctness.py   # equivalencia V3 vs V1 (se omite sin GPU/CuPy)
│   └── test_plot_h1.py
├── scripts/
│   ├── prepare_data.py    # descarga en streaming y genera data/amazon_{50k,150k,300k}.parquet
│   ├── benchmark_h1.py    # benchmark V1 (5 repeticiones, cProfile, tracemalloc)
│   ├── plot_h1.py         # gráficas H1 (escalabilidad, etapas, memoria)
│   ├── run_h1_at_home.sh  # datos + benchmark V1 + gráficas
│   ├── validate_v2.py     # compara matriz y vocabulario V1 vs V2 sobre un Parquet real
│   ├── benchmark_h2.py    # benchmark V2 (1, 2, 4, 8 workers), speedup y eficiencia
│   ├── run_h2_at_home.sh  # pruebas + validación + benchmark completo de H2
│   ├── plot_h2.py         # gráficas H2 (speedup, eficiencia, Karp-Flatt, etapas 300k)
│   ├── validate_v3.py     # compara matriz y vocabulario V1 vs V3 sobre un Parquet real (GPU)
│   ├── benchmark_h3.py    # benchmark V3 (warmup + 5 repeticiones, desglose H2D/Kernel/D2H)
│   ├── run_v3_colab.sh    # flujo completo de V3 en Google Colab
│   └── plot_comparison.py # gráficas comparativas V1 vs V2 vs V3
├── docs/foster_design.md  # diseño PCAM y resultados de perfilado H1
├── docs/H1_evidencia.md   # entregable de resultados y perfilado H1
├── docs/H2_spec.md        # especificación de V2 y protocolo de benchmark H2
├── docs/H3_spec.md        # diseño PCAM y criterios de medición de V3 (GPU)
├── docs/ESTADO_ACTUAL.md  # estado del proyecto y análisis de rendimiento H2 y V3
├── results/h1/            # benchmark, perfiles y gráficas (plots/)
├── results/h2/            # benchmark V2 y gráficas (plots/)
├── results/h3/            # benchmark V3 medido en Colab (benchmark_v3.{csv,json})
└── results/comparison/    # gráficas comparativas V1 vs V2 vs V3 (plots/)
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
dask[distributed]==2026.11.0
matplotlib==3.11.2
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
pytest -q
```

Ejecuta las pruebas de V1, V2, V3 y del generador de gráficas H1 sobre corpus
sintéticos (no requiere los Parquet). Resultado esperado en WSL2 sin GPU:
`28 passed, 4 skipped`. Las 4 omitidas son las pruebas de V3 que requieren
CuPy/CUDA; en Colab con GPU se ejecutan las 32.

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

### Regenerar gráficas H1

```bash
python scripts/plot_h1.py
```

Las figuras (`h1_scaling.png`, `h1_stage_breakdown.png`, `h1_memory.png`) se guardan en `results/h1/plots/`. El análisis y las imágenes
integradas están en [`docs/H1_evidencia.md`](docs/H1_evidencia.md).

### Resultados H1 (resumen, media de 5 corridas)

| Escala | Tiempo total (s) | Pico RAM (MB) | docs/s |
| :--- | :---: | :---: | :---: |
| 50,000 | 1.477 ± 0.255 | 298.3 | ~33,854 |
| 150,000 | 4.305 ± 0.137 | 898.3 | ~34,844 |
| 300,000 | 8.609 ± 1.188 | 1,796.6 | ~34,846 |

El análisis completo (desglose por etapa, funciones más costosas, Ley de Amdahl y memoria) está en la Sección 5 de [`docs/foster_design.md`](docs/foster_design.md).

## Reproducir H2 (V2 con Dask)

V2 aplica Map-Reduce con `dask.distributed` (`LocalCluster(processes=True,
threads_per_worker=1)`, 4 particiones por worker): cada worker limpia, tokeniza
y cuenta su partición (**map**); los contadores se combinan y el cliente fija el
vocabulario Top-1,000 con el mismo desempate que V1 (**reduce**); después cada
worker construye su bloque TF `float32` y su vector DF, y el cliente ensambla la
matriz y aplica el IDF in-place. Detalles en [`docs/H2_spec.md`](docs/H2_spec.md).

Opción completa (pruebas, validación en 50k y benchmark de 1, 2, 4 y 8 workers):

```bash
bash scripts/run_h2_at_home.sh
```

Paso a paso:

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Pruebas
pytest -q

# 2. Validación V1 vs V2 sobre un Parquet real (vocabulario + np.allclose de la matriz)
python scripts/validate_v2.py data/amazon_50k.parquet --workers 4

# 3. Benchmark V2 (requiere results/h1/benchmark_v1.json)
python scripts/benchmark_h2.py --workers 1 2 4 8 --repeats 5
```

Opciones de `benchmark_h2.py`: `--scales`, `--workers`, `--repeats`, `--top-k`,
`--partitions-per-worker`, `--data-dir`, `--v1-results`, `--out-dir`.
Salidas: `results/h2/benchmark_v2.csv` y `results/h2/benchmark_v2.json`.

### Regenerar gráficas H1 y H2

```bash
python scripts/plot_h1.py   # results/h1/plots/h1_{scaling,stage_breakdown,memory}.png
python scripts/plot_h2.py   # results/h2/plots/h2_{speedup,efficiency,karp_flatt,stages_300k}.png
```

Ambos scripts aceptan `--input` y `--output-dir`. Las figuras se guardan a 300 dpi.

### Resultados H2 (300k, media de 5 corridas)

| Workers | Tiempo total (s) | Speedup vs V1 | Eficiencia |
| :---: | :---: | :---: | :---: |
| 1 | 10.233 ± 0.204 | 0.84× | 0.841 |
| 2 | 6.727 ± 0.258 | 1.28× | 0.640 |
| 4 | 5.163 ± 0.353 | 1.67× | 0.417 |
| 8 | 4.713 ± 0.366 | 1.83× | 0.228 |

Los 12 checksums (3 escalas × 4 configuraciones) coinciden con V1. La tabla
completa y el análisis (Karp-Flatt, etapas, Amdahl vs. Gustafson-Barsis) están en
[`docs/ESTADO_ACTUAL.md`](docs/ESTADO_ACTUAL.md).

## V3 (GPU en Google Colab)

V3 mantiene en CPU la lectura, la tokenización, el vocabulario y el empaquetado
de frecuencias a CSR. La etapa `gpu_tfidf` sube el CSR a VRAM (H2D), ejecuta el
kernel CUDA `csr_to_dense_tf` (un hilo por documento, bloques de 256 hilos) y
calcula DF, IDF y el producto in-place en la GPU con CuPy. Después regresa la
matriz `float32` a RAM (D2H). El diseño PCAM está en [`docs/H3_spec.md`](docs/H3_spec.md).

Archivos de V3:

- `src/v3_gpu/pipeline.py`: pipeline y kernel CUDA (CuPy).
- `tests/test_v3_correctness.py`: equivalencia V3 vs V1 (se omite si no hay CuPy/GPU).
- `scripts/validate_v3.py`: validación completa sobre un Parquet (`np.allclose`).
- `scripts/benchmark_h3.py`: benchmark con calentamiento, 5 repeticiones, desglose H2D/Kernel/D2H y V1 local opcional.
- `scripts/run_v3_colab.sh`: flujo completo en Colab.
- `results/h3/benchmark_v3.csv`, `results/h3/benchmark_v3.json`: resultados medidos.

| Campo | Valor |
| :--- | :--- |
| GPU | NVIDIA Tesla T4 (40 SMs, compute capability 7.5, ~15 GB VRAM) |
| Plataforma | Google Colab (2 vCPU), Python 3.13 |
| Bibliotecas | CuPy 14.2.0 (`cupy-cuda12x`), CUDA runtime 12.9, NumPy 2.5.5 |

### Reproducir V3 en Colab

En un notebook de Colab con entorno de ejecución GPU (T4), desde la carpeta `proyecto/` del repositorio clonado:

```bash
bash scripts/run_v3_colab.sh
```

El script verifica la GPU (`nvidia-smi`), instala `requirements.txt` y
`cupy-cuda12x`, prepara los Parquet, ejecuta las pruebas de V1 y V3 y valida
V1 vs V3 en 50k. Al final ejecuta
`python3 scripts/benchmark_h3.py --measure-local-v1`, que vuelve a medir V1 en
la misma CPU de Colab para que la comparación sea justa. Después hay que
descargar `results/h3/benchmark_v3.{csv,json}` al repositorio. CuPy no está en
`requirements.txt` porque requiere una GPU NVIDIA.

## Comparativa final V1 vs. V2 vs. V3

```bash
source .venv/bin/activate
python scripts/plot_comparison.py
```

Lee `results/h1/benchmark_v1.csv`, `results/h2/benchmark_v2.csv` y
`results/h3/benchmark_v3.csv`, verifica que los checksums de V2 y V3 coincidan
con V1 y guarda en `results/comparison/plots/` (300 dpi):

- `comp_end_to_end.png`: tiempo total por escala (V1 Ryzen, V2 8 workers, V1 local Colab y V3 GPU).
- `comp_tfidf_stage.png`: etapa TF-IDF (escala logarítmica) con los speedups en 300k.
- `comp_v3_breakdown_300k.png`: etapas de V3 en CPU vs. GPU y desglose H2D/Kernel/D2H.
- `comp_memory_vram.png`: pico de RAM de V1, tamaño de la matriz y pico de VRAM de V3.

Acepta `--v1`, `--v2`, `--v3` y `--output-dir`. El análisis completo está en
[`docs/ESTADO_ACTUAL.md`](docs/ESTADO_ACTUAL.md) (Sección 4).
