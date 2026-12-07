# Especificación de Implementación — Hito H1 (Avance 1)

## Alcance de H1
1. Script reproducible para descargar y generar subconjuntos del dataset Amazon Polarity.
2. Implementación completa, modular y verificada de **V1 (Secuencial)**.
3. Suite de pruebas unitarias sobre un corpus sintético verificado a mano.
4. Script de perfilado y benchmark (5 repeticiones por escala, tiempos por etapa, `cProfile` y pico de RAM con `tracemalloc`).

## Estructura de carpetas objetivo (dentro de `proyecto/`)
```text
proyecto/
├── CLAUDE.md
├── requirements.txt
├── data/                   # Ignorado en Git (datasets locales)
├── docs/
│   └── H1_specs.md
├── results/
│   └── h1/                 # JSON/CSV de métricas y resúmenes de cProfile
├── scripts/
│   ├── prepare_data.py     # Descarga y crea muestras deterministas
│   └── benchmark_h1.py     # Ejecuta 5 repeticiones + cProfile + tracemalloc
├── src/
│   ├── common/
│   │   ├── stopwords.py    # Set fijo de stopwords en inglés
│   │   └── text_utils.py   # Función de limpieza/tokenización compartida
│   └── v1_sequential/
│       └── pipeline.py     # Etapas separadas de V1
└── tests/
    └── test_v1_correctness.py
```

## Tareas detalladas

### Tarea 1: Preparación del dataset (`scripts/prepare_data.py`)
- Descargar el split `train` de `amazon_polarity` (usando `datasets` de Hugging Face con `streaming=True` para no saturar los 7.4 GB de RAM).
- Combinar `title + " " + content` como campo `text`.
- Guardar 3 archivos independientes en formato Parquet en `data/` con semilla fija (`seed=42`) para medir escalabilidad sin rebasar la RAM:
  - `data/amazon_50k.parquet` (50,000 docs -> matriz `float32` ~200 MB)
  - `data/amazon_150k.parquet` (150,000 docs -> matriz `float32` ~600 MB)
  - `data/amazon_300k.parquet` (300,000 docs -> matriz `float32` ~1.2 GB)

### Tarea 2: Pipeline V1 secuencial (`src/v1_sequential/pipeline.py`)
Separar claramente las 4 etapas para perfilar dónde se va el tiempo:
1. `load_corpus(path: str) -> list[str]`: Lectura secuencial del archivo Parquet.
2. `tokenize_corpus(docs: list[str]) -> list[list[str]]`: Limpieza (minúsculas, quitar puntuación/números con `str.translate` para velocidad en Python puro), `.split()`, y filtrado con `STOPWORDS`.
3. `build_vocabulary(tokenized_docs: list[list[str]], top_k: int = 1000) -> dict[str, int]`: Conteo global de frecuencias con `collections.Counter`, selección de Top-K con desempate determinista `(-freq, token)`.
4. `compute_tfidf(tokenized_docs: list[list[str]], vocab: dict[str, int]) -> np.ndarray`:
   - Inicializar `matrix = np.zeros((N, K), dtype=np.float32)` y `df = np.zeros(K, dtype=np.int32)`.
   - Recorrer cada documento secuencialmente: calcular conteos locales, actualizar `df`, y llenar la fila con TF relativo (`count / len(doc_tokens)`).
   - Calcular `idf = np.log(N / df).astype(np.float32)`.
   - Multiplicar in-place: `matrix *= idf`.
   - Retornar `matrix`.

Incluir una función orquestadora `run_v1_pipeline(path: str, top_k: int = 1000)` que retorne la matriz, el vocabulario y un diccionario con los tiempos exactos (`time.perf_counter()`) de cada etapa.

### Tarea 3: Pruebas unitarias (`tests/test_v1_correctness.py`)
- Crear un corpus sintético de 4 documentos (incluyendo uno que quede vacío tras limpieza/stopwords y casos de empate en frecuencia).
- Verificar con `pytest` y valores calculados manualmente:
  - Limpieza correcta (sin números, sin puntuación, sin stopwords).
  - Orden determinista del vocabulario.
  - Valores exactos de TF relativo, IDF clásico y TF-IDF.
  - Tipo `np.float32` y manejo sin `NaN`/`Inf` cuando un documento tiene 0 tokens.

### Tarea 4: Perfilado y benchmark (`scripts/benchmark_h1.py`)
- Verificar al inicio que `OPENBLAS_NUM_THREADS == "1"` y `OMP_NUM_THREADS == "1"` (lanzar advertencia o error si no están fijadas).
- Para cada escala (`50k`, `150k`, `300k`):
  - Ejecutar **5 repeticiones** completas (llamando a `gc.collect()` entre corridas para no acumular RAM).
  - Registrar tiempo total y tiempo por etapa (`load`, `tokenize`, `vocab`, `tfidf`) -> calcular media y desviación estándar.
  - En una corrida adicional dedicada (para no distorsionar los tiempos), ejecutar `cProfile` y guardar el perfil en `results/h1/profile_<escala>.prof` más un resumen legible Top-20 por `cumtime` y `tottime` en `.txt`.
  - Registrar pico de memoria con `tracemalloc` en MB.
- Exportar el resumen consolidado en `results/h1/benchmark_v1.json` y `results/h1/benchmark_v1.csv`.

## Criterios de aceptación de H1
- `pytest` pasa al 100%.
- `benchmark_h1.py` completa las 5 corridas en las 3 escalas sin quedarse sin memoria en WSL2 (7.4 GB RAM).
- El reporte de tiempos muestra claramente el desglose porcentual por etapa para sustentar el método de Foster.