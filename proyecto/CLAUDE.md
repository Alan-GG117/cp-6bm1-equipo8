# CLAUDE.md — Proyecto Integrador Cómputo Paralelo (6BM1)

## Objetivo del proyecto
Implementar y evaluar el procesamiento paralelo de un corpus de texto (tokenización, conteo de frecuencias y cálculo de TF-IDF) bajo el paradigma Map-Reduce con Dask, demostrando con mediciones reproducibles el rendimiento de tres versiones equivalentes:
- **V1 (Secuencial):** Línea base en Python + NumPy (estrictamente 1 hilo).
- **V2 (Memoria compartida / Paralela):** Map-Reduce con Dask.
- **V3 (GPU):** Aceleración matricial en GPU (CuPy o Numba, ejecutada en Google Colab).

**Regla de oro de corrección:** V1, V2 y V3 deben producir exactamente los mismos resultados numéricos (dentro de tolerancia de punto flotante `float32`, ej. `np.allclose(..., rtol=1e-5, atol=1e-6)`).

## Entorno y restricciones de hardware (V1 y V2)
- **CPU:** AMD Ryzen 7 6800H (8 núcleos físicos / 16 hilos lógicos).
- **RAM disponible en WSL2:** 7.4 GB (CRÍTICO: evitar copias innecesarias de matrices en memoria).
- **SO:** Ubuntu 24.04 sobre WSL2.
- **Stack base:** Python 3.12.3, NumPy 2.5.5 (OpenBLAS).
- **Directorio de trabajo:** `~/proyectos/cp-6bm1-equipo8/proyecto`

### Regla crítica para V1 (Secuencial estricto)
NumPy con OpenBLAS paraleliza operaciones automáticamente. Cualquier script de ejecución o benchmark de V1 **DEBE** ejecutarse con:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

## Contrato algorítmico (inmutable entre V1, V2 y V3)
1. **Dataset:** Amazon Polarity Reviews (formato Parquet con columna `text`).
2. **Preprocesamiento y tokenización:**
   - Convertir a minúsculas (`.lower()`).
   - Eliminar puntuación y números (dejar solo letras ASCII `[a-z]` y espacios).
   - Dividir tokens con `.split()`.
   - Filtrar *stopwords* usando un `set` fijo y determinista en inglés definido en el código (sin depender de descargas externas de NLTK/spaCy).
3. **Vocabulario:**
   - Seleccionar los **Top 1,000 términos** más frecuentes en el corpus global.
   - **Desempate determinista:** ordenar por `(-frecuencia_global, termino_alfabetico)` para garantizar que el índice de cada columna sea idéntico en V1, V2 y V3.
4. **Fórmulas matemáticas (clásicas / estándar):**
   - **TF (Frecuencia Relativa):** $\text{TF}(t, d) = \frac{f_{t,d}}{\text{total\_tokens}(d)}$, donde $\text{total\_tokens}(d)$ es el total de tokens válidos del documento $d$ tras limpieza y filtrado de *stopwords* (si es 0, la fila queda en ceros).
   - **IDF (Clásico):** $\text{IDF}(t) = \ln\left(\frac{N}{\text{df}(t)}\right)$, donde $N$ es el total de documentos y $\text{df}(t)$ es el número de documentos que contienen al término $t$ al menos una vez.
   - **TF-IDF:** Producto directo $\text{TF}(t, d) \times \text{IDF}(t)$ sin normalización L2.
5. **Representación en memoria:**
   - Matriz densa `numpy.ndarray` de forma $(N, 1000)$ y tipo `np.float32`.
   - Aplicar el producto `tf_matrix *= idf_vector` **in-place** para no duplicar el consumo de RAM.

## Estándares de código y reproducibilidad
- Código limpio, modular, tipado (`type hints`) y con docstrings concisos en español.
- No usar `scikit-learn` (`TfidfVectorizer`) para la implementación principal; implementar el algoritmo explícitamente para que el perfilado y el diseño de Foster sean transparentes.
- Todo experimento debe ejecutarse al menos **5 veces**, reportando promedio y desviación estándar.
- No incluir datasets pesados ni archivos `.prof` grandes en Git (mantener `.gitignore` actualizado).