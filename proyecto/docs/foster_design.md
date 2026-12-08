# Diseño Paralelo — Método de Foster (PCAM)

**Proyecto:** Procesamiento paralelo de un corpus de texto (tokenización, conteo y TF-IDF) estilo Map-Reduce con Dask.  
**Hardware base (V1/V2):** AMD Ryzen 7 6800H (8 núcleos físicos / 16 hilos lógicos), 7.4 GB RAM (Ubuntu 24.04 en WSL2).  
**Hardware acelerador (V3):** GPU en Google Colab (CuPy / Numba).  
**Escalas del problema:** $N \in \{50\text{k}, 150\text{k}, 300\text{k}\}$ reseñas de *Amazon Polarity*, vocabulario fijo $K = 1{,}000$, matriz densa `float32` de forma $(N, 1000)$.

---

## 1. Particionamiento (Partitioning)
Se aplica principalmente **descomposición de dominio** sobre el corpus de entrada $D = \{d_0, d_1, \dots, d_{N-1}\}$, combinada con una separación funcional en 4 etapas del pipeline:

1. **Grano fino inicial (por documento):** Cada tarea elemental $T_i$ recibe un único documento $d_i$ y ejecuta de forma independiente:
   - Limpieza de texto (minúsculas, reemplazo de caracteres fuera de `[a-z]` por espacio).
   - Tokenización con `.split()` y filtrado contra el conjunto fijo de 179 *stopwords*.
   - Conteo local de frecuencias de término $f_{t, d_i}$ y longitud válida $L_i = \text{total\_tokens}(d_i)$.
2. **Grano fino en la fase matricial (por elemento/fila):** Una vez fijado el vocabulario de tamaño $K = 1{,}000$, el cálculo de la frecuencia relativa $\text{TF}(t, d_i) = f_{t, d_i} / L_i$ es independiente por fila $i$, y el producto final $\text{TF-IDF}(i, j) = \text{TF}(i, j) \times \text{IDF}(j)$ es completamente independiente por celda $(i, j)$.

**Justificación:** Al descomponer por documento se exponen hasta $N = 300{,}000$ tareas concurrentes, lo que supera ampliamente el número de núcleos en CPU (8) y satura adecuadamente los miles de hilos de una GPU.

---

## 2. Comunicación (Communication)
El pipeline alterna fases **vergonzosamente paralelas** (comunicación cero) con dos puntos de sincronización global bajo el patrón **Map-Reduce**:

| Etapa | Patrón de comunicación | Datos transferidos | Costo relativo |
| :--- | :--- | :--- | :--- |
| 1. Limpieza y tokenización | Ninguna (Map puro) | 0 | Nulo |
| 2. Construcción de vocabulario Top-$K$ | **Reduce global (árbol)** + **Broadcast** | Diccionarios parciales de frecuencias $\rightarrow$ vocabulario final ($K=1{,}000$ strings) | Medio (solo ocurre una vez; el vocabulario final pesa < 50 KB) |
| 3. Cálculo de TF relativo y `df` local | Ninguna (Map puro) | 0 | Nulo |
| 4. Cálculo de IDF global | **Reduce global (suma vectorial)** + **Broadcast** | Vectores `df` de tamaño $K=1{,}000$ (`int32`, 4 KB por partición) $\rightarrow$ vector `idf` (`float32`, 4 KB) | Despreciable |
| 5. Producto $\text{TF} \times \text{IDF}$ | Ninguna (operación elemento a elemento) | 0 | Nulo |

**Observación clave:** A diferencia de problemas con patrones *stencil*, no existe comunicación entre vecinos. Todo el acoplamiento se concentra en dos reducciones asociativas y conmutativas (suma de contadores y suma de `df`), ideales para el paradigma Map-Reduce con Dask.

---

## 3. Aglomeración (Agglomeration)
Ejecutar 300,000 tareas individuales en Python/Dask generaría un *overhead* de planificación (*scheduling*) y serialización mayor que el cómputo útil. Por ello, las tareas elementales se aglomeran en **particiones (chunks) de documentos**:

* **En V2 (Dask — CPU):**
  - Se agrupan bloques contiguos de $B = \lceil N / M \rceil$ documentos por partición, eligiendo $M$ como un múltiplo pequeño del número de workers (por ejemplo, $M = 2p$ a $4p$, es decir, 16 a 32 particiones para 8 núcleos).
  - **Ventaja de memoria (restricción de 7.4 GB RAM):** Cada partición procesa su bloque de texto, reduce sus conteos localmente (patrón *Combiner* de Map-Reduce antes de enviar al Reduce global) y construye su submatriz `float32` de forma $(B, 1000)$, evitando materializar múltiples copias de la lista completa de tokens en RAM.
  - **Fusión de etapas:** La limpieza, tokenización y conteo local se fusionan en una sola pasada por partición para mejorar la localidad de caché (L1/L2) y evitar recorridos repetidos sobre las cadenas de texto.
* **En V3 (GPU — Google Colab):**
  - Los cálculos matriciales (cálculo de `df`, `idf` y multiplicación `TF * IDF`) se aglomeran en bloques de hilos CUDA (por ejemplo, 256 hilos por bloque) operando sobre memoria contigua en formato *row-major* (`C-contiguous`, `float32`) para garantizar accesos coalescentes en VRAM y amortizar el costo de transferencia Host $\rightarrow$ Device.

---

## 4. Mapeo (Mapping)
* **V1 (Línea base secuencial):** 1 solo proceso y 1 solo hilo (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) ejecutado en un núcleo del Ryzen 7 6800H.
* **V2 (Dask en memoria compartida):**
  - Debido al **GIL (Global Interpreter Lock)** de Python, la fase de tokenización y manipulación de strings no escala con hilos puros (`threads`). Por lo tanto, el mapeo se realiza hacia **procesos independientes (`processes` / `dask.distributed.LocalCluster` con `threads_per_worker=1`)** asignando 1 worker por núcleo físico ($p \in \{1, 2, 4, 8\}$).
  - El *scheduler* de Dask realiza **mapeo dinámico** (*work stealing*): si una partición contiene reseñas significativamente más largas que otras, los workers que terminen antes toman las particiones restantes de la cola, mitigando el desbalanceo de carga.
* **V3 (GPU en Colab):**
  - La fase intensiva en texto se mantiene en CPU o se pre-codifica a índices numéricos, y el cálculo denso de TF-IDF sobre la matriz $(N, 1000)$ se mapea directamente a los *Streaming Multiprocessors* (SM) de la GPU mediante CuPy o kernels de Numba CUDA.

---

## 5. Resultados de perfilado (H1)
> Fuente: `results/h1/benchmark_v1.csv`, `results/h1/benchmark_v1.json` y `results/h1/profile_300k.txt`, generados con `./scripts/run_h1_at_home.sh` (V1 con `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`, Python 3.12.3, NumPy 2.5.5, 5 repeticiones por escala, $K = 1{,}000$).

**Hipótesis inicial:** dado el costo de manejar cadenas en Python puro frente a las operaciones vectorizadas de NumPy, se esperaba que `tokenize` y `build_vocabulary` concentraran $>70\%$ del tiempo total. Los resultados la confirman **parcialmente** (ver 5.1).

Formato de cada celda de etapa: `media ± desviación estándar` en segundos (`porcentaje del tiempo total`).

| Escala ($N$) | Carga (`load`) | Tokenización (`tokenize`) | Vocabulario (`vocab`) | TF-IDF (`tfidf`) | Tiempo total (s) | Pico RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 50,000 | 0.129 ± 0.197 (8.76%) | 0.441 ± 0.046 (29.84%) | 0.409 ± 0.026 (27.66%) | 0.498 ± 0.043 (33.75%) | 1.477 ± 0.255 | 298.3 |
| 150,000 | 0.127 ± 0.010 (2.95%) | 1.452 ± 0.023 (33.72%) | 1.216 ± 0.088 (28.25%) | 1.510 ± 0.053 (35.08%) | 4.305 ± 0.137 | 898.3 |
| 300,000 | 0.246 ± 0.019 (2.86%) | 3.484 ± 0.363 (40.47%) | 1.769 ± 0.626 (20.55%) | 3.110 ± 0.220 (36.12%) | 8.609 ± 1.188 | 1,796.6 |

Verificación de integridad (300k): matriz `(300000, 1000)` `float32` de 1,144.4 MB, 6,143,606 elementos no nulos, sin `NaN`/`Inf`, *checksum* $\sum = 629{,}050.21$ (referencia para validar V2 y V3).

### 5.1 Análisis del perfilado

**Cuello de botella principal.** En 300k, las tres etapas paralelizables por documento concentran el **97.14%** del tiempo total: `tokenize` 40.47%, `tfidf` 36.12% y `vocab` 20.55%, frente a solo **2.86%** de lectura secuencial (`load`). La hipótesis se cumple en cuanto a que el trabajo en Python puro domina, pero `tokenize` + `vocab` suman 61.02% (no $>70\%$): la etapa `tfidf` resultó más costosa de lo previsto porque la construcción de la matriz TF recorre cada token en un bucle de Python, no en NumPy vectorizado. El producto `matrix *= idf` es despreciable.

**Funciones más costosas** (`results/h1/profile_300k.txt`; el perfil con cProfile tarda 11.515 s frente a 8.609 s sin instrumentar, por el *overhead* de cProfile):

| Función | `ncalls` | `tottime` (s) | `cumtime` (s) | Comentario |
| :--- | ---: | ---: | ---: | :--- |
| `pipeline.py:57(compute_tf_matrix)` | 1 | 3.853 | 5.549 | Bucle Python por token: búsqueda en vocabulario, conteo local y escritura de fila. Mayor `tottime` de todo el pipeline. |
| `pipeline.py:35(tokenize_corpus)` | 1 | 2.298 | 3.660 | *List comprehension* con filtrado de *stopwords*; incluye `clean_text` (0.467 s acumulado) y `str.split` (0.894 s). |
| `{method 'get' of 'dict' objects}` | 19,199,140 | 1.645 | 1.645 | ~19.2 M búsquedas `vocab.get` / `local.get` dentro de `compute_tf_matrix`. |
| `{built-in method _collections._count_elements}` | 300,000 | 1.130 | 1.130 | Núcleo en C de `Counter.update` en `build_vocabulary` (1.753 s acumulado). |
| `{method 'split' of 'str' objects}` | 300,000 | 0.894 | 0.894 | Tokenización por espacios. |

Todas son operaciones **independientes por documento** (Map) salvo la fusión de contadores y el `sorted` del Top-$K$ (0.346 s), que en V2 se convierten en el Reduce global con *Combiner* local por partición.

**Escalamiento lineal $O(N)$.** El tiempo total crece proporcionalmente al número de documentos: $4.305 / 1.477 = 2.91\times$ al pasar de 50k a 150k ($3\times$ datos) y $8.609 / 4.305 = 2.00\times$ de 150k a 300k ($2\times$ datos). El rendimiento es estable en **~34,845 docs/s** (34,844 en 150k y 34,846 en 300k; 33,854 en 50k, donde pesan los costos fijos y el arranque en frío de `load`). No hay efectos superlineales de memoria/caché que distorsionen la línea base.

**Cota teórica (Ley de Amdahl).** Tomando `load` como fracción serial mínima en 300k, $f_s \approx 0.0286$:

$$S_{\max}(p) = \frac{1}{f_s + \frac{1 - f_s}{p}} \implies S_{\max}(8) = \frac{1}{0.0286 + \frac{0.9714}{8}} \approx 6.67\times, \qquad S_{\max}(\infty) = \frac{1}{f_s} \approx 35.03\times$$

Es una cota optimista: no incluye el costo del Reduce global (fusión de contadores + `sorted`), la serialización entre procesos de Dask ni la contención de memoria, por lo que el *speedup* real esperado en V2 con 8 workers será menor.

**Consumo de memoria.** El pico de RAM (`tracemalloc`) es consistentemente **~1.57×** el tamaño de la matriz `float32`: 298.3 / 190.7 MB (1.56×) en 50k, 898.3 / 572.2 MB (1.57×) en 150k y **1,796.6 / 1,144.4 MB (1.57×)** en 300k. El excedente (~650 MB en 300k) corresponde principalmente a las listas de tokens (`list[list[str]]`) que coexisten con la matriz durante `compute_tf_matrix`. Escalado a V2, replicar ese patrón en varios workers con copias completas del corpus excedería rápidamente los 7.4 GB de WSL2; esto justifica (i) el **particionamiento** en bloques de $B$ documentos que construyen submatrices $(B, 1000)$ y liberan sus tokens tras procesarlos, y (ii) el patrón **Combiner** (conteo local por partición) para que al Reduce global solo viajen diccionarios parciales y vectores `df` de tamaño $K$, nunca listas de tokens.

### 5.2 Nota metodológica sobre la varianza
- **`load` en 50k (± 0.197 s, CV ≈ 152%):** la primera corrida tardó 0.482 s y las cuatro siguientes ~0.040 s. Es el efecto de **caché de disco en frío**: la primera lectura del Parquet va al sistema de archivos de WSL2 y las siguientes se sirven desde la *page cache* del kernel. Excluyendo la primera corrida, `load` en 50k es ~0.041 s. Esto también explica que `load` pese 8.76% en 50k frente a ~2.9% en 150k y 300k.
- **300k (`total` ± 1.188 s):** una de las cinco corridas tardó 10.727 s (frente a 7.97–8.23 s en las demás), con `vocab` en 2.872 s (frente a ~1.43 s). Se atribuye a pausas del **recolector de basura de Python** (que se dispara con millones de objetos `str`/`list` vivos) y a variaciones de la **frecuencia Turbo** del Ryzen 7 6800H bajo carga sostenida en un entorno virtualizado (WSL2). Por ello se reportan media ± desviación estándar de 5 corridas; para V2 se mantendrá el mismo protocolo y se comparará también la mediana si la varianza persiste.
