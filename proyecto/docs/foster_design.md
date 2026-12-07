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

## 5. Hipótesis de perfilado (a validar en H1)
> *Nota: Completar la tabla con los valores de `results/h1/benchmark_v1.json` tras ejecutar `./scripts/run_h1_at_home.sh`.*

Con base en el costo de manejo de cadenas en Python puro frente a las operaciones vectorizadas de NumPy, se espera que las etapas `tokenize` y `build_vocabulary` concentren la mayor fracción del tiempo total ($>70\%$), identificando a la fase Map de texto como el principal objetivo de paralelización para V2, y a la construcción/producto matricial como el objetivo de aceleración en GPU para V3.

| Escala ($N$) | Carga (`load`) | Tokenización (`tokenize`) | Vocabulario (`vocab`) | TF-IDF (`tfidf`) | Tiempo total (s) | Pico RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 50,000 | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| 150,000 | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| 300,000 | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |