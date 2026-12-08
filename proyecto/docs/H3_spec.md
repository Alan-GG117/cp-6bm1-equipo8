# Especificación e Implementación de V3 (GPU con CuPy)

## 1. Diseño paralelo bajo el método de Foster (PCAM)

- **Particionamiento:** El problema se descompone en dos niveles de granularidad:
  1. *Nivel de documento (grueso, en CPU):* Tokenización, filtrado de *stopwords*, conteo global para el vocabulario Top-1,000 y empaquetado de frecuencias en formato disperso comprimido por filas (CSR: `indptr`, `indices`, `counts`, `doc_lengths`).
  2. *Nivel de hilo CUDA (fino, en GPU):* Cada hilo del kernel `csr_to_dense_tf` procesa independientemente un documento $d \in [0, N)$, recorriendo únicamente sus entradas no nulas para escribir $\text{TF}(t,d) = f_{t,d} / \text{total\_tokens}(d)$ en la fila correspondiente de la matriz densa $(N, 1000)$. Posteriormente, cada columna $t \in [0, 1000)$ se reduce en paralelo para obtener $\text{df}(t)$ y escalar la matriz *in-place*.
- **Comunicación:** Se minimiza el tráfico por el bus PCIe (Host-to-Device) transfiriendo únicamente los arreglos CSR compactos (`int32`/`float32`, pocos megabytes) en lugar de la matriz densa llena de ceros. Solo al concluir el producto *in-place* en VRAM se transfiere de regreso (Device-to-Host) la matriz final `float32` ($N \times 1000 \times 4\text{ bytes}$, p. ej., ~1,144 MB para 300k documentos).
- **Aglomeración:** Las operaciones de álgebra lineal (`count_nonzero`, `log` para IDF y multiplicación por difusión `d_matrix *= d_idf`) se agrupan en memoria global de la GPU mediante CuPy para evitar transferencias intermedias entre CPU y GPU, reutilizando el mismo bloque de VRAM *in-place*.
- **Mapeo:** La ejecución se mapea en bloques unidimensionales de 256 hilos (`blocks_per_grid = ceil(N / 256)`) sobre los Streaming Multiprocessors (SMs) de la GPU NVIDIA Tesla T4 (40 SMs, 2,560 núcleos CUDA, 15 GB GDDR6).

## 2. Consideraciones de medición y Ley de Amdahl

- **Sincronización:** Dado que CuPy lanza kernels de forma asíncrona, todas las marcas de tiempo (`H2D`, `kernel`, `D2H`) invocan `cp.cuda.Stream.null.synchronize()` antes de leer `time.perf_counter()`.
- **Cuello de botella secuencial (Ley de Amdahl):** En V3, las etapas de lectura Parquet, tokenización de cadenas y construcción del vocabulario permanecen en CPU secuencial (fracción no acelerada por GPU $1 - f$), mientras que la construcción matricial TF-IDF (que representaba ~36.1% del tiempo total en V1 a 300k) se acelera masivamente en GPU. Por ello, en el análisis del reporte final se reportan dos métricas complementarias:
  1. **Speedup de etapa matricial** ($S_{\text{TF-IDF}} = T_{\text{V1,tfidf}} / T_{\text{V3,gpu\_tfidf}}$), que aísla la ganancia pura del acelerador incluyendo PCIe.
  2. **Speedup extremo a extremo** ($S_{\text{total}} = T_{\text{V1,total}} / T_{\text{V3,total}}$), acotado por la Ley de Amdahl debido al procesamiento léxico en CPU.