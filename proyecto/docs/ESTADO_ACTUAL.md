# Estado actual del proyecto — Cómputo Paralelo 6BM1

Última actualización: 7 de diciembre de 2026.

## 1. Resumen ejecutivo

| Hito / entregable | Estado | Evidencia |
| :--- | :---: | :--- |
| H1 - Implementación V1 secuencial | ✅ Completo | `src/v1_sequential/pipeline.py` |
| H1 - Pruebas de corrección V1 | ✅ Completo | `tests/test_v1_correctness.py` |
| H1 - Benchmark y perfilado (5 corridas, 1 hilo) | ✅ Completo | `results/h1/benchmark_v1.{csv,json}`, `results/h1/profile_*.txt` |
| H1 - Diseño de Foster (PCAM) | ✅ Completo | `docs/foster_design.md` |
| H1 - Gráficas | ✅ Completo | `results/h1/plots/` (`scripts/plot_h1.py`) |
| H2 - Implementación V2 Map-Reduce (Dask) | ✅ Completo | `src/v2_dask/pipeline.py` |
| H2 - Pruebas de corrección V2 | ✅ Completo | `tests/test_v2_correctness.py` |
| H2 - Validación real V1/V2 | ✅ Completo | 12/12 checksums idénticos a V1; `scripts/validate_v2.py` |
| H2 - Métricas (speedup, eficiencia, Karp-Flatt) | ✅ Completo | `results/h2/benchmark_v2.{csv,json}` |
| H2 - Gráficas | ✅ Completo | `results/h2/plots/` (`scripts/plot_h2.py`) |
| H3 - Implementación V3 GPU (Colab) | ⏳ Pendiente | — |

## 2. Resultados H1 (V1 secuencial, media de 5 corridas)

| Escala | Tiempo total (s) | Pico RAM (MB) | Matriz `float32` (MB) | docs/s |
| :--- | :---: | :---: | :---: | :---: |
| 50k | 1.477 ± 0.255 | 298.3 | 190.7 | ~33,854 |
| 150k | 4.305 ± 0.137 | 898.3 | 572.2 | ~34,844 |
| 300k | 8.609 ± 1.188 | 1,796.6 | 1,144.4 | ~34,846 |

Figuras: `h1_scaling.png`, `h1_stage_breakdown.png` y `h1_memory.png` en
`results/h1/plots/`. Análisis completo en [`H1_evidencia.md`](H1_evidencia.md).

## 3. Resultados H2 (V2 con Dask)

Configuración: `LocalCluster(processes=True, threads_per_worker=1)`, 4
particiones por worker, 5 repeticiones por configuración, BLAS limitado a un
hilo por proceso. El arranque del clúster no se mide. Speedup absoluto
$S_p = T_{V1} / T_p$; eficiencia $E_p = S_p / p$; Karp-Flatt
$e = \frac{1/S_p - 1/p}{1 - 1/p}$ (absoluto con $T_{V1}$, relativo con
$T_1^{V2}$ como base; no está definido para $p = 1$).

| Escala | Workers | Tiempo V2 (s) | Speedup vs V1 | Eficiencia | Karp-Flatt $e$ | Karp-Flatt $e_{\text{rel}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 50k | 1 | 1.649 ± 0.220 | 0.90× | 0.895 | — | — |
| 50k | 2 | 1.166 ± 0.069 | 1.27× | 0.633 | 0.579 | 0.414 |
| 50k | 4 | 1.006 ± 0.068 | 1.47× | 0.367 | 0.575 | 0.480 |
| 50k | 8 | 0.992 ± 0.043 | 1.49× | 0.186 | 0.624 | 0.544 |
| 150k | 1 | 4.751 ± 0.208 | 0.91× | 0.906 | — | — |
| 150k | 2 | 3.121 ± 0.135 | 1.38× | 0.690 | 0.450 | 0.314 |
| 150k | 4 | 2.508 ± 0.095 | 1.72× | 0.429 | 0.443 | 0.370 |
| 150k | 8 | 2.281 ± 0.077 | 1.89× | 0.236 | 0.463 | 0.406 |
| 300k | 1 | 10.233 ± 0.204 | 0.84× | 0.841 | — | — |
| 300k | 2 | 6.727 ± 0.258 | 1.28× | 0.640 | 0.563 | 0.315 |
| 300k | 4 | 5.163 ± 0.353 | 1.67× | 0.417 | 0.466 | 0.339 |
| 300k | 8 | 4.713 ± 0.366 | 1.83× | 0.228 | 0.483 | 0.384 |

Figuras en `results/h2/plots/`:

![Speedup de V2](../results/h2/plots/h2_speedup.png)
![Eficiencia de V2](../results/h2/plots/h2_efficiency.png)
![Karp-Flatt de V2](../results/h2/plots/h2_karp_flatt.png)
![Etapas de V2 en 300k](../results/h2/plots/h2_stages_300k.png)

### 3.1 Análisis de rendimiento

**Equivalencia verificada.** Las 12 configuraciones (3 escalas × 4 números de
workers) producen un `checksum_sum_f64` idéntico al de V1 (diferencia
< 1e-6; en todos los casos el valor coincide exactamente). `benchmark_h2.py`
aborta si el checksum no coincide, y `validate_v2.py` compara la matriz
completa con `np.allclose(..., rtol=1e-5, atol=1e-6)` y el vocabulario término
a término.

**Overhead base de Dask ($p = 1$).** Con un solo worker, V2 es más lenta que V1:
$S_1 \in [0.84\times, 0.91\times]$. Ese 9–16% adicional se atribuye al costo
fijo del modelo distribuido: serialización de particiones, planificación de
tareas en el *scheduler* y transferencia de resultados entre procesos, aun sin
paralelismo real.

**Comportamiento por etapa en 300k ($p = 1 \to p = 8$).**

| Etapa | $p = 1$ (s) | $p = 8$ (s) | Mejora | % del total en $p = 8$ |
| :--- | :---: | :---: | :---: | :---: |
| `load` | 0.22 | 0.21 | ≈1.0× | 4.5% |
| `map` | 5.62 | 1.31 | **4.28×** | 27.9% |
| `reduce_vocab` | 0.71 | 0.95 | 0.74× (empeora) | 20.2% |
| `tfidf` | 3.66 | 2.21 | 1.66× | **46.8%** |

- `map` (limpieza, tokenización y conteo local) es la etapa que mejor escala:
  4.28× con 8 workers, porque es trabajo independiente por partición.
- `reduce_vocab` empeora de 0.71 s a 0.95 s: con más workers hay más
  particiones (32 en $p = 8$) y, por tanto, más `Counter` que serializar,
  transferir y combinar antes de fijar el vocabulario en el cliente.
- `tfidf` pasa a ser el cuello de botella principal (46.8% del total en
  $p = 8$). Aunque cada worker construye su bloque TF en paralelo, los bloques
  densos deben transferirse por IPC y ensamblarse en el cliente en una matriz de
  1.14 GB; esa parte ocurre en un solo proceso y no se reduce al agregar
  workers.

**Karp-Flatt.** En 300k, la fracción serial experimental relativa crece con $p$
(`0.315` → `0.339` → `0.384`). Si el límite fuera solo una fracción serial fija
del algoritmo (Amdahl puro), $e$ se mantendría constante; que aumente con $p$
indica que el límite es el *overhead* de comunicación y sincronización, que
crece con el número de workers y particiones.

**Amdahl vs. Gustafson-Barsis (300k, $p = 8$).**

| Modelo | Fracción serial | Predicción |
| :--- | :---: | :---: |
| Amdahl ideal (H1) | $f_s = 0.0286$ | $S(8) = 6.67\times$; $S(\infty) = 35.0\times$ |
| Amdahl efectivo (Karp-Flatt) | $e = 0.483$ | $S(\infty) = 1/e \approx 2.07\times$ |
| Gustafson-Barsis ideal | $s = 0.0286$ | $S = p - s(p - 1) = 7.80\times$ |
| Gustafson-Barsis efectivo | $s = 0.483$ | $S = 8 - 0.483 \cdot 7 = 4.62\times$ |

Con la fracción serial efectiva medida, el techo asintótico de Amdahl cae a
$2.07\times$ (frente a $6.67\times$ en $p = 8$ predicho en H1), y el speedup
medido de $1.83\times$ ya está cerca de ese techo. Gustafson-Barsis, que
supone que el problema crece con $p$, baja de $7.80\times$ ideal a $4.62\times$
efectivo. Agregar más workers de CPU no resolverá el problema: la parte que
domina (`tfidf` + ensamblado de la matriz densa) requiere otra estrategia. Por
eso V3 se enfocará en la GPU, construyendo y escalando la matriz TF-IDF en la
memoria del dispositivo.

## 4. Siguientes pasos

1. Implementar V3 (CuPy o Numba) en Google Colab, con la etapa `tfidf` como
   objetivo principal.
2. Validar V3 contra V1 con el mismo criterio `np.allclose(rtol=1e-5, atol=1e-6)`.
3. Medir V3 con 5 repeticiones por escala y compararla con V1 y V2.
