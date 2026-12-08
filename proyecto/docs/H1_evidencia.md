# Evidencia del Hito H1 - V1 secuencial y perfilado

**Proyecto:** Procesamiento paralelo de un corpus de texto con TF-IDF  
**Equipo:** Equipo 8 - Cómputo Paralelo 6BM1  
**Fecha de las mediciones:** 7 de diciembre de 2026  

## 1. Objetivo de H1

Establecer una línea base secuencial correcta, reproducible y perfilada para
comparar las versiones paralelas posteriores. La V1 implementa explícitamente
la limpieza, tokenización, construcción del vocabulario Top-1,000 y cálculo de
TF-IDF, sin utilizar `TfidfVectorizer`.

## 2. Entorno experimental

| Campo | Configuración |
| :--- | :--- |
| CPU | AMD Ryzen 7 6800H, 8 núcleos físicos / 16 hilos lógicos |
| RAM disponible | 7.4 GB |
| Sistema operativo | Ubuntu 24.04 sobre WSL2 |
| Python | 3.12.3 |
| NumPy | 2.5.5 con OpenBLAS |
| Escalas | 50k, 150k y 300k documentos |
| Repeticiones | 5 por escala |
| Restricción secuencial | `OPENBLAS`, `OMP`, `MKL` y `NUMEXPR` fijados a 1 |

Los tiempos reportados son medias de cinco corridas independientes y las
barras de error representan la desviación estándar muestral. El pico de
memoria fue registrado mediante `tracemalloc` en una corrida dedicada.

## 3. Resultados

| Escala | Tiempo total | Pico de memoria | Matriz TF-IDF | Rendimiento aproximado |
| :--- | ---: | ---: | ---: | ---: |
| 50k | 1.477 ± 0.255 s | 298.3 MB | 190.7 MB | 33,854 docs/s |
| 150k | 4.305 ± 0.137 s | 898.3 MB | 572.2 MB | 34,844 docs/s |
| 300k | 8.609 ± 1.188 s | 1,796.6 MB | 1,144.4 MB | 34,846 docs/s |

### 3.1 Escalabilidad temporal

![Escalabilidad temporal de V1](../results/h1/plots/h1_escalabilidad_tiempo.png)

Al multiplicar el corpus por seis, de 50k a 300k documentos, el tiempo creció
aproximadamente 5.83 veces. El rendimiento se mantuvo cerca de 34 mil
documentos por segundo, por lo que V1 exhibe un comportamiento prácticamente
lineal para las escalas evaluadas.

### 3.2 Distribución del tiempo por etapa

![Distribución del tiempo por etapa](../results/h1/plots/h1_distribucion_etapas.png)

| Escala | Carga | Tokenización | Vocabulario | TF-IDF |
| :--- | ---: | ---: | ---: | ---: |
| 50k | 8.8% | 29.8% | 27.7% | 33.7% |
| 150k | 3.0% | 33.7% | 28.2% | 35.1% |
| 300k | 2.9% | 40.5% | 20.6% | 36.1% |

La carga desde Parquet representa una fracción pequeña en las escalas grandes.
En 300k, tokenización y TF-IDF concentran 76.6% del tiempo, mientras que las
tres etapas de procesamiento posteriores a la carga acumulan 97.1%. Esto
justifica concentrar la paralelización en el trabajo por documento y no en la
lectura del archivo.

### 3.3 Consumo de memoria

![Consumo de memoria de V1](../results/h1/plots/h1_consumo_memoria.png)

El pico creció de 298.3 MB a 1,796.6 MB al multiplicar el corpus por seis, una
relación de aproximadamente 6.02 veces. La matriz densa explica la mayor parte
del consumo: para 300k documentos ocupa cerca de 1.14 GB. V2 debe evitar reunir
simultáneamente múltiples copias de la matriz o del corpus tokenizado.

## 4. Análisis del perfil de 300k

La corrida con `cProfile` registró 23,296,063 llamadas en 11.515 segundos. El
tiempo perfilado es mayor que el benchmark normal debido al costo del propio
instrumentador; debe utilizarse para localizar funciones costosas, no como
tiempo base de speedup.

| Función | Tiempo propio | Tiempo acumulado | Interpretación |
| :--- | ---: | ---: | :--- |
| `compute_tf_matrix` | 3.853 s | 5.549 s | Recorrido por tokens, diccionarios y escritura de TF/DF |
| `tokenize_corpus` | 2.298 s | 3.660 s | Limpieza, `split` y filtrado de stopwords |
| `build_vocabulary` | 0.090 s | 1.753 s | Actualizaciones de `Counter` y ordenamiento global |
| `dict.get` | 1.645 s | 1.645 s | 19.2 millones de búsquedas de índices |
| `Counter.update` | 0.069 s | 1.316 s | Reducción de frecuencias por documento |

El cuello de botella real no es la lectura del Parquet, sino el trabajo de
Python sobre documentos y tokens. Cada documento puede limpiarse, tokenizarse
y contabilizarse de manera independiente; después, los contadores parciales y
vectores DF pueden combinarse mediante reducciones asociativas. Este patrón
corresponde directamente con Map-Reduce y fundamenta la V2 con Dask.

## 5. Relación con el método de Foster

- **Particionamiento:** corpus dividido en bloques contiguos de documentos.
- **Comunicación:** reducción global de contadores y vectores DF; difusión del
  vocabulario Top-1,000.
- **Aglomeración:** varias reseñas por tarea para reducir el costo del scheduler.
- **Mapeo:** procesos independientes con un hilo por worker para evitar el GIL.

El análisis completo se conserva en [`foster_design.md`](foster_design.md).

## 6. Corrección y reproducibilidad

La V1 cuenta con 18 pruebas que verifican:

- limpieza ASCII y filtrado de stopwords;
- orden determinista del vocabulario;
- TF relativo, DF e IDF clásico;
- matriz `float32` sin `NaN` ni `Inf`;
- documentos vacíos;
- ejecución de extremo a extremo desde Parquet.

### Verificación mínima en otra computadora

```bash
git pull origin main
cd proyecto
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest tests/test_v1_correctness.py -q
python scripts/plot_h1.py
```

Resultado esperado para V1:

```text
18 passed
```

Cada integrante debe registrar su sistema operativo, versión de Python y el
resultado de `pytest`. No es necesario repetir el benchmark completo en todas
las computadoras; las mediciones oficiales deben permanecer en el mismo equipo
y bajo las mismas condiciones.

### Registro de reproducibilidad

| Integrante | Entorno | Resultado V1 | Estado |
| :--- | :--- | :--- | :--- |
| Mariana | Windows, Python 3.12.14 | 18 pruebas V1 aprobadas | Confirmado el 7/dic/2026 |
| Alan | WSL2, Python 3.12.3 | Generó benchmark y perfiles oficiales | Falta registrar `pytest` |
| Shaiel | Equipo personal | Pendiente | Falta ejecutar la verificación mínima |

Este registro debe actualizarse con la salida real de cada equipo; no deben
marcarse verificaciones como aprobadas sin haber ejecutado el comando.

## 7. Archivos de evidencia

- `results/h1/benchmark_v1.csv`: tabla para análisis y gráficas.
- `results/h1/benchmark_v1.json`: metadatos, corridas y firmas numéricas.
- `results/h1/profile_50k.txt`: perfil legible de 50k.
- `results/h1/profile_150k.txt`: perfil legible de 150k.
- `results/h1/profile_300k.txt`: perfil legible de 300k.
- `results/h1/plots/`: tres figuras listas para reporte o presentación.
- `scripts/plot_h1.py`: regeneración reproducible de las figuras.

## 8. Conclusión de H1

V1 es correcta, determinista y escala aproximadamente de forma lineal con el
número de documentos. La mayor parte del tiempo se dedica a operaciones por
documento y por token, mientras que la carga tiene un peso menor. El perfilado
respalda la estrategia de V2: distribuir en procesos la limpieza, tokenización,
conteo y construcción de bloques TF/DF, y reservar las reducciones globales
para contadores y vectores pequeños.
