# Especificacion de implementacion - Hito H2 (V2 con Dask)

## Alcance

V2 conserva exactamente el contrato numerico de V1 y cambia solamente la
estrategia de ejecucion. La tokenizacion y los conteos se distribuyen con Dask
Distributed bajo un patron Map-Reduce. La ejecucion real usa procesos con un
hilo por worker para evitar el GIL de Python.

## Flujo de V2

1. Se lee la columna `text` del Parquet de forma determinista.
2. El corpus se divide en particiones contiguas balanceadas (por defecto,
   cuatro particiones por worker).
3. **Map:** cada worker limpia, tokeniza y calcula un `Counter` local.
4. **Reduce:** los contadores se combinan en arbol; el cliente ordena por
   `(-frecuencia, termino)` y fija el vocabulario Top-1,000.
5. Cada worker construye el bloque TF `float32` y su vector DF `int32`.
6. El cliente ensambla los bloques en el orden original, suma los DF, calcula
   el IDF clasico y multiplica la matriz in-place.

Los tokens viven en los workers entre ambas fases y los bloques de matriz se
transfieren uno a uno. Esto evita reunir todo el corpus tokenizado y todos los
bloques densos simultaneamente en el proceso cliente.

## Criterios de correccion

```python
v1_vocab == v2_vocab
np.allclose(v1_matrix, v2_matrix, rtol=1e-5, atol=1e-6)
```

La suite sintetica se ejecuta con:

```bash
pytest -q
```

Para validar un Parquet real completo:

```bash
python scripts/validate_v2.py data/amazon_50k.parquet --workers 4
```

## Protocolo de benchmark H2

Primero deben existir las mediciones de H1 en
`results/h1/benchmark_v1.json`. Despues:

```bash
python scripts/benchmark_h2.py --workers 1 2 4 8 --repeats 5
```

Cada configuracion crea `LocalCluster(processes=True,
threads_per_worker=1)`. El tiempo de arranque del cluster no forma parte de la
medicion. Para cada escala se calculan:

- `speedup = tiempo_promedio_V1 / tiempo_promedio_V2`
- `eficiencia = speedup / numero_de_workers`

Los resultados se escriben incrementalmente en `results/h2/benchmark_v2.json`
y `results/h2/benchmark_v2.csv`. No deben inventarse valores si los datasets o
las mediciones H1 todavia no existen.

## Ejecucion completa para el equipo de medicion

Despues de actualizar el repositorio, Alan puede ejecutar todo H2 con:

```bash
bash scripts/run_h2_at_home.sh
```

El script reutiliza los Parquet y el benchmark H1 si ya existen. Si falta la
linea base, la genera antes de medir V2. Tambien acepta argumentos de
`benchmark_h2.py`; por ejemplo, para una prueba corta de infraestructura:

```bash
bash scripts/run_h2_at_home.sh --scales 50k --workers 1 2 --repeats 1
```
