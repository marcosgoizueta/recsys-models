# Preregistro: Etapa 5 en MovieLens 1M (prueba de la hipótesis de escala)

Versión 2, escrita el 30/11/2026 **antes** de entrenar cualquier modelo completo en ml-1m. La versión 1 (mismo día) fue revisada por el subagente `reviewer`, que encontró problemas bloqueantes en la inferencia y la regla de decisión. Esta versión los corrige. Cualquier cambio posterior se registra al final, con fecha y motivo.

Qué se vio antes de escribir esto: el piloto `--quick` (1 época por modelo, 1-2 en los Two-Tower ES; `results/quick/ml-1m/`) imprimió métricas de test que no informan sobre los modelos entrenados y no se usan para ninguna decisión. También se vio el NDCG@10 de popularidad en ml-1m (semilla 42), que es determinista y no depende de ninguna elección de este diseño. De ese piloto solo se usan los tiempos.

## Pregunta

En ml-latest-small (610 usuarios) los generativos tipo TIGER quedaron por debajo de los discriminativos con contenido y de la popularidad. La hipótesis de escala dice que esa desventaja se debe en parte al tamaño del dataset: con más usuarios e interacciones, la brecha debería achicarse.

## Diseño (fijado a priori)

- **Dataset:** ml-1m, con 6.040 usuarios, 3.706 películas con valoraciones y 1.000.209 valoraciones. Se carga con `src/recsys/datasets.py`. Con el split de la semilla 42 hay 5.969 usuarios evaluables en test y 5.769 en validación.
- **Protocolo:** el split temporal por usuario es idéntico al de la Etapa 5 (80/20, validación igual al último 10% de train_full, desempate aleatorio con semilla fija, Opción C). Relevante significa rating ≥ 3,5, que en ml-1m equivale a ≥ 4 porque los ratings son enteros.
- **Configuración heredada de ml-latest-small, sin reajuste:**
  - G1 y G2: L=100, política balanceada, lr 1e-3, dropout 0,1.
  - G3: L=20, política balanceada, lr 5e-4, dropout 0,2.
  - Misma arquitectura T5 (d_model 128, 4+4 capas).
  - Two-Tower y ranker con la configuración de las Etapas 3 y 4.
- **Lo único que se elige en ml-1m es el E\* de G1, G2 y G3**, cada uno con su propia parada por pérdida de validación. Se usa el procedimiento de la Fase 2c: train_core, evaluación cada 2 épocas, paciencia 3, mejora mínima 0,005, máximo 50 épocas, semilla 42. En ml-latest-small, G2 también corrió su propia parada (`run_stage5_fase2c.py:389`). Si una curva llega a 50 épocas sin activar la parada, se usa la mejor época observada y se declara. Los Two-Tower se reportan con dos protocolos: 30 épocas fijas y parada por validación en cada semilla.
- **Política balanceada:** se usa el mismo criterio que dio 35.087 en ml-latest-small, es decir, el total con un tope de 100 ventanas por usuario sobre train_core. En ml-1m da 386.775 ventanas. Como en ml-latest-small, ese total se calcula sobre train_core y se aplica al reentrenar con train_full.
- **Haz fijo en 50. Cinco semillas, de la 42 a la 46.** Se fija la cantidad por costo. El tiempo medido en el piloto proyecta unas 4,7 horas por semilla si E\* queda cerca del de ml-latest-small (estimación). **No se agregan semillas según lo que salga.**
- **Script:** `scripts/run_stage5_dataset.py`. Pasó la guardia de regresión: reproduce con diferencia 0 los 14 NDCG@10 publicados de la semilla 42 de ml-latest-small (`results/ml-latest-small/stage5_rerun/regression_check.json`). Cada JSON por semilla registra los hashes del código, de los embeddings, de este preregistro y de `epoch_selection.json`.

## Comparaciones primarias e inferencia

Las comparaciones primarias son tres. Todas usan NDCG@10, y se aplica la corrección de Holm sobre estas tres con α = 0,05:

1. **G1 − G3:** Semantic IDs contra token atómico.
2. **G1 − G2:** Semantic IDs contra IDs jerárquicos aleatorios.
3. **G1 − C2 con 30 épocas fijas:** el generativo contra el discriminativo con texto. C2 se fija ahora. No se elige el mejor discriminativo después de ver los resultados.

**Test primario.** Con 5 semillas, el test de signo y el de Wilcoxon por semillas no pueden bajar de p = 0,0625, así que Holm nunca rechazaría. Por eso el test primario es un **test de permutación pareado por usuario**, que se arma así:

1. Para cada usuario de test, se calcula su NDCG@10 en cada semilla y se promedia sobre las 5 semillas.
2. Se toma la diferencia entre los dos modelos que se comparan.
3. Se hace un test de permutación de signo bilateral sobre la media de esas diferencias: 10.000 permutaciones, generador con semilla 0.

**Descriptivo por semillas, no inferencial:** media ± desvío, diferencia pareada por semilla y cuántas semillas a favor. El bootstrap sobre solo 5 semillas tiene apenas 126 remuestras distintas, así que su IC se reporta como rango y no se usa para decidir.

**Secundarias, sin corrección y exploratorias:**

- G1 y G3 contra Two-Stage con 30 épocas.
- G1, G2 y G3 contra popularidad, con IC por usuarios.
- Cobertura, cola y popularidad media recomendada.
- Recall@50 en frío: se reporta pero no se interpreta (ver amenazas).

## Hipótesis de escala: estimador y regla de decisión

**Estimador.** En cada dataset se usa el NDCG@10 de cada usuario promediado sobre sus semillas (10 en ml-latest-small, 5 en ml-1m). Con eso se define la brecha relativa:

r = 1 − media_u(G1_u) / media_u(C2_u)

donde C2 es la versión de 30 épocas. Es un cociente de medias, no la media de cocientes por usuario, que quedaría indefinida cuando C2_u = 0. En ml-latest-small, el cociente de las medias por semilla da r ≈ 0,456. El valor exacto con el estimador por usuarios se calcula con los mismos scripts sobre `results/stage5/recs/`.

**Contraste.** Se mide Δr = r(ml-1m) − r(ml-latest-small). El IC95% sale de un **bootstrap jerárquico**, independiente en cada dataset, con B = 2.000:

1. se remuestrean las semillas con reemplazo;
2. dentro de ese remuestreo, se remuestrean los usuarios con reemplazo;
3. se recalcula r.

Así, la incertidumbre de r en ml-latest-small entra en el contraste y no se trata ese valor como una constante exacta.

**Efecto mínimo relevante:** una reducción de 0,10 en r, es decir, que la brecha se achique al menos un 22% de su valor en ml-latest-small.

**Regla de decisión:**

- **Apoya la hipótesis** si el límite superior del IC95% de Δr es menor que 0 **y** el estimador puntual de Δr es ≤ −0,10.
- **En contra** si el límite inferior del IC95% de Δr es ≥ 0, es decir, si la brecha no se achica.
- **No concluyente** en cualquier otro caso. Aun en ese caso, no se concluye que la escala no importe: ml-1m tiene unas 10 veces más interacciones, no los cientos de veces más de los benchmarks de TIGER.

**Chequeos de consistencia (fijados ahora).** Se calcula Δr también de otras dos formas:

- (i) con C2 entrenado con parada por validación en lugar de C2 con 30 épocas;
- (ii) con popularidad como referencia, usando r_pop = 1 − G1/Pop.

Además, se reporta el NDCG@10 absoluto de C2 y de popularidad en los dos datasets, para detectar si r se achica porque C2 empeora en lugar de porque G1 mejora. Si (i) o (ii) dan un Δr puntual de signo opuesto al principal, el resultado baja a «no concluyente».

**Predicción de quien escribe** (anotada para contrastarla después, no como hipótesis a defender): la brecha se achica algo, pero no llega al efecto mínimo, y los generativos siguen por debajo de C2, por las amenazas 1 y 2.

## Referencia en ml-latest-small

Fuente: `results/stage5/per_seed/` y `per_seed_30ep/`, 10 semillas, verificado por el `reviewer`.

- NDCG@10 medio: G1 0,0571; G2 0,0466; G3 0,0868; C2 con 30 épocas 0,1049; Two-Stage con 30 épocas 0,0957; popularidad 0,0821.
- Diferencias pareadas: G3−G1 +0,0296 (10/10), G1−G2 +0,0106 (8/10), C2−G1 +0,0478 (10/10).
- r por semilla: entre 0,342 y 0,583.

## Amenazas a la validez conocidas antes de correr

1. **Orden temporal poco informativo.** En ml-1m, el 77,4% de las valoraciones comparte el segundo exacto con otra del mismo usuario; en ml-latest-small era el 23%. Buena parte del orden de la secuencia la decide el desempate aleatorio. Eso perjudica a los modelos secuenciales (G1, G2 y G3) y no a los Two-Tower, y confunde la prueba de escala.
2. **La escala está confundida con la densidad y el tamaño del catálogo.** ml-1m tiene más usuarios pero menos películas (3.706 contra 9.724) y muchas más interacciones por película (unas 270 contra unas 8). Eso favorece a los modelos basados en IDs (G3 y los embeddings por ID de los Two-Tower) por sobre compartir contenido. Si la brecha se achica, puede deberse a la densidad y no a la «escala».
3. **Los generativos no usan todos los datos.** La política balanceada usa el 38% de las ventanas distintas disponibles en train_full y repite el 21% de las que usa (en ml-latest-small, 33% y 24%). Los Two-Tower usan todas las interacciones. Pasa en los dos datasets, pero limita el «10 veces más datos» que reciben de verdad los generativos.
4. **La jerarquía de Semantic IDs es casi plana en ml-1m.** Con el mismo código de 3 niveles de 256 sobre 3.706 películas (semilla 42), hay 256 códigos distintos en el nivel 1 y 2.982 prefijos distintos en los niveles 1 y 2. Por debajo del primer nivel se comparte muy poco contenido.
5. **Contexto truncado.** El tope de 150 tokens hace que G1 y G2 vean unas 37 películas del historial (4 tokens por película) aunque L=100, igual que en ml-latest-small.
6. **Sin reajuste.** La configuración y el tamaño del modelo son heredados. Con más datos podrían convenir un modelo más grande, otro lr u otra política. E\* se elige con una sola semilla (42), igual que en ml-latest-small. C2 con 30 épocas también hereda su cantidad de épocas de un dataset unas 10 veces más chico.
7. **Población y relevancia distintas.** En ml-1m todos los usuarios tienen al menos 20 valoraciones y «relevante» equivale a ≥ 4.
8. **Cold-start no evaluable en ml-1m.** Solo hay 39 películas fuera de train_full, con 18 relevantes en test.
9. **Cinco semillas.** El nivel de semilla tiene poca potencia. Por eso la inferencia primaria es por usuario.

## Registro de cambios

- v1 → v2 (30/11/2026, antes de cualquier corrida completa): se corrigieron el test primario, el estimador y la regla de decisión de r, el E\* de G2 (lo elige por su cuenta, como en la Fase 2c) y se agregaron las amenazas 2, 3, 4 y 7. Motivo: revisión del `reviewer`.
