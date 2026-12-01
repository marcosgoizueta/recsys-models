# Control de orden mezclado de G3: resultado

01/12/2026. Es un análisis exploratorio, posterior al preregistro principal. El diseño y la lectura se fijaron antes de correr, en `design.md`. Todas las cifras salen de `results.json`, `tables.md` y `per_seed/*.json`, que genera `scripts/control_g3_shuffle.py`.

## Qué se corrió

Se ejecutó `py -3.11 scripts/control_g3_shuffle.py` en una RTX 4060 Laptop. Cada semilla tardó entre 21,6 y 27,5 minutos (`run.log`). El script reentrena G3 en ml-1m, semillas 42 a 46, con la configuración y las épocas de la corrida principal (L=20, política balanceada, lr 5e-4, dropout 0,2, E\*=6), pero con el historial de train_full de cada usuario mezclado al azar. Esa mezcla se usa tanto para armar las ventanas de entrenamiento como para el contexto de test.

Se evaluó con 5.969 usuarios, los mismos relevantes y las mismas películas vistas excluidas que en la corrida principal. El script verifica dos cosas antes de seguir: que el total de ventanas siga siendo 386.775 y que cada historial mezclado tenga exactamente las mismas películas que el original.

## Resultado

| Variante | NDCG@10 |
|---|---|
| G3 mezclado, ranking exacto | 0,0887 |
| G3 mezclado, haz | 0,0886 |
| G3 publicado, ranking exacto | 0,0887 |
| G3 publicado, haz | 0,0878 |
| Popularidad | 0,0917 |

Diferencias pareadas por usuario, en las 5 semillas:

| Comparación | Diferencia media | Semillas a favor del mezclado | IC95% por usuarios | p de permutación |
|---|---|---|---|---|
| Mezclado − publicado, ranking exacto | +0,0000 | 2 de 5 | [−0,0017, +0,0016] | 0,96 |
| Mezclado − publicado, haz | +0,0008 | 3 de 5 | [−0,0009, +0,0023] | 0,36 |
| Mezclado − popularidad, ranking exacto | −0,0029 | — | [−0,0039, −0,0020] | — |
| Mezclado − popularidad, haz | −0,0031 | — | [−0,0040, −0,0021] | — |

Las diferencias con el G3 publicado cambian de signo según la semilla.

## Lectura, según lo fijado en `design.md`

El G3 mezclado es indistinguible del G3 publicado: el IC por usuarios contiene el 0 y la diferencia media en el ranking exacto es prácticamente nula. Por lo tanto, **G3 no aprovecha ni el orden ni la recencia de la secuencia en ml-1m.** Lo que aprende sale de qué películas aparecen juntas en un historial, no de en qué orden aparecen.

Esto es coherente con la amenaza 1 del preregistro: el 77,4% de las valoraciones empata en timestamp, así que el orden aporta poca información. También es coherente con el Jaccard alto contra popularidad. Lo que este control **no** permite concluir es que el orden sea ruido en general: solo muestra que este modelo, con esta configuración, no lo usa.

Hay una consecuencia para la tesis. En ml-1m, un modelo «secuencial» no saca ventaja de la secuencia. Por eso, en este dataset, la comparación entre generativos y discriminativos no mide el valor de modelar el orden.

## Comprobado y no comprobado

- **Comprobado** (ml-1m, 5 semillas emparejadas, test por usuario sin corrección por comparaciones múltiples): mezclar el historial no cambia de forma detectable el NDCG@10 de G3. El IC por usuarios de la diferencia en el ranking exacto es [−0,0017, +0,0016].
- **Hipótesis:** que lo mismo vale para G1 y G2, que usan la misma arquitectura y el mismo tipo de ventanas. No se midió.
- **Hipótesis:** que en un dataset con orden más informativo (menos empates) G3 sí lo aprovecharía. No se midió.
- **Declarado:** se usaron 5 semillas y no 10, para emparejar con los G3 existentes, aunque el tiempo por semilla permitía 10 según la regla del proyecto.
