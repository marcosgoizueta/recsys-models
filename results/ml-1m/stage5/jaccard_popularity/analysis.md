# Jaccard@10 contra popularidad: resultado

01/12/2026. Medición descriptiva y exploratoria. La definición y el criterio de lectura quedaron fijados en el docstring de `scripts/jaccard_vs_popularity.py` antes de ver los resultados. Todas las cifras salen de `results.json` y `tables.md`.

**Qué se midió.** Para cada usuario y semilla se compararon dos top-10: el del modelo y el de popularidad, en ambos casos sin las películas ya vistas. Las tres medidas son:

- **Jaccard@10:** películas en común sobre películas distintas entre las dos listas.
- **Solapamiento@10:** películas en común sobre 10.
- **Top-10 idéntico:** la fracción de usuarios cuyas dos listas tienen exactamente las mismas películas.

Las listas son las top-50 guardadas:

- ml-1m: semillas 42 a 46, 5.969 usuarios.
- ml-latest-small: semillas 42 a 51, 592 usuarios.

Las listas de G3 con contexto 20 no se guardaron, así que no se incluyen.

**ml-1m.** G3 es, por lejos, el modelo cuyas recomendaciones más se parecen a las de popularidad. Comparte en promedio 5,9 de sus 10 películas con el top-10 de popularidad.

| Modelo | Jaccard@10 | IC95% por usuarios | Solapamiento@10 |
|---|---|---|---|
| G3, ranking exacto | 0,4472 ± 0,0679 | [0,4432, 0,4512] | 0,5852 |
| G3, haz | 0,4332 | — | 0,5722 |
| Two-Tower A con parada temprana | 0,2019 | — | 0,3120 |
| C2 con parada temprana | 0,1650 | — | 0,2601 |
| Discriminativos con 30 épocas | 0,111 a 0,126 | — | 0,18 a 0,21 |
| G1 | 0,0998 | — | 0,1720 |
| G2 | 0,0904 | — | 0,1543 |
| Two-Stage con 30 épocas | 0,0657 | — | 0,1150 |

Aun así, G3 no es una copia de la popularidad. Solo el 0,26% de los usuarios recibe exactamente el mismo top-10. Además, el desvío entre semillas es grande (0,068): algunas semillas de G3 se parecen bastante más a la popularidad que otras.

**ml-latest-small.** El más parecido a la popularidad es el Two-Tower A con parada temprana (0,4255), y G3 viene después (0,3068 exacto y 0,2984 con haz). Coincide con lo que ya se sabía: el A con parada temprana se comporta casi como popularidad (sección 7.6 de `CLAUDE.md`).

**Lectura según el criterio fijado.** El criterio pedía dos condiciones para apoyar que G3 aprende «esencialmente popularidad».

1. **Que su Jaccard sea claramente mayor que el de los discriminativos.** Se cumple en ml-1m: duplica al más cercano, con intervalos que no se superponen.
2. **Que sea cercano a 1.** No se cumple: es 0,45, y las listas casi nunca son idénticas.

Por lo tanto, la hipótesis fuerte no se sostiene. Lo que los datos sí apoyan es una versión más débil: en ml-1m, G3 es el modelo con el sesgo de popularidad más fuerte entre los evaluados. Más de la mitad de su top-10 es el top-10 de popularidad, y el resto de sus recomendaciones rinde, en promedio, más o menos lo mismo que las películas populares a las que reemplaza. Eso último es lo que deja a su NDCG indistinguible del de popularidad. Esta explicación del NDCG es una interpretación, no algo medido.

**Comprobado y no comprobado.**

- **Comprobado (descriptivo):** en ml-1m, G3 se solapa con la popularidad en el 58% de su top-10, entre 2 y 4 veces más que cualquier otro modelo.
- **No comprobado:** que G3 aprenda «solo» popularidad. Lo contradice el Jaccard de 0,45. El mecanismo de por qué el resto de sus recomendaciones no mejora el NDCG tampoco está comprobado.
- **No medido:** el solapamiento con contexto 20, porque esas listas no se guardaron.
