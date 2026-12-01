# Reporte: Etapa 5 en MovieLens 1M (prueba de la hipótesis de escala)

Fecha: 01/12/2026. Versión 2, con las correcciones de la revisión del subagente `reviewer`.

El diseño está preregistrado en `preregistration.md` (v2, commit `63d70d4`), escrito antes de cualquier corrida completa. Todas las cifras de este reporte salen de `scale_analysis.json` y `scale_analysis_tables.md`, que genera `scripts/analyze_ml1m_scale.py` a partir de los JSON y las listas guardadas en disco. El hash del script queda registrado en `scale_analysis.json` → `meta`.

## 1. Qué se ejecutó

**Selección de épocas.** Comando: `py -3.11 scripts/run_stage5_dataset.py --dataset ml-1m --select-epochs`. Corrió con la semilla 42, sobre train_core, con parada temprana por pérdida de validación. Las salidas son `epoch_selection.json` y `epoch_selection/*_curve.json`.

**Corrida principal.** Comando: `py -3.11 scripts/run_stage5_dataset.py --dataset ml-1m --seeds 42 43 44 45 46`.

- 15 modelos por semilla, entre 125 y 134 minutos por semilla (`run_seeds.log`).
- RTX 4060 Laptop, torch 2.6.0+cu124.
- El orquestador que corrió es el del commit `63d70d4`. Después de la corrida solo se le corrigió un docstring.
- Los metadatos marcan `63d70d4+dirty` porque había cambios sin commitear en el árbol de trabajo. Esos metadatos no registran qué archivos eran: la afirmación de que no había cambios de código **no está verificada a partir de los metadatos**.
- Lo que sí registran los 75 JSON es el hash de cada archivo de código, y son idénticos en todos. También coinciden los hashes de los embeddings (`7b8ed76bf746f3fb`), del preregistro (`74c06345dd48aa49`, igual al archivo commiteado) y de la selección de épocas (`83786c832c9ebf18`).
- Esos hashes se calculan sobre los bytes del archivo en Windows (fin de línea CRLF), así que no se pueden reproducir desde un checkout de Linux o de Colab.

**Análisis.** Comando: `py -3.11 scripts/analyze_ml1m_scale.py`. El autochequeo recalcula el NDCG@10 de cada usuario a partir de las listas top-50 guardadas y lo compara con el valor publicado:

- **Qué se chequeó:** 105 valores en total. En ml-1m son 35 (G1, G2, G3 con haz, C2 con 30 épocas, C2 con parada temprana, Two-Stage con 30 épocas y popularidad, en 5 semillas). En ml-latest-small son 70: los mismos 6 modelos en 10 semillas, más la popularidad en 10 semillas contra `final_comparison.json`.
- **Resultado:** la diferencia máxima fue 0.
- **Qué no se chequeó:** los otros 8 modelos de ml-1m (A, B, D2, Two-Stage con parada temprana, G3 exacto, etc.) se toman de sus JSON sin recalcular.

**Configuración.**

- Heredada de ml-latest-small sin reajuste:
  - G1 y G2: L=100, política balanceada, lr 1e-3, dropout 0,1.
  - G3: L=20, política balanceada, lr 5e-4, dropout 0,2.
  - Two-Tower y ranker: los de las Etapas 3 y 4.
- E\* elegido en validación en ml-1m: G1 8, G2 2 y G3 6 (en ml-latest-small fueron 18, 18 y 16).
- Two-Tower con parada temprana: E\* = 2 en las 5 semillas para A; 1, 2, 2, 4 y 2 para C2.
- Haz 50.

## 2. Población y métricas

- **Usuarios evaluados:** 5.969 en ml-1m y 592 en ml-latest-small. Son los mismos usuarios, con los mismos relevantes, en todas las semillas (el script lo verifica).
- **Relevante:** rating ≥ 3,5, que en ml-1m equivale a ≥ 4.
- **NDCG@10 y recall@K:** se calculan sobre la lista que produce cada modelo. Para los Two-Tower y la popularidad es el ranking completo de las películas no vistas en train_full. G1, G2 y G3 con haz recomiendan lo que encuentra la búsqueda en haz de ancho 50. Two-Stage reordena los 50 primeros candidatos del retrieval.
- **Cobertura@10:** películas distintas en el top-10 de todos los usuarios, dividido por el catálogo (3.706).
- **Cola@10:** fracción del top-10 formada por películas con 0 a 5 interacciones en train.

## 3. Líneas base

- **Popularidad:** NDCG@10 de 0,0917 en ml-1m (0,0821 en ml-latest-small), con cobertura@10 de 0,0318.
- **Azar en ml-1m** (`random_baseline.json` y `scale_analysis.json`):
  - NDCG@10 esperado: 0,0055 (cálculo analítico).
  - Cobertura@10: 1,0000. Diez películas al azar para cada uno de los 5.969 usuarios cubren las 3.706 películas del catálogo.
  - Cola@10: 0,1144.
  - Recall@50 en frío: 0,0157.

## 4. Resultados

La tabla completa (media ± desvío en 5 semillas, todos los modelos) está en `scale_analysis_tables.md`. El orden que sigue es descriptivo; ningún test lo respalda salvo las comparaciones preregistradas.

| Modelo | NDCG@10 |
|---|---|
| Two-Tower A, 30 épocas | 0,1194 ± 0,0015 |
| D2, 30 épocas | 0,1148 ± 0,0013 |
| C2, 30 épocas | 0,1131 ± 0,0009 |
| Two-Stage, 30 épocas | 0,1026 ± 0,0012 |
| Popularidad | 0,0917 |
| G3 con ranking exacto | 0,0887 ± 0,0021 |
| G3 con haz | 0,0878 ± 0,0023 |
| G1 | 0,0540 ± 0,0030 |
| G2 | 0,0448 ± 0,0127 |

**Comparaciones primarias.** Test de permutación pareado por usuario sobre el NDCG@10 de cada usuario promediado en las 5 semillas, con corrección de Holm sobre 3 comparaciones. Las tres se rechazan. En las tres, el p de permutación es 1/10.001 ≈ 1e-4, que es el mínimo que se puede obtener con 10.000 permutaciones.

| Comparación | Diferencia media | Semillas a favor de G1 | IC95% por usuarios |
|---|---|---|---|
| G1 − G3 | −0,0338 | 0 de 5 | [−0,0361, −0,0314] |
| G1 − G2 | +0,0092 | 4 de 5 (la semilla 45 da −0,0112) | [+0,0077, +0,0106] |
| G1 − C2, 30 épocas | −0,0591 | 0 de 5 | [−0,0622, −0,0559] |

Este test trata como fijos los 5 modelos entrenados de cada variante. No incluye la variación que aparecería al reentrenar más veces.

**Comparaciones secundarias** (exploratorias, sin corrección):

| Comparación | Diferencia media | IC95% por usuarios |
|---|---|---|
| G1 − popularidad | −0,0376 | [−0,0409, −0,0345] |
| G2 − popularidad | −0,0468 | [−0,0500, −0,0438] |
| G3 − popularidad | −0,0038 | [−0,0058, −0,0019] |
| G3 − Two-Stage, 30 épocas | −0,0148 | [−0,0181, −0,0114] |

**Hipótesis de escala.** Se mide con r = 1 − media(G1)/media(C2 con 30 épocas):

- r vale 0,4555 en ml-latest-small y 0,5225 en ml-1m.
- Δr = +0,0670, con IC95% por bootstrap jerárquico (semillas × usuarios) de [−0,0096, +0,1530].
- **Veredicto según la regla preregistrada: no concluyente.** El IC contiene el 0, así que no se cumple la condición de «en contra», y tampoco la de «apoya».
- **Lectura posterior a ver los datos, rotulada como tal:**
  - El límite inferior del IC (−0,0096) está muy por encima del efecto mínimo preregistrado (−0,10). Por lo tanto, los datos excluyen una reducción relevante de la brecha.
  - La estimación puntual va en la dirección opuesta a la hipótesis.

**Chequeos de consistencia.**

- Con C2 entrenado con parada temprana: Δr = +0,0473, con IC [−0,0242, +0,1227].
- Con la popularidad como referencia: Δr = +0,1071, con IC [+0,0086, +0,2306].
- Los dos tienen el mismo signo que el principal, así que el veredicto no baja.

**NDCG@10 absoluto** (media por usuario y semilla):

| Dataset | G1 | C2, 30 épocas | C2, parada temprana | Popularidad |
|---|---|---|---|---|
| ml-1m | 0,0540 | 0,1131 | 0,1072 | 0,0917 |
| ml-latest-small | 0,0571 | 0,1049 | 0,1036 | 0,0821 |

G1 baja poco (de 0,0571 a 0,0540), mientras que C2 y la popularidad suben. El aumento de r viene sobre todo del lado de C2 y de la popularidad, no de que G1 empeore mucho.

**Control de G3 contra un modelo de frecuencias** (validación de ml-1m, semilla 42, 81.086 objetivos):

| Modelo | Entropía cruzada |
|---|---|
| Frecuencia de cada película en train_core (suavizado +1) | 7,6294 |
| G3 en su mejor época | 7,6355 |
| Predicción uniforme | 8,2177 |

Son los mismos objetivos y el mismo train_core, y G3 predice un solo token por película, así que las dos pérdidas se pueden comparar. **G3 no es mejor que el modelo de frecuencias.** La diferencia (0,006) es del orden del error de redondeo de bf16, en el que se calculó la pérdida de G3, así que no hay que leer que sea peor.

**Latencia por usuario, semilla 42.** Es solo una referencia y depende del hardware: G1 96 ms, G2 98 ms, G3 con haz 72 ms y G3 exacto 11 ms.

## 5. Cambios respecto del reporte anterior

Es el primer reporte de ml-1m y no cambia ninguna cifra publicada de ml-latest-small. Agrega:

- r por usuario en ml-latest-small: 0,4555, coherente con el 0,456 del preregistro;
- r con C2 entrenado con parada temprana: 0,4487;
- la popularidad de ml-latest-small, recalculada con chequeo automático contra `final_comparison.json`.

Cambios respecto de la versión 1 de este reporte (sin cambios en los números del análisis):

- se corrigió el desglose del autochequeo;
- la hipótesis de escala y las comparaciones contra la popularidad salieron de «comprobado»;
- se agregaron la tabla de NDCG absoluto, el NDCG esperado del azar y la amenaza del contexto de G3;
- se dejó de interpretar el recall en frío.

## 6. Autoauditoría

- **Autochequeo:** 105 de 105 NDCG recalculados coinciden con lo publicado, con diferencia 0. El detalle está en la sección 1.
- **Popularidad:** tiene desvío 0 entre semillas, como corresponde porque es determinista.
- **Cola@10:** da prácticamente 0 en todos los modelos de ml-1m. Es coherente con un catálogo denso: aun al azar, solo el 11,44% del top-10 cae en la cola.
- **Recall@50 en frío:** se reporta pero no se interpreta, como estaba preregistrado. Hay solo 18 relevantes fríos.
- **Varianza de G2:** su desvío (0,0127) es cuatro veces el de G1. G2 entrena solo 2 épocas, porque su pérdida de validación sube desde la época 4 (`epoch_selection/G2_curve.json`).
- **Two-Tower A con parada temprana:** elige E\* = 2 en las 5 semillas, el mismo patrón que en ml-latest-small (sección 7.6 de `CLAUDE.md`).
- **Densidad del catálogo:**
  - En train_full hay 798.948 / 3.706 ≈ 216 interacciones por película en ml-1m, contra 80.621 / 9.724 ≈ 8,3 en ml-latest-small. Eso concilia el «unas 8» del preregistro.
  - Contando todas las valoraciones: ≈ 270 contra ≈ 10.
- **Predicción de quien escribe**, anotada en el preregistro: «la brecha se achica algo». **Resultó incorrecta**, porque la estimación puntual crece.
- **Discrepancias abiertas:**
  1. El estado `+dirty` de la corrida no está verificado a partir de los metadatos (sección 1).
  2. Los hashes de código solo se pueden reproducir con fin de línea CRLF.
  3. 8 de los 15 modelos de ml-1m no tienen recálculo independiente de su NDCG.
  4. El desajuste de contexto de G3 (ver la sección 7).

## 7. Comprobado, hipótesis y no comprobado

**Comprobado**, dentro de este diseño, con 5 modelos entrenados por variante y 5.969 usuarios:

- En ml-1m, G1 rinde menos que G3 y que C2 entrenado con 30 épocas, y las dos diferencias pasan la corrección de Holm con 0 de 5 semillas a favor de G1.
- G1 rinde más que G2 y la diferencia pasa Holm, pero con 4 de 5 semillas a favor. Además, G2 entrenó solo 2 épocas, así que esa ventaja puede deberse en parte a que G2 quedó subentrenado y no al valor de los Semantic IDs. Esto último es una hipótesis.

**Resultado de la hipótesis de escala:** no concluyente según la regla preregistrada. Leído después de ver los datos, el IC excluye una reducción relevante de la brecha.

**Exploratorio**, sin corrección por comparaciones múltiples: G1, G2 y G3 quedan por debajo de la popularidad.

**Hipótesis no probadas:**

- **Que G3 aprende poco más que la popularidad.** Lo sugieren su pérdida de validación, igual a la del modelo de frecuencias, y su NDCG, apenas por debajo de la popularidad. Hay una explicación alternativa: el desajuste de contexto. G3 entrena con ventanas de L=20 películas, pero en validación y en test recibe hasta 150 películas, porque usa un token por película y el tope es de 150 tokens. Esto viene heredado del código congelado y también afecta a ml-latest-small. Se declara como amenaza a la validez y no se corrige.
- **Que el Two-Tower de solo IDs rinde más en ml-1m por la densidad del catálogo** (amenaza 2 del preregistro). No se aisló.
- **Que el orden temporal poco informativo de ml-1m**, con 77,4% de timestamps empatados, **perjudica a los modelos secuenciales** (amenaza 1).

**No comprobado:**

- la hipótesis de escala para tamaños mucho mayores, o con modelos más grandes y reajustados;
- el cold-start en ml-1m.

## 8. Preguntas abiertas

1. **¿Conviene un control que separe el efecto del orden del efecto de la escala?** Por ejemplo, reentrenar G3 con el historial de cada usuario mezclado al azar. Llevaría unas 1,5 h de GPU por semilla (estimación). Un control del desajuste de contexto de G3, evaluándolo con L=20, sería más barato.
2. **¿Cómo se presenta el cambio de mejor discriminativo** (C2 en ml-latest-small, A en ml-1m) sin convertirlo en una conclusión post hoc?
