# Tablas generadas: Etapa 5 en ml-1m (5 semillas, 42-46)

Generado por `scripts/analyze_ml1m_scale.py` desde `results/ml-1m/stage5/` y `results/stage5/`. Usuarios evaluados: ml-1m 5969, ml-latest-small 592. Autochequeo: 105 NDCG@10 recalculados desde las listas guardadas (ml-1m 35, ml-latest-small 70; modelos C2_30ep, C2_ES, G1, G2, G3, Popularity, TwoStage_30ep), máx. |dif| = 0.0e+00. Los demás modelos de ml-1m se toman de sus JSON sin recálculo.

## Descriptivo por semillas (media ± desvío, K indicado en la métrica)

| Modelo | NDCG@10 | Recall@10 | Recall@50 | Cob@10 | Cola@10 | Recall@50 frío |
|---|---|---|---|---|---|---|
| ES_Two-Stage | 0.1086 ± 0.0009 | 0.0743 ± 0.0007 | 0.2364 ± 0.0009 | 0.3280 ± 0.0060 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| ES_Two-Tower_A | 0.1176 ± 0.0010 | 0.0722 ± 0.0012 | 0.2364 ± 0.0009 | 0.2252 ± 0.0066 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| ES_Two-Tower_B | 0.1052 ± 0.0026 | 0.0661 ± 0.0021 | 0.2164 ± 0.0044 | 0.2635 ± 0.0250 | 0.0003 ± 0.0001 | 0.0167 ± 0.0272 |
| ES_Two-Tower_C2 | 0.1072 ± 0.0042 | 0.0668 ± 0.0045 | 0.2250 ± 0.0125 | 0.2607 ± 0.0337 | 0.0001 ± 0.0001 | 0.0083 ± 0.0114 |
| ES_Two-Tower_D2 | 0.1088 ± 0.0008 | 0.0676 ± 0.0013 | 0.2277 ± 0.0020 | 0.2345 ± 0.0036 | 0.0001 ± 0.0000 | 0.1292 ± 0.0373 |
| FP_Two-Stage | 0.1026 ± 0.0012 | 0.0743 ± 0.0009 | 0.2650 ± 0.0014 | 0.4467 ± 0.0013 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| FP_Two-Tower_A | 0.1194 ± 0.0015 | 0.0805 ± 0.0011 | 0.2650 ± 0.0014 | 0.3544 ± 0.0034 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| FP_Two-Tower_B | 0.1080 ± 0.0013 | 0.0702 ± 0.0005 | 0.2334 ± 0.0014 | 0.3548 ± 0.0043 | 0.0002 ± 0.0001 | 0.0292 ± 0.0316 |
| FP_Two-Tower_C2 | 0.1131 ± 0.0009 | 0.0759 ± 0.0008 | 0.2505 ± 0.0014 | 0.3716 ± 0.0040 | 0.0001 ± 0.0000 | 0.0125 ± 0.0186 |
| FP_Two-Tower_D2 | 0.1148 ± 0.0013 | 0.0767 ± 0.0016 | 0.2538 ± 0.0019 | 0.3227 ± 0.0019 | 0.0001 ± 0.0001 | 0.1333 ± 0.0760 |
| G1 | 0.0540 ± 0.0030 | 0.0354 ± 0.0026 | 0.1692 ± 0.0074 | 0.0604 ± 0.0142 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| G2 | 0.0448 ± 0.0127 | 0.0271 ± 0.0069 | 0.1360 ± 0.0069 | 0.0248 ± 0.0026 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| G3_beam | 0.0878 ± 0.0023 | 0.0513 ± 0.0013 | 0.1737 ± 0.0035 | 0.0423 ± 0.0028 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| G3_exact | 0.0887 ± 0.0021 | 0.0516 ± 0.0013 | 0.1737 ± 0.0035 | 0.0413 ± 0.0019 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Popularity | 0.0917 ± 0.0000 | 0.0481 ± 0.0000 | 0.1702 ± 0.0000 | 0.0318 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

Azar (ml-1m): NDCG@10 esperado 0.0055, cobertura@10 1.0000, cola@10 0.1144, recall@50 en frío 0.015701124611980546.

## Comparaciones primarias (NDCG@10; test de permutación por usuario, Holm sobre 3)

| Comparación | Dif. media | Semillas a favor | IC95 usuarios | p perm. | p Holm | Rechaza 0,05 |
|---|---|---|---|---|---|---|
| G1-G3 | -0.0338 | 0/5 | [-0.0361, -0.0314] | 0.0001 | 0.0003 | sí |
| G1-G2 | +0.0092 | 4/5 | [+0.0077, +0.0106] | 0.0001 | 0.0003 | sí |
| G1-C2_30ep | -0.0591 | 0/5 | [-0.0622, -0.0559] | 0.0001 | 0.0003 | sí |

## Secundarias (exploratorias, sin corrección)

| Comparación | Dif. media | Semillas a favor | IC95 usuarios | p perm. |
|---|---|---|---|---|
| G1-TwoStage_30ep | -0.0486 | 0/5 | [-0.0513, -0.0460] | 0.0001 |
| G3-TwoStage_30ep | -0.0148 | 0/5 | [-0.0181, -0.0114] | 0.0001 |
| G1-Popularity | -0.0376 | 0/5 | [-0.0409, -0.0345] | 0.0001 |
| G2-Popularity | -0.0468 | 0/5 | [-0.0500, -0.0438] | 0.0001 |
| G3-Popularity | -0.0038 | 0/5 | [-0.0058, -0.0019] | 0.0002 |

## Hipótesis de escala: r = 1 − media(G1)/media(referencia), bootstrap jerárquico (semillas × usuarios)

| Referencia | r ml-latest-small | r ml-1m | Δr | IC95 Δr |
|---|---|---|---|---|
| C2 30 épocas (principal) | 0.4555 | 0.5225 | +0.0670 | [-0.0096, +0.1530] |
| C2_ES (consistencia) | 0.4487 | 0.4960 | +0.0473 | [-0.0242, +0.1227] |
| Popularity (consistencia) | 0.3036 | 0.4107 | +0.1071 | [+0.0086, +0.2306] |

Veredicto según la regla preregistrada: **no concluyente** (principal: no concluyente).

NDCG@10 absoluto (media por usuario y semilla):

| Dataset | G1 | C2 30 ép. | C2 ES | Popularidad |
|---|---|---|---|---|
| ml-1m | 0.0540 | 0.1131 | 0.1072 | 0.0917 |
| ml-latest-small | 0.0571 | 0.1049 | 0.1036 | 0.0821 |

## Control de G3 contra un modelo de frecuencias (validación, ml-1m, semilla 42)

Entropía cruzada: frecuencias 7.6294; G3 (mejor época) 7.6355; uniforme 8.2177; 81086 objetivos de validación.
