# Control de contexto de G3: tablas generadas

Generado por `scripts/control_g3_context.py`. ml-1m, semillas 42-46, 5969 usuarios. Guardias (contexto 150 reproduce lo publicado): 6 OK, máx. |dif| = 0.0e+00.

| Variante | NDCG@10 medio | Por semilla |
|---|---|---|
| exact_20 | 0.0906 | 0.0907, 0.0896, 0.0908, 0.0911, 0.0909 |
| beam_20 | 0.0901 | 0.0907, 0.0890, 0.0894, 0.0906, 0.0908 |
| exact_150 | 0.0887 | 0.0911, 0.0873, 0.0886, 0.0905, 0.0860 |
| beam_150_pub | 0.0878 | 0.0906, 0.0869, 0.0873, 0.0895, 0.0849 |
| pop | 0.0917 | 0.0917, 0.0917, 0.0917, 0.0917, 0.0917 |

| Comparación (exploratoria) | Dif. media | Semillas a favor | IC95 usuarios | p perm. |
|---|---|---|---|---|
| exact_20 - exact_150 | +0.0019 | 4/5 | [+0.0007, +0.0031] | 0.0017 |
| beam_20 - beam_150_pub | +0.0023 | 5/5 | [+0.0012, +0.0035] | 0.0002 |
| exact_20 - pop | -0.0011 | 0/5 | [-0.0028, +0.0007] | 0.2334 |
| beam_20 - pop | -0.0015 | 0/5 | [-0.0032, +0.0002] | 0.0915 |

ml-latest-small, semilla 42 (descriptivo, 592 usuarios): exact_20 0.0769, beam_20 0.0755, exact_150 0.0842, beam_150_pub 0.0832
