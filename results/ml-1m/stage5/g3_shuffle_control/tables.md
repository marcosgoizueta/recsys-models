# Control de orden mezclado de G3: tablas generadas

Generado por `scripts/control_g3_shuffle.py`. ml-1m, semillas 42-46, 5969 usuarios.

| Variante | NDCG@10 medio | Por semilla |
|---|---|---|
| shuf_beam | 0.0886 | 0.0882, 0.0905, 0.0862, 0.0897, 0.0883 |
| shuf_exact | 0.0887 | 0.0890, 0.0907, 0.0864, 0.0896, 0.0879 |
| pub_beam | 0.0878 | 0.0906, 0.0869, 0.0873, 0.0895, 0.0849 |
| pub_exact | 0.0887 | 0.0911, 0.0873, 0.0886, 0.0905, 0.0860 |
| pop | 0.0917 | 0.0917, 0.0917, 0.0917, 0.0917, 0.0917 |

| Comparación (exploratoria) | Dif. media | Semillas a favor | IC95 usuarios | p perm. |
|---|---|---|---|---|
| shuf_beam - pub_beam | +0.0008 | 3/5 | [-0.0009, +0.0023] | 0.3633 |
| shuf_exact - pub_exact | +0.0000 | 2/5 | [-0.0017, +0.0016] | 0.9609 |
| shuf_beam - pop | -0.0031 | 0/5 | [-0.0040, -0.0021] | 0.0001 |
| shuf_exact - pop | -0.0029 | 0/5 | [-0.0039, -0.0020] | 0.0001 |
