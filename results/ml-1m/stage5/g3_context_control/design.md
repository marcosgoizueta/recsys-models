# Control de contexto de G3: diseño (escrito antes de correr)

01/12/2026. Lo pidió el usuario después del reporte `scale_report.md` v2 (pregunta abierta 1). Es un análisis **exploratorio y posterior al preregistro principal**: no cambia ninguna conclusión preregistrada.

## Pregunta

G3 entrena con ventanas de L=20 películas, pero en la evaluación publicada recibe hasta 150 tokens de historial, es decir, hasta 150 películas, porque G3 usa un token por película. ¿Ese desajuste explica que G3 rinda apenas por debajo de la popularidad?

## Diseño

- **Modelos:** los checkpoints de G3 ya entrenados de ml-1m, semillas 42 a 46 (`models/ml-1m/seed_<s>/G3.pt`). No se reentrena nada.
- **Tratamiento:** evaluar en test con el historial truncado a las últimas 20 películas (`max_tokens=20`), con haz 50 y con ranking exacto.
- **Referencia:** la evaluación publicada, con `max_tokens=150`.
- **Guardias:**
  - Con `max_tokens=150`, el ranking exacto de cada checkpoint tiene que reproducir el NDCG@10 publicado de `G3_exact` en las 5 semillas.
  - Con el haz, se reproduce solo la semilla 42, por costo.
  - Si una guardia falla, el control se aborta.
- **Comparación:** NDCG@10 por usuario promediado en las 5 semillas. Se calculan la diferencia «contexto 20 − contexto 150» y la diferencia «contexto 20 − popularidad». Para cada una:
  - test de permutación de signo por usuario (10.000 permutaciones);
  - IC95% bootstrap por usuarios;
  - cantidad de semillas a favor.
- **Sin corrección por comparaciones múltiples:** el control es exploratorio.
- **Además, una sola semilla (descriptivo):** lo mismo para G3 de ml-latest-small, semilla 42 (`models/ml-latest-small/seed_42/G3.pt`).

## Lectura fijada de antemano

- **Si con contexto 20 G3 mejora y su IC por usuarios excluye el 0:** el desajuste perjudicaba a G3. Entonces «G3 ≈ popularidad» es, al menos en parte, un artefacto de la evaluación heredada.
  - En ese caso hay que documentar que la evaluación publicada de G3 tiene ese sesgo en los dos datasets.
  - Las cifras publicadas no se reemplazan: la de contexto 20 se reporta como sensibilidad.
- **Si no mejora:** el desajuste no explica el rendimiento de G3, y la hipótesis «G3 aprende poco más que la popularidad» queda con una explicación alternativa menos.

## Limitación conocida

La pérdida de validación no se puede volver a medir con contexto 20 sin reentrenar: el modelo de la selección de épocas no se guardó, y los checkpoints finales entrenaron con train_full, que incluye la validación. Por eso el control mide solo NDCG en test, no la pérdida.
