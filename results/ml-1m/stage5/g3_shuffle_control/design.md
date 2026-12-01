# Control de orden mezclado de G3: diseño (escrito antes de correr)

01/12/2026. Lo pidió el usuario. Es un análisis **exploratorio y posterior al preregistro principal**: responde a la amenaza 1 del preregistro y a la pregunta abierta de `scale_report.md`.

## Pregunta

En ml-1m, el 77,4% de las valoraciones comparte el segundo exacto con otra del mismo usuario, así que buena parte del orden de cada historial lo decide el desempate aleatorio. ¿G3 aprovecha el orden de la secuencia, o rinde igual sin él?

## Diseño

- **Tratamiento.** Se reentrena G3 con la misma configuración y las mismas épocas que la corrida principal: L=20, política balanceada, lr 5e-4, dropout 0,2, E\*=6 (el control hereda la configuración del tratamiento). La única diferencia es que la secuencia de train_full de cada usuario se **mezcla al azar** antes de armar las ventanas de entrenamiento y el contexto de test. La mezcla usa `RandomState(seed + 1000)`, con una permutación independiente por usuario.
- **Lo que no cambia:**
  - el split temporal y los relevantes de test (el test sigue siendo el último 20% en el tiempo);
  - las películas vistas que se excluyen;
  - el total de ventanas de la política balanceada (386.775);
  - las semillas del modelo (42 a 46, pareadas con G3).
- **Qué destruye la mezcla.** Elimina tanto el orden como la recencia: el contexto de test (los últimos 150 tokens) pasa a ser un subconjunto al azar del historial y no las películas más recientes. Por eso el control mide el aporte conjunto de orden y recencia, no el del orden solo.
- **Evaluación.** NDCG@10 en test con haz 50 y con ranking exacto, igual que la evaluación publicada (contexto hasta 150 tokens).
- **Comparación.** Se compara G3 mezclado contra el G3 publicado, emparejados por usuario y promediados en las 5 semillas:
  - test de permutación de signo por usuario (10.000 permutaciones);
  - IC95% bootstrap por usuarios;
  - cantidad de semillas a favor.
  - También se compara contra popularidad. No hay corrección por comparaciones múltiples (es exploratorio).
- **Semillas.** Son 5 para emparejar con los 5 G3 existentes, aunque el tiempo por semilla (unos 21 minutos, estimado) permitiría 10 según la regla del proyecto. Se declara la desviación.

## Lectura fijada de antemano

- **Si el G3 mezclado es indistinguible del G3 publicado** (el IC por usuarios contiene el 0) **o mejor:** G3 no aprovecha el orden ni la recencia en ml-1m. Su rendimiento sale de qué películas aparecen juntas en un historial, no de la secuencia. Eso es coherente con la amenaza 1 (el orden es poco informativo) y con que G3 se parezca a popularidad. Ojo con la conclusión que no se sigue de esto: el resultado no demuestra que el orden sea ruido en general; muestra que este modelo no lo usa.
- **Si el G3 mezclado es claramente peor** (el IC excluye el 0 por debajo): el orden y la recencia sí aportan información que G3 aprovecha, a pesar de los empates. En ese caso la amenaza 1 pierde peso como explicación del bajo rendimiento de los generativos.
