# Brief: web de la presentación de la tesis

Documento de traspaso escrito el 30/11/2026 a partir de la conversación entre el usuario (Marcos) y la sesión de Claude Code que dirige el experimento. Lo lee la sesión que va a construir la web. Leé también `CLAUDE.md` (sobre todo las secciones 1, 2, 6, 8 y 11): ahí están el proyecto, las reglas y los resultados.

## Qué quiere el usuario

Marcos tiene que presentar la tesis en un **informe escrito** y en una **defensa oral con apoyo visual**. En vez de hacer las diapositivas en Google Slides, quiere **una sola página web** que sirva para toda la presentación, cambiando entre secciones durante la exposición. Sus tres ideas originales:

1. **Una plataforma de contenido simulada** (al estilo de las redes sociales o plataformas de streaming actuales) donde se vean los algoritmos de recomendación funcionando en tiempo real: el visitante interactúa con películas y ve qué le recomienda cada modelo.
2. **Gráficos, comparaciones y animaciones con impacto visual** que muestren los datos de los modelos, y **la presentación entera hecha con código** dentro de una sección de la página.
3. (Probar con datasets más grandes: eso lo maneja la otra sesión; ver «Datos disponibles».)

Lo que importa, en palabras del usuario: «no hace falta que todo esté perfectamente conectado entre sí, pueden usarse cosas en algunas partes y no en otras; lo importante es dar una buena impresión en la presentación». El detalle fino y la consistencia total son exigencia del informe, no de la web. **Excepción no negociable:** toda cifra que aparezca en la web tiene que coincidir con la del informe, porque el tribunal y los directores van a tener los dos delante.

## Decisiones ya tomadas

- **Una sola aplicación con secciones:** diapositivas, tablero de resultados (gráficos interactivos) y demo de la plataforma simulada.
- **Demo con dos modos:**
  - **En vivo:** un backend local en Python que carga los modelos entrenados y responde a la página.
  - **De respaldo precalculado:** JSON estáticos que funcionan sin Python, sin GPU y sin internet, por si algo falla en la defensa.
  - La página tiene que poder cambiar de un modo al otro en el momento.
- **Las cifras no se escriben a mano.** Un script de exportación (por ejemplo `web/scripts/export_data.py`) lee los JSON de `results/` y genera los datos de la web, registrando de qué archivo sale cada cifra.
- **Diseño propio.** Puede tener la estética de una plataforma de contenido, pero no copiar la marca, el logo ni el aspecto reconocible de Netflix u otra empresa.
- **Pósters:** `links.csv` (ml-latest-small) trae el `tmdbId`. La API de TMDB permite uso no comercial con atribución; **verificar sus términos antes de usarla**. Si no se puede, usar tarjetas con título, año y géneros.
- **La demo es una anécdota, no evidencia.** G1 rinde por debajo de popularidad y en vivo puede recomendar cosas raras. Mostrar los modelos lado a lado («qué te recomendaría cada uno»), con popularidad siempre visible como referencia. No vender una impresión que los números no respaldan.
- **Respaldo de las diapositivas:** exportar un PDF (por ejemplo, reveal.js con decktape). También conviene preguntarles a los directores si el formato web les parece bien, porque algunos tribunales piden el archivo de antemano. Eso lo hace Marcos.
- **Tecnología:** todavía no está decidida. Las opciones conversadas son reveal.js o Slidev para las diapositivas, D3 u Observable Plot para los gráficos, y FastAPI para el backend en vivo. Es lo primero que hay que proponer y acordar con Marcos.

## Ideas de animaciones que explican algo

- El haz de búsqueda recorriendo el árbol (trie) de Semantic IDs: cómo G1 «escribe» una película token por token.
- La caída del NDCG del split aleatorio al temporal: por qué el protocolo temporal es más honesto y más difícil.
- La concentración de recomendaciones: el Gini y la cobertura, es decir, pocos ítems acaparan todo.
- El embudo del Two-Stage: retrieval sobre todo el catálogo, luego el top-N, y el ranker sobre ese top-N.
- La progresión de las etapas (SVD → NCF → Two-Stage → contenido → generativo) como alternativas de complejidad creciente. La tesis no asume que más complejo sea mejor: lo pregunta.

## Datos disponibles (solo lectura)

- **Resultados de ml-latest-small, cerrados y verificados:**
  - `results/stage5/final_comparison.md/.json`;
  - `bias_diversity.md/.json`;
  - `stats_report.json`;
  - `per_seed/` y `per_seed_30ep/` (un JSON por modelo y semilla);
  - `sensitivity_30ep_analysis.md`;
  - `explicit_baselines_analysis.md` (SVD y NCF).
  - Etapas 3 y 4: `results/gpu/`.
- **Listas de recomendaciones top-50 por usuario:**
  - `results/stage5/recs/*.npz`, con 145 listas de ml-latest-small: `users` int32[n] y `recs` int32[n,50], -1 de relleno. Están en índices internos (item_idx).
  - `results/ml-latest-small/stage5_rerun/recs/`.
- **Modelos entrenados para la demo en vivo:**
  - `models/ml-latest-small/seed_42/*.pt`, 14 modelos: FP_ y ES_ Two-Tower A/B/C2/D2, FP_ y ES_Two-Stage_ranker, G1, G2 y G3.
  - Cada `.pt` es un dict guardado con `torch.save`. Se carga con `torch.load(path, weights_only=False)` y tiene las claves `model` (el módulo completo), `state_dict` y metadatos (`variant`, `id_map` con los Semantic IDs en G1 y G2, `cfg`). Los rankers traen además `item_genre`, `user_genre` e `item_logpop`.
  - `models/ml-latest-small/id_maps.json`: item_idx → movieId y user_idx → userId.
  - Títulos y géneros: `data/ml-latest-small/movies.csv`.
  - La clase de cada modelo está en `src/recsys/stage4/models.py` (Two-Tower), `src/recsys/ranker.py` y `src/recsys/stage5/models.py` (T5Recommender; inferencia con `recommend_for_user`, ver `scripts/run_stage5_save_recs.py`).
- **ml-1m:** la corrida está en curso (otra sesión). Sus resultados y modelos van a aparecer en `results/ml-1m/stage5/` y `models/ml-1m/`. **No mostrar cifras de ml-1m hasta que el reporte esté revisado.**

## Cómo recomienda cada modelo a un visitante nuevo

- **G1, G2 y G3 (secuenciales):** reciben el historial de películas, así que funcionan directo con lo que el visitante elige en la página. Es un buen punto para la demo: muestra una diferencia real entre paradigmas.
- **Two-Tower:** usan un embedding por ID de usuario (`src/recsys/stage4/models.py:83`), así que no conocen a un visitante nuevo. Para la demo, aproximar el vector del usuario promediando los embeddings de las películas que eligió (u otro *fold-in* simple), y aclararlo en la página.
- **Popularidad:** el ranking por cantidad de interacciones en train. Trivial, y siempre útil como referencia.

## Reglas de convivencia con la sesión del experimento

- La web vive en `web/`. Solo **lee** `results/`, `models/` y `data/`; no modifica `scripts/`, `src/` ni `results/`.
- No usar la GPU mientras corra un entrenamiento (`nvidia-smi`). La demo en vivo puede probarse en CPU.
- Commits separados de los del experimento, y solo con autorización de Marcos.
- Estilo con Marcos: español rioplatense, explicarle las decisiones (está aprendiendo), una pregunta por vez, plan antes de código y frenar al final de cada fase para que revise.

## Primer paso sugerido para la sesión nueva

Proponerle a Marcos un plan con:

- la estructura de secciones de la página;
- la tecnología, con alternativas explicadas en simple;
- qué se ve en cada modo de la demo;
- cuántas fases tendría el trabajo.

Buscar con `find-skills` si hay skills útiles de diseño web o de presentaciones. Empezar por lo que no depende de ml-1m: la estructura, las diapositivas y los gráficos de ml-latest-small, y la demo con los modelos de ml-latest-small.
