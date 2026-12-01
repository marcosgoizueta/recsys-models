# Control de contexto de G3: resultado

01/12/2026. Es un análisis exploratorio, posterior al preregistro principal. El diseño y la lectura fijada de antemano están en `design.md`, escrito antes de correr. Todas las cifras salen de `results.json` y `tables.md`, generados por `scripts/control_g3_context.py`.

**Qué se corrió.** `py -3.11 scripts/control_g3_context.py`, sobre los checkpoints de G3 de ml-1m (semillas 42 a 46, 5.969 usuarios) y sobre el de ml-latest-small (semilla 42, 592 usuarios), en una RTX 4060 Laptop. No se reentrenó nada. Las 6 guardias pasaron con diferencia 0: con contexto 150, los checkpoints reproducen el NDCG@10 publicado de G3 exacto en las 5 semillas y el de G3 con haz en la semilla 42.

**Resultado en ml-1m.** Recortar el historial a las últimas 20 películas, que es lo que G3 vio al entrenar, mejora un poco a G3.

- Ranking exacto: pasa de 0,0887 a 0,0906 (+0,0019). Mejora en 4 de 5 semillas, con IC95% por usuarios [+0,0007, +0,0031] y p de permutación 0,0017.
- Haz: pasa de 0,0878 a 0,0901 (+0,0023). Mejora en 5 de 5 semillas, con IC [+0,0012, +0,0035] y p 0,0002.

Con contexto 20, G3 sigue sin superar a la popularidad (0,0917):

- Ranking exacto: −0,0011, IC [−0,0028, +0,0007], p 0,23.
- Haz: −0,0015, IC [−0,0032, +0,0002], p 0,09.

Es decir, pasa de quedar apenas por debajo de la popularidad a ser indistinguible de ella. Además, la variación entre semillas se achica: el ranking exacto queda entre 0,0896 y 0,0911 con contexto 20, contra 0,0860 a 0,0911 con contexto 150.

**Lectura, según lo fijado en `design.md`.** La mejora tiene un IC que excluye el 0, así que el desajuste de contexto **sí perjudicaba a G3 en ml-1m**. Pero el efecto es chico: explica que G3 quedara un poco por debajo de la popularidad, no que dejara de superarla. La conclusión de fondo se mantiene y queda más firme: G3 no mejora a la popularidad en ml-1m, ni siquiera evaluado con el mismo contexto con el que entrenó.

Las cifras publicadas de G3 no se reemplazan. La evaluación con contexto 20 se reporta como sensibilidad, y hay que documentar que la evaluación heredada de G3 tiene este sesgo.

**ml-latest-small, una sola semilla (descriptivo).** Ahí el efecto va en la dirección opuesta. Con contexto 20, el ranking exacto da 0,0769 y el haz 0,0755, contra 0,0842 y 0,0832 con contexto 150. Al ser una sola semilla no se puede concluir nada. Solo indica que el efecto del desajuste podría depender del dataset; en ml-latest-small los historiales de entrenamiento son más largos en relación con el catálogo, pero esa explicación no está comprobada.

**Comprobado y no comprobado.**

- **Comprobado** (ml-1m, 5 modelos fijos, test por usuario sin corrección por comparaciones múltiples): evaluar G3 con contexto 20 mejora su NDCG@10 en unas 2 milésimas, y con ese contexto G3 es indistinguible de la popularidad.
- **Hipótesis:** que G3 aprende esencialmente la popularidad. Ahora la apoyan tres indicios: su pérdida de validación es igual a la del modelo de frecuencias, su NDCG es indistinguible de la popularidad con el contexto correcto, y su variación entre semillas es chica con contexto 20. Falta una medición directa, por ejemplo cuánto se solapan los top-10 de G3 con los de la popularidad.
- **No comprobado:** el efecto del desajuste en ml-latest-small, porque se midió con una sola semilla.

**Pregunta abierta.** ¿Conviene medir el solapamiento entre los top-10 de G3 y los de la popularidad (Jaccard@10)? Es barato y no usa GPU.
