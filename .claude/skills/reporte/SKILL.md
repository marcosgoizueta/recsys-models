---
name: reporte
description: Arma un reporte de resultados con el formato de la sección 9 de CLAUDE.md (para el usuario y el auditor), con cifras generadas por script y autoauditoría. Usar al cerrar una corrida, una fase o cualquier comparación entre modelos.
---

# Reporte de resultados

Seguí estos pasos en orden. Todo el texto va en español rioplatense.

1. **Juntá las fuentes.** Identificá los JSON/CSV en disco que respaldan el reporte. Si las tablas no salen todavía de un script, escribí o reutilizá uno (en `scripts/`) que lea esos archivos y genere las tablas en Markdown; nunca escribas cifras a mano ni copies números del resumen de un subagente.
2. **Escribí el reporte** con estas secciones:
   1. *Qué se ejecutó*: comando exacto, rama, hash del commit (`git rev-parse --short HEAD`, aclarando si había cambios sin commitear), semillas, dispositivo, dataset.
   2. *Tablas*: generadas por el script, con la ruta de cada archivo fuente debajo de cada tabla. Media ± desvío sobre semillas y diferencias pareadas por semilla (cuántas semillas a favor).
   3. *Usuarios evaluados* y definición de cada métrica con su K.
   4. *Líneas base*: azar y popularidad, siempre presentes.
   5. *Cambios respecto del reporte anterior*: qué números cambiaron y por qué.
   6. *Autoauditoría*: sumas que cierran, valores repetidos sospechosos entre modelos o semillas, comparación con corridas previas y guardias de regresión, discrepancias abiertas. Si algo no cierra, decilo primero.
   7. *Comprobado / hipótesis / no comprobado*, separados explícitamente. Nada de «demuestra» o «significativo» con una semilla.
   8. *Preguntas abiertas*.
3. **Guardá** el reporte como `.md` junto a sus resultados en `results/...` (no en `scratch/`).
4. **Revisión independiente**: si el reporte se va a entregar al usuario o al auditor, pasáselo al subagente `reviewer` con las rutas de las fuentes y corregí lo que marque antes de entregarlo.
5. Cerrá con un resumen de una o dos frases y el próximo paso natural.
