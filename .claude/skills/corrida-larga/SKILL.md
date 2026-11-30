---
name: corrida-larga
description: Checklist previo y lanzamiento de cualquier corrida de entrenamiento o evaluación que tarde más de unos minutos (multi-semilla, grillas, ml-1m). Usar antes de lanzar una corrida larga.
---

# Corrida larga

No lances nada hasta completar los pasos 1 a 6.

1. **Diseño anotado antes de ver resultados.** Hipótesis, comparaciones primarias, métricas y predicciones escritas en un archivo dentro de la carpeta de resultados de la corrida (preregistro). Configuraciones fijadas a priori o elegidas en validación; declarar todas las probadas.
2. **Carpeta de salida** nueva y explícita bajo `results/` (nunca `results/stage5/` ni `results/gpu/`, que están congelados). Reanudación por archivo por semilla, sin pisar resultados existentes.
3. **Metadatos por corrida** en cada JSON: versiones (torch, numpy, transformers), dispositivo, semilla, hiperparámetros, dataset, hash del mapa de códigos cuando aplique, hash del commit.
4. **Prueba rápida** con `--quick` (o semilla única y pocas épocas) que escriba en `results/quick/`. Verificá que termina, que los JSON tienen todos los campos y, si existe, que la guardia de regresión pasa.
5. **Tiempo medido, no estimado.** Con la prueba rápida o un piloto, medí el tiempo por época y por evaluación y extrapolá marcándolo como estimación. Elegí semillas con la regla de CLAUDE.md (10 si ≤ ~25 min por semilla, 5 si más).
6. **Confirmación del usuario** si la estimación supera unas 4 horas. Recordale: notebook enchufada, plan de energía de alto rendimiento, sin suspensión (tiempos con batería no sirven).
7. **Lanzamiento en segundo plano** con el intérprete `py -3.11` (o la ruta absoluta en Git Bash), redirigiendo la salida a un log dentro de la carpeta de resultados y con `PYTHONUNBUFFERED=1` (si no, los `print` sin `flush` quedan en el búfer y el log no muestra progreso). Las tareas de fondo de la sesión se cortan a las 2 horas: si la corrida puede pasar ese tope, lanzala como proceso independiente (PowerShell `Start-Process ... -WindowStyle Hidden -PassThru`, con `$env:PYTHONUNBUFFERED='1'` antes) y vigilá el PID y los archivos de salida con Monitor o con un bucle `until` en segundo plano; no hagas polling con sleep.
8. **Al terminar**: verificá que estén todos los archivos por semilla, corré el script de agregación y armá el reporte con `/reporte`.
