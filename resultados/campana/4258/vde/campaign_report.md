# Campaña: centroide óptico y emisión visible

## Alcance y método congelado

Inventario de 1 descargas; 1 videos únicos. Se procesaron 0 descargas; 1 no evaluables. Los errores individuales no interrumpen el lote. No se modificaron los módulos ópticos ni el algoritmo de sincronización.

Emisión visible estructuralmente disponible en 1 descargas; Mirnov en 0. De las descargas ópticas procesadas, 0 disponen también de canales Mirnov. Esta disponibilidad no garantiza calidad ni sincronización magnética.

Principal: media RGB en float, ROI x=[0,480), y=[36,1240), mediana del fondo final revisado por descarga, sustracción truncada a cero, sin umbral espacial ni normalización por imagen. Detección L > máximo residual de las referencias oscuras iniciales y finales. Se conservan todos los fotogramas, y_c_px, z_opt_px=(H−1)−y_c_px, sigma_y_px y el indicador centroid_valid.

Las anotaciones inferiores originales se inspeccionaron para todos los fotogramas disponibles de los 22 videos: incrementos consecutivos de 100 µs (0,1 ms). t_exp_ms=t0_ms+frame_index×0,1. Solo se ajusta t0 mediante el máximo global de correlación Pearson, malla de 0,001 ms y promedio centrado fijo de 0,1 ms del fotodiodo. Este promedio no demuestra el tiempo de exposición. Se usa procesamiento_senales.get_emission sin cambiar su transformación histórica de valor absoluto. No existe confirmación documental del filtro espectral; el diagnóstico se denomina emisión visible.

Los fondos se eligieron visualmente antes de calcular los resultados nuevos; se excluyeron las transiciones ambiguas. La política y la revisión se registran con SHA-256. Los indicadores de calidad estaban fijados antes de ejecutar el lote: r global <0,9; r detectable <0,8; RMSE normalizado >0,2; separación de máximos >0,2 ms; saturación digital por canal ≥1%; menos de 5 detecciones; menos de 5 imágenes de fondo final; óptimo en el borde. Son advertencias; no se cambian parámetros ni se descartan automáticamente ajustes por ellas.

## Disponibilidad y exclusiones

campaign_inventory.csv registra video, NXS, emisión visible y canales Mirnov. diagnostic_availability.csv distingue presencia de grupos y disponibilidad estructural de pares time/data no vacíos con formas compatibles; otros formatos presentes se marcan por separado, sin afirmar que el diagnóstico esté ausente o calibrado.

| shot | reason |
| --- | --- |
| 4258 | ValueError: no_final_dark_reference_video_ends_with_emission |

4258 termina con emisión y no contiene fondo oscuro final; sus 30 imágenes llegan a 2,9 ms aunque el rótulo indique 3,4 ms. No se imputan imágenes faltantes ni se sustituye el fondo final. 4264 tiene una sola imagen inicialmente oscura y 4265 dos; se documenta la menor representatividad de su fondo S3. Los canales Mirnov se inventarían únicamente; no se sincronizan ni se procesan sus señales.

## Sincronización y calidad

## Productos y uso posterior

- observables_consolidated.csv: todos los fotogramas de la configuración principal, tiempos y validez.
- observables_all_configurations.csv: los cuatro métodos, con el mismo t0 por descarga.
- sensitivity_summary.csv: métricas y estado de evaluación por intervalo.
- campaign_summary.csv: sincronización, indicadores, diagnósticos y referencias oscuras.
- shots/<descarga>/: CSV individuales, exploración del desfase y figuras sincronizadas, normalizadas y de sensibilidad.
- review_summary.csv y reviews_approved.json: decisiones anteriores al procesamiento y evidencias.
- original_invariance_checks.csv: regresión contra los cuatro resultados aprobados (generada por campaign_validation).

Estos archivos mantienen claves shot y frame_index para cruces posteriores. Antes de comparar con Mirnov debe verificarse la compatibilidad de sus relojes y unidades; aquí no se asume esa alineación.

## Límites de interpretación

La robustez metodológica describe cambios al variar decisiones ópticas; no es incertidumbre estadística. No se estiman intervalos de confianza ni errores de medida. El centroide representa emisión integrada en la línea de visión, no el eje magnético ni una coordenada física Z_p. Persisten limitaciones por saturación, compresión VP8, respuesta espectral no documentada, geometría/proyección, selección visual del fondo y posibles diferencias entre el campo observado por la cámara y el fotodiodo. La sincronización por forma no aporta un disparo independiente. No se calculan velocidades, tasas de crecimiento ni reconstrucciones magnéticas.

## Figuras por descarga
