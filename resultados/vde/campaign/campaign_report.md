# Campaña: centroide óptico y emisión visible

## Alcance y método congelado

Inventario de 26 descargas; 22 videos únicos. Se procesaron 20 descargas; 6 no evaluables. Los errores individuales no interrumpen el lote. No se modificaron los módulos ópticos ni el algoritmo de sincronización.

Emisión visible estructuralmente disponible en 25 descargas; Mirnov en 23. De las descargas ópticas procesadas, 19 disponen también de canales Mirnov. Esta disponibilidad no garantiza calidad ni sincronización magnética.

Principal: media RGB en float, ROI x=[0,480), y=[36,1240), mediana del fondo final revisado por descarga, sustracción truncada a cero, sin umbral espacial ni normalización por imagen. Detección L > máximo residual de las referencias oscuras iniciales y finales. Se conservan todos los fotogramas, y_c_px, z_opt_px=(H−1)−y_c_px, sigma_y_px y el indicador centroid_valid.

Las anotaciones inferiores originales se inspeccionaron para todos los fotogramas disponibles de los 22 videos: incrementos consecutivos de 100 µs (0,1 ms). t_exp_ms=t0_ms+frame_index×0,1. Solo se ajusta t0 mediante el máximo global de correlación Pearson, malla de 0,001 ms y promedio centrado fijo de 0,1 ms del fotodiodo. Este promedio no demuestra el tiempo de exposición. Se usa procesamiento_senales.get_emission sin cambiar su transformación histórica de valor absoluto. No existe confirmación documental del filtro espectral; el diagnóstico se denomina emisión visible.

Los fondos se eligieron visualmente antes de calcular los resultados nuevos; se excluyeron las transiciones ambiguas. La política y la revisión se registran con SHA-256. Los indicadores de calidad estaban fijados antes de ejecutar el lote: r global <0,9; r detectable <0,8; RMSE normalizado >0,2; separación de máximos >0,2 ms; saturación digital por canal ≥1%; menos de 5 detecciones; menos de 5 imágenes de fondo final; óptimo en el borde. Son advertencias; no se cambian parámetros ni se descartan automáticamente ajustes por ellas.

## Disponibilidad y exclusiones

campaign_inventory.csv registra video, NXS, emisión visible y canales Mirnov. diagnostic_availability.csv distingue presencia de grupos y disponibilidad estructural de pares time/data no vacíos con formas compatibles; otros formatos presentes se marcan por separado, sin afirmar que el diagnóstico esté ausente o calibrado.

| shot | reason |
| --- | --- |
| 4247 | ValueError: missing_video |
| 4248 | ValueError: missing_visible_emission_diagnostic |
| 4258 | ValueError: no_final_dark_reference_video_ends_with_emission |
| 4259 | ValueError: missing_video |
| 4260 | ValueError: missing_video |
| 4261 | ValueError: missing_video |

4258 termina con emisión y no contiene fondo oscuro final; sus 30 imágenes llegan a 2,9 ms aunque el rótulo indique 3,4 ms. No se imputan imágenes faltantes ni se sustituye el fondo final. 4264 tiene una sola imagen inicialmente oscura y 4265 dos; se documenta la menor representatividad de su fondo S3. Los canales Mirnov se inventarían únicamente; no se sincronizan ni se procesan sus señales.

## Sincronización y calidad

| shot | n_frames | n_detectable_frames | t0_ms | pearson_r | pearson_r_detectable_only | normalized_rmse | peak_time_difference_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4241 | 51.0000 | 27.0000 | 6.8650 | 0.9548 | 0.8776 | 0.1177 | 0.9000 |
| 4242 | 51.0000 | 27.0000 | 6.8480 | 0.9531 | 0.8680 | 0.1225 | 0.8000 |
| 4243 | 51.0000 | 28.0000 | 6.8510 | 0.9479 | 0.8589 | 0.1297 | 1.2000 |
| 4244 | 51.0000 | 28.0000 | 6.8350 | 0.9462 | 0.8547 | 0.1670 | 1.2000 |
| 4245 | 51.0000 | 28.0000 | 6.8530 | 0.9489 | 0.8627 | 0.1675 | 1.0000 |
| 4246 | 51.0000 | 29.0000 | 6.9220 | 0.9447 | 0.8257 | 0.1343 | 1.4000 |
| 4249 | 51.0000 | 26.0000 | 6.8570 | 0.9522 | 0.8798 | 0.1867 | 0.2000 |
| 4250 | 26.0000 | 14.0000 | 6.9700 | 0.9961 | 0.9912 | 0.0489 | 0.1000 |
| 4251 | 51.0000 | 30.0000 | 6.9100 | 0.9293 | 0.7742 | 0.1550 | 1.3000 |
| 4252 | 51.0000 | 30.0000 | 6.8290 | 0.9282 | 0.8109 | 0.1718 | 1.5000 |
| 4253 | 46.0000 | 24.0000 | 6.9120 | 0.9783 | 0.9569 | 0.1165 | 0.1000 |
| 4254 | 51.0000 | 26.0000 | 6.9270 | 0.9484 | 0.8535 | 0.2002 | 0.0000 |
| 4255 | 51.0000 | 29.0000 | 6.8480 | 0.9417 | 0.8467 | 0.2191 | 0.6000 |
| 4256 | 51.0000 | 37.0000 | 6.8160 | 0.9142 | 0.8188 | 0.1741 | 1.4000 |
| 4257 | 41.0000 | 31.0000 | 6.8410 | 0.8910 | 0.7989 | 0.2909 | 0.9000 |
| 4262 | 51.0000 | 31.0000 | 6.9200 | 0.9072 | 0.7217 | 0.2544 | 0.7000 |
| 4263 | 51.0000 | 31.0000 | 6.8710 | 0.9029 | 0.7179 | 0.2510 | 1.5000 |
| 4264 | 51.0000 | 12.0000 | 7.0860 | 0.9959 | 0.9925 | 0.0258 | 0.0000 |
| 4265 | 51.0000 | 24.0000 | 6.9960 | 0.9860 | 0.9618 | 0.0897 | 0.3000 |
| 4266 | 51.0000 | 33.0000 | 6.8560 | 0.9129 | 0.7852 | 0.1938 | 1.5000 |

| indicator | n_shots |
| --- | --- |
| different_intensity_peak_times | 15 |
| digital_clipping_B | 13 |
| low_global_correlation | 1 |
| low_or_undefined_detectable_correlation | 5 |
| normalized_shape_mismatch | 5 |

Un r alto sobre el registro completo puede apoyarse en los fondos oscuros y coexistir con discrepancias de forma o de máximos. Las correlaciones restringidas a detección y las figuras normalizadas deben revisarse conjuntamente. Las descargas 4257, 4262 y 4263 muestran discrepancias de forma especialmente visibles. La precisión de malla de t0 y el intervalo de caída de r no constituyen una incertidumbre estadística ni una validación independiente del disparo.

## Sensibilidad metodológica

S1 cambia únicamente media por máximo RGB; S2 únicamente x0=110 px; S3 únicamente fondo final por inicial. Se usan las intersecciones de detección por pareja, y el mismo t0 principal para todas las configuraciones. MAE, RMSE, máximo absoluto y sesgo de z_opt se exportan por intervalo. No se vuelve a ajustar el reloj por alternativa. La siguiente tabla muestra MAE / máximo absoluto en píxeles para todo el intervalo detectable común.

| shot | S1 | S2 | S3 |
| --- | --- | --- | --- |
| 4241 | 2.158 / 7.750 | 1.511 / 5.277 | 0.025 / 0.274 |
| 4242 | 2.409 / 8.868 | 1.579 / 5.403 | 0.040 / 0.527 |
| 4243 | 2.628 / 10.149 | 1.518 / 6.454 | 0.010 / 0.111 |
| 4244 | 2.684 / 9.962 | 1.515 / 5.960 | 0.032 / 0.340 |
| 4245 | 3.110 / 18.584 | 1.308 / 3.849 | 0.043 / 0.516 |
| 4246 | 3.390 / 19.628 | 2.819 / 17.568 | 0.036 / 0.491 |
| 4249 | 2.679 / 15.174 | 2.971 / 8.229 | 0.122 / 1.707 |
| 4250 | 1.254 / 2.895 | 2.082 / 9.536 | 2.079 / 17.587 |
| 4251 | 2.896 / 26.949 | 3.500 / 30.827 | 0.022 / 0.313 |
| 4252 | 2.777 / 21.483 | 4.039 / 35.983 | 0.031 / 0.442 |
| 4253 | 2.595 / 15.101 | 4.044 / 35.445 | 0.130 / 1.731 |
| 4254 | 2.030 / 8.345 | 2.296 / 6.710 | 0.276 / 2.712 |
| 4255 | 2.701 / 12.315 | 2.925 / 18.765 | 0.147 / 2.255 |
| 4256 | 1.911 / 9.118 | 2.727 / 18.806 | 0.178 / 4.995 |
| 4257 | 2.406 / 17.077 | 3.917 / 26.210 | 0.077 / 0.799 |
| 4262 | 2.368 / 13.082 | 2.678 / 19.014 | 0.055 / 0.819 |
| 4263 | 2.252 / 14.846 | 3.025 / 23.121 | 0.099 / 1.421 |
| 4264 | 2.198 / 9.491 | 13.000 / 104.857 | 8.522 / 51.415 |
| 4265 | 1.348 / 4.155 | 9.104 / 76.554 | 0.696 / 8.203 |
| 4266 | 2.280 / 13.034 | 4.097 / 28.210 | 0.039 / 0.601 |

4264 presenta la mayor sensibilidad a la exclusión lateral (máximo 104,857 px) y al fondo inicial (máximo 51,415 px), pese a una buena concordancia temporal. 4265 también es sensible a la exclusión lateral (máximo 76,554 px). En varias descargas las diferencias aumentan en los extremos de emisión débil. La coincidencia temporal no demuestra robustez del centroide ante decisiones ópticas.

Se conservan únicamente los intervalos terminales previamente aprobados de 4241, 4242, 4249 y 4251. En ellos las tres alternativas conservan el signo positivo del desplazamiento óptico neto usando extremos comunes entre configuraciones. En el resto, terminal_defined=False, terminal_window es desconocido (NaN) y las métricas terminales se marcan como no evaluables. No se interpreta el desplazamiento del intervalo completo como una fase terminal.

| shot | configuration | terminal_start_index | terminal_end_index | terminal_main_net_change_px | terminal_alternative_net_change_px | terminal_direction_preserved |
| --- | --- | --- | --- | --- | --- | --- |
| 4241 | S1 | 23.0000 | 29.0000 | 393.9227 | 393.2789 | True |
| 4241 | S2 | 23.0000 | 29.0000 | 393.9227 | 395.3265 | True |
| 4241 | S3 | 23.0000 | 29.0000 | 393.9227 | 394.1937 | True |
| 4242 | S1 | 23.0000 | 29.0000 | 400.4798 | 398.7833 | True |
| 4242 | S2 | 23.0000 | 29.0000 | 400.4798 | 402.7472 | True |
| 4242 | S3 | 23.0000 | 29.0000 | 400.4798 | 401.0030 | True |
| 4249 | S1 | 22.0000 | 28.0000 | 364.5734 | 359.6682 | True |
| 4249 | S2 | 22.0000 | 28.0000 | 364.5734 | 373.3362 | True |
| 4249 | S3 | 22.0000 | 28.0000 | 364.5734 | 366.2579 | True |
| 4251 | S1 | 24.0000 | 32.0000 | 327.3810 | 318.0675 | True |
| 4251 | S2 | 24.0000 | 32.0000 | 327.3810 | 359.1261 | True |
| 4251 | S3 | 24.0000 | 32.0000 | 327.3810 | 327.6904 | True |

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

### 4241

![Tres paneles](shots/4241/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4241/normalized_visible_comparison.png) · [Sensibilidad](shots/4241/sensitivity.png)

### 4242

![Tres paneles](shots/4242/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4242/normalized_visible_comparison.png) · [Sensibilidad](shots/4242/sensitivity.png)

### 4243

![Tres paneles](shots/4243/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4243/normalized_visible_comparison.png) · [Sensibilidad](shots/4243/sensitivity.png)

### 4244

![Tres paneles](shots/4244/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4244/normalized_visible_comparison.png) · [Sensibilidad](shots/4244/sensitivity.png)

### 4245

![Tres paneles](shots/4245/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4245/normalized_visible_comparison.png) · [Sensibilidad](shots/4245/sensitivity.png)

### 4246

![Tres paneles](shots/4246/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4246/normalized_visible_comparison.png) · [Sensibilidad](shots/4246/sensitivity.png)

### 4249

![Tres paneles](shots/4249/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4249/normalized_visible_comparison.png) · [Sensibilidad](shots/4249/sensitivity.png)

### 4250

![Tres paneles](shots/4250/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4250/normalized_visible_comparison.png) · [Sensibilidad](shots/4250/sensitivity.png)

### 4251

![Tres paneles](shots/4251/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4251/normalized_visible_comparison.png) · [Sensibilidad](shots/4251/sensitivity.png)

### 4252

![Tres paneles](shots/4252/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4252/normalized_visible_comparison.png) · [Sensibilidad](shots/4252/sensitivity.png)

### 4253

![Tres paneles](shots/4253/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4253/normalized_visible_comparison.png) · [Sensibilidad](shots/4253/sensitivity.png)

### 4254

![Tres paneles](shots/4254/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4254/normalized_visible_comparison.png) · [Sensibilidad](shots/4254/sensitivity.png)

### 4255

![Tres paneles](shots/4255/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4255/normalized_visible_comparison.png) · [Sensibilidad](shots/4255/sensitivity.png)

### 4256

![Tres paneles](shots/4256/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4256/normalized_visible_comparison.png) · [Sensibilidad](shots/4256/sensitivity.png)

### 4257

![Tres paneles](shots/4257/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4257/normalized_visible_comparison.png) · [Sensibilidad](shots/4257/sensitivity.png)

### 4262

![Tres paneles](shots/4262/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4262/normalized_visible_comparison.png) · [Sensibilidad](shots/4262/sensitivity.png)

### 4263

![Tres paneles](shots/4263/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4263/normalized_visible_comparison.png) · [Sensibilidad](shots/4263/sensitivity.png)

### 4264

![Tres paneles](shots/4264/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4264/normalized_visible_comparison.png) · [Sensibilidad](shots/4264/sensitivity.png)

### 4265

![Tres paneles](shots/4265/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4265/normalized_visible_comparison.png) · [Sensibilidad](shots/4265/sensitivity.png)

### 4266

![Tres paneles](shots/4266/centroid_light_visible_emission.png)

[Superposición normalizada](shots/4266/normalized_visible_comparison.png) · [Sensibilidad](shots/4266/sensitivity.png)
