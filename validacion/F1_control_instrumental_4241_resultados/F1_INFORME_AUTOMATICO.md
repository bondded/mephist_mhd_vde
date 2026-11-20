# F1 — Control instrumental, disparos 4241 y 4261

## Objetivo
Comparar **4241 original**, **4261 sin plasma** y **4241−4261** a partir de los mismos canales, ventana y estimadores E1–E3. Esto es un control descriptivo y de significancia condicional, no una demostración causal.

## Procedimiento reproducible
- NXS: `diccionario` y `diccionario`.
- Fuente: diccionarios provistos; n=374, fs=169796.1299 Hz.
- Desfase temporal fijo aplicado a ambos disparos: +1.93 ms.
- Ventana: 7.3–9.5 ms; canales MP1,MP4,MP6,MP8; referencia MP6.
- Welch/CSD sin pasabanda: Hann 128/64; bin fijo más cercano a 25.0 kHz.
- Integración PSD y máximo MSC en 23–27 kHz.
- E2: B=1999 subrogados de fase global independientes por canal, con corrección del máximo sobre los tres pares y bins de la banda, por cada condición.
- E3: fase CSD; dispersión de 3 segmentos no solapados y lag temporal, solo descriptivos.
- No se ejecuta E4 ni se vuelve a estimar una clase modal; se mantienen las posiciones ya establecidas.

## Potencia espectral de banda por bobina

| Bobina   |   Potencia_original |   Potencia_vacio |   Potencia_corregida |   Ratio_corr_vacio |
|:---------|--------------------:|-----------------:|---------------------:|-------------------:|
| MP1      |              0.0136 |                0 |               0.0136 |   359576           |
| MP4      |              0.0002 |                0 |               0.0002 |     8991.94        |
| MP6      |              0.1407 |                0 |               0.1408 |        7.51991e+06 |
| MP8      |              0.001  |                0 |               0.001  |    14271.2         |

## Coherencia y significancia por condición

| Condicion                 | Par     |   MSC_fija |   p_FWER_3pares_x_banda |   Fase_CSD_deg |
|:--------------------------|:--------|-----------:|------------------------:|---------------:|
| original_4241             | MP6-MP1 |     0.9382 |                  0.005  |       163.702  |
| original_4241             | MP6-MP4 |     0.7217 |                  0.282  |       109.829  |
| original_4241             | MP6-MP8 |     0.8415 |                  0.0645 |       -95.3737 |
| vacio_4261                | MP6-MP1 |     0.9055 |                  0.0135 |        46.1544 |
| vacio_4261                | MP6-MP4 |     0.9057 |                  0.001  |         8.301  |
| vacio_4261                | MP6-MP8 |     0.8088 |                  0.0695 |       134.153  |
| corregida_4241_menos_4261 | MP6-MP1 |     0.9384 |                  0.003  |       163.701  |
| corregida_4241_menos_4261 | MP6-MP4 |     0.7229 |                  0.3    |       109.751  |
| corregida_4241_menos_4261 | MP6-MP8 |     0.8427 |                  0.0695 |       -95.3669 |

## Contrastes descriptivos

| Par     |   MSC_original |   MSC_vacio |   MSC_corregida |   Delta_MSC_corr_menos_vacio |   p_banda_vacio |   p_banda_corregida |
|:--------|---------------:|------------:|----------------:|-----------------------------:|----------------:|--------------------:|
| MP6-MP1 |         0.9382 |      0.9055 |          0.9384 |                       0.0329 |          0.0135 |              0.003  |
| MP6-MP4 |         0.7217 |      0.9057 |          0.7229 |                      -0.1828 |          0.001  |              0.3    |
| MP6-MP8 |         0.8415 |      0.8088 |          0.8427 |                       0.0339 |          0.0695 |              0.0695 |

## Pruebas ómnibus de coherencia (cada condición)

- **original_4241**: p_ómnibus_3pares×banda = 0.00500
- **vacio_4261**: p_ómnibus_3pares×banda = 0.00100
- **corregida_4241_menos_4261**: p_ómnibus_3pares×banda = 0.00300

## Criterios de lectura

1. Si el vacío ya presenta MSC elevada/significativa cerca de 25 kHz, hay evidencia de un componente coherente presente sin plasma; no se debe atribuir el mismo patrón exclusivamente al plasma.
2. Si la estructura es más clara en las señales corregidas que en vacío, eso es compatible con una contribución asociada al plasma, pero no la demuestra causalmente.
3. Un p no significativo en vacío **no demuestra ausencia de coherencia**, especialmente con 374 muestras y cuatro segmentos solapados.
4. Diferencias de MSC, cocientes de potencia y cambios de fase son **descriptivos**: los valores p individuales por condición NO son una prueba formal de igualdad/diferencia entre condiciones.
5. Las tres condiciones son dependientes (corregida = original − vacío); las pruebas E2 solo controlan por pares y bins dentro de cada condición, no una selección adicional sobre las tres condiciones.
6. La igualdad aproximada de ejes temporales no verifica que los programas PF, campos y cadenas instrumentales sean equivalentes. Es necesaria esa compatibilidad para atribuir físicamente cambios.
7. La fase cruzada bajo coherencia baja o no significativa no es físicamente estable; reportarla no prueba un modo.
8. Los subrogados globales presuponen un modelo nulo de fases independientes; la evaluación sintética previa fue exploratoria.

## Salidas

- `F1_PSD_potencia.csv`, `F1_potencia_comparativa.csv`
- `F1_resumen_tres_condiciones.csv`, `F1_contraste_por_par.csv`
- `F1_PSD_tres_condiciones.png`, `F1_MSC_comparacion.png`, `F1_fases_comparacion.png`
- Subcarpetas `original_4241`, `vacio_4261`, `corregida_4241_menos_4261` con `E1_coherencia.csv`, `E2_significancia.csv`, `E3_fase_y_lag.csv` y figuras.

## Conclusión

Este informe registra el control instrumental F1. La decisión sobre la atribución física debe sustentarse en la comparación anterior y en la similitud de operación entre disparos, no únicamente en p-valores.
