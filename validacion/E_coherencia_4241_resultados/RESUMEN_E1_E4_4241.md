# Resultados E1–E4 | shot 4241

**Origen de datos:** NXS 4241 - 4261 (etapa C reproducida).
**Muestras:** 374; **fs:** 169796.12987 Hz; **ventana:** 7.3–9.5 ms.
**Welch:** Hann, nperseg=128, noverlap=64; 4 segmentos solapados.
**Nulo E2:** 1999 subrogados de fases Fourier globales independientes por bobina; DC y Nyquist preservados.

## Tabla integrada

| Par | Coherencia a f fija | p FWER 3 pares f fija | p FWER 3 pares × banda | Fase CSD | Diferencia fase CSD–lag |
|---|---:|---:|---:|---:|---:|
| MP6-MP1 | 0.9384 | 0.00400 | 0.00500 | 163.70° | 4.69° |
| MP6-MP4 | 0.7229 | 0.21700 | 0.29900 | 109.75° | -16.16° |
| MP6-MP8 | 0.8427 | 0.05250 | 0.06650 | -95.37° | -0.39° |

**E2 prueba ómnibus ajustada:** p=0.00500.

**E4 mejor familia nominal:** m ≡ 1 (mod 4), p condicional del mejor ajuste entre 4 clases = 0.00900.
No es una identificación del modo poloidal real: falta verificar geometría/polaridades y cuantificar incertidumbre angular.

## Límites

- El número de segmentos es pequeño; los segmentos solapados no son muestras independientes.
- El nulo de Fourier es condicional a estacionariedad y modelo de fases independientes; no excluye fuentes instrumentales comunes.
- La fase derivada del correlograma tiene ambigüedad de período; la dispersión por 3 segmentos no es un IC al 95 %.
- El alineamiento espacial usa ángulos nominales equiespaciados; m y m+4k son indistinguibles idealmente.
- Los valores p de MSC NO son los valores p de Pearson de MC-02.
- La sustracción 4241−4261 presupone compatibilidad de los disparos, no garantizada por coincidencia de ejes temporales.

## Control sintético (si se ejecutó)

| Estadistico            |   M |   B |   K |      Tasa |
|:-----------------------|----:|----:|----:|----------:|
| Máximo 3 pares, f fija |  60 | 199 |   3 | 0.05      |
| Máximo 3 pares x banda |  60 | 199 |   5 | 0.0833333 |

## Archivos

E1_coherencia.csv, E2_significancia.csv, E3_fase_y_lag.csv, E4_ajuste_m_nominal.csv, figuras PNG y E4_matriz_alias_exacto_nominal.csv.
