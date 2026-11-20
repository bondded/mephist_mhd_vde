# Etapa E - Sensibilidad metodologica de z_opt

Se reutilizaron los observables existentes sin decodificar videos. Configuraciones y ventanas aprobadas intactas.

z_opt crece hacia arriba. Diferencias = alternativa - principal, en pixeles opticos. La configuracion principal no es verdad fisica; estas diferencias no son incertidumbres estadisticas.

Metricas: interseccion detectable de cada par. Desplazamiento terminal: extremos comunes a las cuatro configuraciones. Se exportan los indices y las mascaras.

## Metricas consolidadas

| Descarga | Configuracion | Intervalo | N | MAE [px] | RMSE [px] | Max abs [px] | Sesgo [px] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4241 | S1 | all | 27 | 2.157643 | 2.969890 | 7.749507 | -1.470700 |
| 4241 | S1 | terminal | 7 | 4.212603 | 4.694279 | 7.749507 | -1.998459 |
| 4241 | S2 | all | 27 | 1.510854 | 1.873270 | 5.277165 | 0.861632 |
| 4241 | S2 | terminal | 7 | 1.527415 | 1.910942 | 3.733168 | -0.976728 |
| 4241 | S3 | all | 27 | 0.024982 | 0.064538 | 0.274237 | 0.024982 |
| 4241 | S3 | terminal | 7 | 0.076641 | 0.124022 | 0.274237 | 0.076641 |
| 4242 | S1 | all | 27 | 2.409089 | 3.146223 | 8.867506 | -2.238024 |
| 4242 | S1 | terminal | 7 | 4.299033 | 4.875741 | 8.867506 | -4.299033 |
| 4242 | S2 | all | 27 | 1.579038 | 1.914483 | 5.403486 | 0.954353 |
| 4242 | S2 | terminal | 7 | 1.911978 | 2.215948 | 3.621968 | -0.497519 |
| 4242 | S3 | all | 27 | 0.040179 | 0.115034 | 0.527444 | 0.040179 |
| 4242 | S3 | terminal | 7 | 0.130289 | 0.224406 | 0.527444 | 0.130289 |
| 4249 | S1 | all | 26 | 2.678890 | 4.044789 | 15.173957 | -2.290942 |
| 4249 | S1 | terminal | 7 | 5.889825 | 7.256478 | 15.173957 | -5.889825 |
| 4249 | S2 | all | 26 | 2.971299 | 3.504057 | 8.228811 | -0.341850 |
| 4249 | S2 | terminal | 7 | 5.281261 | 5.506536 | 8.228811 | -1.957555 |
| 4249 | S3 | all | 26 | 0.121558 | 0.373411 | 1.707484 | 0.121558 |
| 4249 | S3 | terminal | 7 | 0.386437 | 0.717690 | 1.707484 | 0.386437 |
| 4251 | S1 | all | 30 | 2.896441 | 5.703512 | 26.949371 | -2.518506 |
| 4251 | S1 | terminal | 9 | 6.360015 | 10.103453 | 26.949371 | -5.674317 |
| 4251 | S2 | all | 30 | 3.499909 | 6.918886 | 30.827092 | 2.256829 |
| 4251 | S2 | terminal | 9 | 7.934026 | 12.218686 | 30.827092 | 4.216076 |
| 4251 | S3 | all | 30 | 0.022066 | 0.065290 | 0.313004 | 0.022066 |
| 4251 | S3 | terminal | 9 | 0.059327 | 0.118438 | 0.313004 | 0.059327 |

## Desplazamientos terminales

| Descarga | Configuracion | Inicio | Fin | Principal [px] | Alternativa [px] | Direccion conservada |
| --- | --- | --- | --- | --- | --- | --- |
| 4241 | S1 | 23 | 29 | 393.922678 | 393.278892 | True |
| 4241 | S2 | 23 | 29 | 393.922678 | 395.326476 | True |
| 4241 | S3 | 23 | 29 | 393.922678 | 394.193678 | True |
| 4242 | S1 | 23 | 29 | 400.479814 | 398.783255 | True |
| 4242 | S2 | 23 | 29 | 400.479814 | 402.747166 | True |
| 4242 | S3 | 23 | 29 | 400.479814 | 401.002959 | True |
| 4249 | S1 | 22 | 28 | 364.573359 | 359.668160 | True |
| 4249 | S2 | 22 | 28 | 364.573359 | 373.336217 | True |
| 4249 | S3 | 22 | 28 | 364.573359 | 366.257939 | True |
| 4251 | S1 | 24 | 32 | 327.380998 | 318.067500 | True |
| 4251 | S2 | 24 | 32 | 327.380998 | 359.126115 | True |
| 4251 | S3 | 24 | 32 | 327.380998 | 327.690440 | True |

## Descarga 4241

4241: direccion neta terminal conservada. Maximos absolutos terminales: S1=7.750, S2=3.733, S3=0.274 px. Sesgos terminales S1/S2/S3=-1.998/-0.977/0.077 px.

![Trayectorias y diferencias 4241](4241_trajectories_and_differences.png)

## Descarga 4242

4242: direccion neta terminal conservada. Maximos absolutos terminales: S1=8.868, S2=3.622, S3=0.527 px. Sesgos terminales S1/S2/S3=-4.299/-0.498/0.130 px.

![Trayectorias y diferencias 4242](4242_trajectories_and_differences.png)

## Descarga 4249

4249: direccion neta terminal conservada. Maximos absolutos terminales: S1=15.174, S2=8.229, S3=1.707 px. Sesgos terminales S1/S2/S3=-5.890/-1.958/0.386 px.

![Trayectorias y diferencias 4249](4249_trajectories_and_differences.png)

## Descarga 4251

4251: direccion neta terminal conservada. Maximos absolutos terminales: S1=26.949, S2=30.827, S3=0.313 px. Sesgos terminales S1/S2/S3=-5.674/4.216/0.059 px.

![Trayectorias y diferencias 4251](4251_trajectories_and_differences.png)

Las ventanas manuales no se variaron. S2 elimina x<110 y no necesariamente la misma estructura visible en todas las descargas. La dispersion sigma_y, los criterios de deteccion y las configuraciones aprobadas permanecen intactos. Un cambio neto no implica movimiento monotono ni identifica el eje magnetico.