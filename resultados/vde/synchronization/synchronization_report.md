# Sincronizacion de las cuatro descargas

Intervalo experimental confirmado visualmente: 0.1 ms (10 kHz), fijo en todos los ajustes.

t_exp_ms = t0_ms + frame_index * 0.1. Solo se estima t0.

La fuente de referencia es get_emission -> spectroscopy/visible_emission (ms, V), con el valor absoluto aplicado por el lector historico. El filtro espectral H-alpha no esta documentado en esos metadatos.

Metodo: maxima correlacion Pearson global; referencia promediada en ventanas centradas de 0.1 ms. Ventana de analisis, no exposicion medida. Se conservan los 51 fotogramas.

La normalizacion minimo-maximo es global por curva y solo se usa para comparar intensidades. No modifica los observables opticos.

| Descarga | t0 [ms] | r global | r detectable | RMSE normalizado | diferencia de picos [ms] |

| --- | --- | --- | --- | --- | --- |

| 4241 | 6.865 | 0.954848 | 0.877628 | 0.117689 | 0.900 |

| 4242 | 6.848 | 0.953105 | 0.867962 | 0.122461 | 0.800 |

| 4249 | 6.857 | 0.952231 | 0.879784 | 0.186675 | 0.200 |

| 4251 | 6.910 | 0.929297 | 0.774248 | 0.155004 | 1.300 |

## Descarga 4241

![Tres paneles](4241/centroid_light_halpha.png)

![Intensidades normalizadas](4241/normalized_comparison.png)

![Objetivo frente a desfase](4241/offset_objective.png)

## Descarga 4242

![Tres paneles](4242/centroid_light_halpha.png)

![Intensidades normalizadas](4242/normalized_comparison.png)

![Objetivo frente a desfase](4242/offset_objective.png)

## Descarga 4249

![Tres paneles](4249/centroid_light_halpha.png)

![Intensidades normalizadas](4249/normalized_comparison.png)

![Objetivo frente a desfase](4249/offset_objective.png)

## Descarga 4251

![Tres paneles](4251/centroid_light_halpha.png)

![Intensidades normalizadas](4251/normalized_comparison.png)

![Objetivo frente a desfase](4251/offset_objective.png)

## Alcance y limitaciones

El origen temporal es el del fotodiodo registrado. El desfase es una alineacion empirica de formas luminosas, no una medida independiente del disparo ni una validacion del eje magnetico.

Las curvas pueden diferir por campo de vision, sensibilidad espectral, compresion, clipping o exposicion desconocida. Una correlacion global alta no obliga a coincidir sus maximos.

La resolucion de la busqueda y el ancho del perfil de correlacion no son incertidumbres estadisticas. La coincidencia incluye los fondos oscuros: consultar r detectable y las figuras superpuestas.

No se optimiza el intervalo temporal. No se calculan velocidades ni tasas. Los modulos opticos e historicos y sus datos permanecen intactos.