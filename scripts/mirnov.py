"""Funciones experimentales Mirnov MEPhIST-0 para uso explícito desde Jupyter.

No lee datos, crea archivos ni ejecuta análisis al importar. Los valores de
referencia proceden de e22ea48. Las funciones E escriben sólo al invocarse y
requieren una carpeta de salida existente. Véase mirnov_documentacion.md.
"""

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, filtfilt, sosfiltfilt, welch, csd, coherence, get_window

if __package__:
    from . import procesamiento_senales as ps
else:
    import procesamiento_senales as ps

# Valores originales de referencia; configure cada llamada mediante argumentos.
SHOT = 4241
SHOT_VACIO = 4261
DESFASE_MS = 1.93
T_INICIO_MS, T_FIN_MS = 7.3, 9.5
RUTA_NXS = _REPO_ROOT / 'datos/shots'
SALIDA = _REPO_ROOT / "resultados/validacion/E_coherencia_4241_resultados"
REF = "MP6"
F0_HZ = 25_000.0
BANDA_HZ = (23_000.0, 27_000.0)
ALPHA_FAMILIAR = 0.05
NPERSEG = 128
NOVERLAP = 64
NPERSEG_FASE_INDEPENDIENTE = 96
B_SURROGADOS = 1999
SEMILLA_E2 = 20261114
# Referencias de compatibilidad sin uso operativo en este módulo.
EJECUTAR_CONTROL_SINTETICO = True
M_CONTROL = 60
B_CONTROL = 199
ANGULOS_NOMINALES_DEG = {"MP6": 0., "MP8": 90., "MP1": 180., "MP4": 270.}
BOBINAS = ("MP6", "MP8", "MP1", "MP4")
TARGETS = ("MP1", "MP4", "MP8")
ANGULOS = {"MP6": 0.0, "MP8": 90.0, "MP1": 180.0, "MP4": 270.0}


# ===========================================================================
# Lectura y preprocesamiento
# ===========================================================================


def corregir_offset_corriente_plasma(
    shot_num,
    *,
    lector_corriente=ps.obtener_corriente_plasma,
):
    """Corrige el mínimo de corriente y anula hasta su índice inclusive.

    Argumentos y unidades
    --------------------
    shot_num: descarga; lector_corriente: callable -> (tiempo ms, corriente kA).

    Resultados y efectos
    -------------------
    Tupla (tiempo ms, corriente corregida kA, máximo kA); imprime el máximo.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    Lectores predeterminados: procesamiento_senales y su ruta global histórica.
    Para otra fuente, inyectar un callable con el mismo contrato de retorno.
    """
    time_ip, data_ip_raw = lector_corriente(shot_num)
    corriente_offset = np.nanmin(data_ip_raw)
    idx_min = np.nanargmin(data_ip_raw)
    data_ip = data_ip_raw - corriente_offset
    data_ip[:idx_min + 1] = 0
    data_ip_max = np.nanmax(data_ip)
    print(f'Ip maxima {shot_num} = {data_ip_max:.1f} kA')
    return time_ip, data_ip, data_ip_max


def integrar_voltaje_mirnov_a_campo(
    time_ms,
    voltaje_v,
    *,
    area_espiras_m2=0.075,
):
    """Integra voltaje con el signo negativo y calibración históricos.

    Argumentos y unidades
    --------------------
    time_ms: array ms; voltaje_v: array V; area_espiras_m2: N*S en m², original 0.075.

    Resultados y efectos
    -------------------
    Array de campo mT, trapezoides con initial=0.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    NS = area_espiras_m2
    time_s = time_ms / 1000.0
    integral_V = cumulative_trapezoid(voltaje_v, time_s, initial=0)
    b_teslas = - (1.0 / NS) * integral_V
    return b_teslas * 1000.0


def copiar_senales_mirnov(
    dic,
    *,
    bobinas=BOBINAS,
):
    """Copia únicamente canales y metadatos requeridos.

    Argumentos y unidades
    --------------------
    dic: d_mp*, time_recorte ms, fs Hz; bobinas: orden de canales.

    Resultados y efectos
    -------------------
    Dict de arrays float independientes y fs float; ignora campos adicionales.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    campos = [f"d_{b.lower()}" for b in bobinas] + ["time_recorte", "fs"]
    faltantes = [k for k in campos if k not in dic]
    if faltantes:
        raise KeyError(f"Faltan claves de etapa C: {faltantes}")
    datos = {k: np.asarray(dic[k], dtype=float).copy() for k in campos if k != "fs"}
    datos["fs"] = float(dic["fs"])
    return datos


def cargar_mirnov_nxs_plasma_menos_vacio(
    ruta=RUTA_NXS,
    *,
    shot=SHOT,
    shot_vacio=SHOT_VACIO,
    desfase_ms=DESFASE_MS,
    t_inicio_ms=T_INICIO_MS,
    t_fin_ms=T_FIN_MS,
    bobinas=BOBINAS,
):
    """Lee plasma menos vacío y recorta como en etapa C reproducida.

    Argumentos y unidades
    --------------------
    ruta: carpeta NXS; shot/shot_vacio: descargas; desfase_ms/t_inicio_ms/t_fin_ms: ms
    inclusivos; bobinas: orden.

    Resultados y efectos
    -------------------
    Dict d_mp* (unidades originales), time_recorte ms, fs Hz del paso mediano. Verifica
    tiempos, no compatibilidad física plasma/vacío.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    import h5py
    ruta = Path(ruta)
    p = ruta / f"{shot}MD.nxs"
    v = ruta / f"{shot_vacio}MD.nxs"
    if not p.is_file() or not v.is_file():
        raise FileNotFoundError(f"No aparecen ambos archivos {p} y {v}. Cambia RUTA_NXS.")
    datos, t_comun = {}, None
    with h5py.File(p, "r") as f, h5py.File(v, "r") as g:
        for bobina in bobinas:
            tp = np.asarray(f["magnetic_probes"][bobina]["time"][:], dtype=float) + desfase_ms
            tv = np.asarray(g["magnetic_probes"][bobina]["time"][:], dtype=float) + desfase_ms
            xp = np.asarray(f["magnetic_probes"][bobina]["data"][:], dtype=float)
            xv = np.asarray(g["magnetic_probes"][bobina]["data"][:], dtype=float)
            if not (len(tp) == len(tv) == len(xp) == len(xv)):
                raise ValueError(f"{bobina}: longitudes incompatibles plasma/vacío")
            dt = np.median(np.diff(tp))
            if not np.isfinite(dt) or dt <= 0 or not np.allclose(tp, tv, rtol=0, atol=dt/4):
                raise ValueError(f"{bobina}: tiempos no comparables; revisar sincronización")
            if t_comun is None:
                t_comun = tp
            elif not np.allclose(tp, t_comun, rtol=0, atol=dt/4):
                raise ValueError(f"{bobina}: tiempos incompatibles entre bobinas")
            datos[f"d_{bobina.lower()}"] = xp - xv
    mask = (t_comun >= t_inicio_ms) & (t_comun <= t_fin_ms)
    t = t_comun[mask]
    resultado = {k: v[mask] for k, v in datos.items()}
    resultado["time_recorte"] = t
    resultado["fs"] = 1000.0 / np.median(np.diff(t))
    return resultado


def obtener_senales_mirnov_experimentales(
    contexto=None,
    ruta=RUTA_NXS,
    *,
    shot=SHOT,
    bobinas=BOBINAS,
    shot_vacio=SHOT_VACIO,
    desfase_ms=DESFASE_MS,
    t_inicio_ms=T_INICIO_MS,
    t_fin_ms=T_FIN_MS,
):
    """Selecciona señales experimentales desde contexto o NXS.

    Argumentos y unidades
    --------------------
    contexto: mapping explícito, por ejemplo globals() del notebook; ruta y parámetros
    de lectura. Prioridad: resultado_corregido, NXS, datos_4241, senales_recortadas.

    Resultados y efectos
    -------------------
    Tupla (dict copiado, origen). Conserva clave histórica datos_4241. El origen
    experimental debe verificarse externamente.

    Dependencias
    ------------
    cargar_mirnov_nxs_plasma_menos_vacio, copiar_senales_mirnov.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    ctx = {} if contexto is None else contexto
    if "resultado_corregido" in ctx and ctx["resultado_corregido"] is not None:
        return copiar_senales_mirnov(ctx["resultado_corregido"], bobinas=bobinas), "resultado_corregido (etapa C)"
    if (Path(ruta) / f"{shot}MD.nxs").is_file():
        return (
            cargar_mirnov_nxs_plasma_menos_vacio(
                ruta, shot=shot, shot_vacio=shot_vacio, desfase_ms=desfase_ms,
                t_inicio_ms=t_inicio_ms, t_fin_ms=t_fin_ms, bobinas=bobinas,
            ),
            f"NXS {shot} - {shot_vacio} (etapa C reproducida)",
        )
    if "datos_4241" in ctx and ctx["datos_4241"] is not None:
        return copiar_senales_mirnov(ctx["datos_4241"], bobinas=bobinas), "datos_4241 (etapa MC-02)"
    if "senales_recortadas" in ctx and ctx["senales_recortadas"] is not None:
        print("ADVERTENCIA: comprueba que senales_recortadas sean datos experimentales, no sintéticos.")
        return copiar_senales_mirnov(ctx["senales_recortadas"], bobinas=bobinas), "senales_recortadas (origen por confirmar)"
    raise FileNotFoundError(f"Ejecuta etapa C o coloca NXS {shot}/{shot_vacio} en {ruta}")


def verificar_senales_para_coherencia(
    datos,
    exigir_ventana=True,
    *,
    t_inicio_ms=T_INICIO_MS,
    t_fin_ms=T_FIN_MS,
    bobinas=BOBINAS,
    banda_hz=BANDA_HZ,
    nperseg_fase=NPERSEG_FASE_INDEPENDIENTE,
):
    """Verifica muestreo, finitud, ventana y banda para E1–E4.

    Argumentos y unidades
    --------------------
    datos: d_mp*, time_recorte ms, fs Hz; exigir_ventana: bool; t_inicio_ms/t_fin_ms:
    ms; banda_hz: Hz; nperseg_fase: muestras.

    Resultados y efectos
    -------------------
    Tupla (fs Hz, número de muestras); conserva criterios y excepciones.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    t = np.asarray(datos["time_recorte"], dtype=float)
    fs = float(datos["fs"])
    if len(t) < 3 * nperseg_fase:
        raise ValueError("Menos de tres segmentos independientes para diagnóstico de fase")
    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0) or fs <= 0:
        raise ValueError("Eje temporal o fs inválidos")
    paso = np.diff(t)
    if not np.allclose(paso, 1000/fs, rtol=1e-3, atol=1e-9):
        raise ValueError("Se requiere muestreo uniforme")
    if exigir_ventana and (t[0] < t_inicio_ms - 1000/fs or t[-1] > t_fin_ms + 1000/fs):
        raise ValueError(f"Las señales no corresponden a {t_inicio_ms:g}-{t_fin_ms:g} ms")
    for bobina in bobinas:
        x = np.asarray(datos[f"d_{bobina.lower()}"], dtype=float)
        if x.shape != t.shape or not np.all(np.isfinite(x)) or np.std(x) <= 0:
            raise ValueError(f"Señal inválida: {bobina}")
    if banda_hz[1] >= fs/2:
        raise ValueError("Banda superior por encima de Nyquist")
    return fs, len(t)


# ===========================================================================
# Filtrado y desplazamiento temporal
# ===========================================================================


def filtrar_pasabanda_fase_cero_etapa_c(data, fs, lowcut, highcut, order=4):
    """Aplica Butterworth b/a de etapa C con filtfilt.

    Argumentos y unidades
    --------------------
    data: vector; fs/lowcut/highcut: Hz; order: orden, original 4.

    Resultados y efectos
    -------------------
    Array filtrado en unidades de data; variante C conservada.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)


def filtrar_pasabanda_fase_cero_etapa_d(data, lowcut, highcut, freq_muestreo):
    """Aplica Butterworth b/a de orden 4 de etapa D con filtfilt.

    Argumentos y unidades
    --------------------
    data: vector; lowcut/highcut/freq_muestreo: Hz.

    Resultados y efectos
    -------------------
    Array filtrado; firma y variante D conservadas sin unificar con C.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    nyq = 0.5 * freq_muestreo
    b, a = butter(4, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, data)


def desplazar_senal_circular_fft(senal, lag_segundos, dt_segundos):
    """Desplaza circularmente mediante rotación de fase rFFT.

    Argumentos y unidades
    --------------------
    senal: vector; lag_segundos/dt_segundos: s; lag positivo atrasa.

    Resultados y efectos
    -------------------
    Array desplazado; conserva tratamiento histórico de Nyquist real por irfft.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    n = len(senal)
    espectro = np.fft.rfft(senal)
    frecuencias = np.fft.rfftfreq(n, d=dt_segundos)
    desfase = np.exp(-1j * 2 * np.pi * frecuencias * lag_segundos)
    espectro_desfasado = espectro * desfase
    return np.fft.irfft(espectro_desfasado, n=n)


# ===========================================================================
# Autocorrelación
# ===========================================================================


def calcular_correlacion_serial_pearson(wave, lag=1):
    """Calcula Pearson entre la señal y su copia retardada.

    Argumentos y unidades
    --------------------
    wave: vector; lag: retardo entero en muestras, incluido cero.

    Resultados y efectos
    -------------------
    Coeficiente r adimensional; conserva NaN y errores de NumPy.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    n = len(wave)
    y1 = wave[lag:]
    y2 = wave[:n - lag]
    corr = np.corrcoef(y1, y2)[0, 1]
    return corr


def calcular_autocorrelacion_pearson(wave):
    """Calcula Pearson para retardos desde cero hasta N//2-1.

    Argumentos y unidades
    --------------------
    wave: vector en unidades arbitrarias.

    Resultados y efectos
    -------------------
    Tupla (lags en muestras, coeficientes r adimensionales).

    Dependencias
    ------------
    calcular_correlacion_serial_pearson.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    lags = range(len(wave) // 2)
    corrs = [calcular_correlacion_serial_pearson(wave, lag) for lag in lags]
    return np.array(lags), np.array(corrs)


def analizar_autocorrelacion_y_espectro(
    shot_id,
    p,
    *,
    lector_mirnov=ps.filter_mirnov,
    banda_pico_khz=(20, 30),
    limites_frecuencia_khz=(0, 50),
    etiquetas=None,
):
    """Grafica señales, autocorrelación Pearson y espectro ACF en u.a.

    Argumentos y unidades
    --------------------
    shot_id: descarga; p: A_tiempo_inicio/corte (ms), A_aplicar_ventana,
    A_imprimir_frecuencia, A_xlim_row0, A_ylim_psd_filas. Bandas/límites: kHz.

    Resultados y efectos
    -------------------
    None; figura 4x3 y picos opcionales. La FFT de ACF no es una PSD física.

    Dependencias
    ------------
    calcular_autocorrelacion_pearson.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    Lectores predeterminados: procesamiento_senales y su ruta global histórica.
    Para otra fuente, inyectar un callable con el mismo contrato de retorno.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    time_mp1, data_mp1 = lector_mirnov(shot_id, 0)
    time_mp4, data_mp4 = lector_mirnov(shot_id, 1)
    time_mp6, data_mp6 = lector_mirnov(shot_id, 2)
    time_mp8, data_mp8 = lector_mirnov(shot_id, 3)

    times = [time_mp1, time_mp4, time_mp6, time_mp8]
    data = [data_mp1, data_mp4, data_mp6, data_mp8]
    bobinas_nombres = ['MP1', 'MP4', 'MP6', 'MP8']

    tiempo_inicio = p['A_tiempo_inicio']
    tiempo_corte = p['A_tiempo_corte']

    fig, axs = plt.subplots(nrows=4, ncols=3, figsize=(14, 10), sharex='col')

    frecuencias_encontradas = []
    for i in range(4):
        t_raw = times[i]
        d_raw = data[i]

        mask_local = (t_raw >= tiempo_inicio) & (t_raw <= tiempo_corte)
        t_local = t_raw[mask_local]
        s_local = d_raw[mask_local]

        s_local = s_local - np.mean(s_local)

        dt = np.mean(np.diff(t_local))
        lags, corrs = calcular_autocorrelacion_pearson(s_local)
        lag_tiempo = lags * dt  # Lags convertidos a milisegundos (Delta t)

        # Espectro histórico: magnitud de FFT de la autocorrelación (u.a.).
        ventana = np.hanning(len(corrs))
        if p['A_aplicar_ventana']:
            corrs_windowed = corrs * ventana
        else:
            corrs_windowed = corrs
        psd = np.abs(np.fft.rfft(corrs_windowed))
        freqs = np.fft.rfftfreq(len(corrs), d=dt)  # Frecuencias en kHz (si dt está en ms)

        axs[i, 0].plot(t_raw, d_raw, color='black')
        axs[i, 0].set_ylabel(etiquetas.get("senal", f'{bobinas_nombres[i]}\n$U$ (V)'))
        axs[i, 0].grid(True, ls=':', alpha=0.6)

        axs[i, 1].plot(lag_tiempo, corrs, color='black')
        axs[i, 1].set_ylabel(etiquetas.get("autocorrelacion", 'ACF (r)'))
        axs[i, 1].grid(True, ls=':', alpha=0.6)

        axs[i, 2].plot(freqs, psd, color='red')
        axs[i, 2].set_ylabel(etiquetas.get("espectro_autocorrelacion", 'Espectro ACF (u.a.)'))
        axs[i, 2].grid(True, ls=':', alpha=0.6)

        if p['A_imprimir_frecuencia']:
            mask_frecuencia = (freqs >= banda_pico_khz[0]) & (freqs <= banda_pico_khz[1])
            freqs_masked = freqs[mask_frecuencia]
            psd_masked = psd[mask_frecuencia]

            idx_max = np.argmax(psd_masked)
            frecuencia_coherente = freqs_masked[idx_max]
            frecuencias_encontradas.append(frecuencia_coherente)
            print(psd_masked[idx_max], frecuencia_coherente)

    axs[3, 0].set_xlabel(etiquetas.get("tiempo", 't (ms)'))
    axs[3, 1].set_xlabel(etiquetas.get("retardo", r'$\Delta t$ (ms)'))
    axs[3, 2].set_xlabel(etiquetas.get("frecuencia", 'f (kHz)'))

    axs[0, 0].set_xlim(*p['A_xlim_row0'])
    axs[0, 2].set_xlim(*limites_frecuencia_khz)  # Zoom en la banda de los modos MHD (0 a 50 kHz)
    for fila, ylim_val in enumerate(p['A_ylim_psd_filas']):
        if ylim_val is not None:
            axs[fila, 2].set_ylim(0, ylim_val)

    if p['A_imprimir_frecuencia']:
        promedio = np.mean(frecuencias_encontradas)
        desviacion = np.std(frecuencias_encontradas)
        print(f'frecuencia coherente: {promedio:.2f} +/- {desviacion:.2f}')

    fig.align_ylabels()
    plt.tight_layout()
    plt.show()


# ===========================================================================
# Análisis espectral y espectrogramas
# ===========================================================================


def analizar_espectros_y_espectrogramas(
    shot_id,
    p,
    *,
    lector_mirnov=ps.filter_mirnov,
    nperseg_espectrograma=128,
    limites_frecuencia_khz=(0, 50),
    limites_corriente_ka=(0, 6),
    fraccion_contorno=0.9,
    banda_pico_khz=(23, 28),
    bandas_ruido_khz=((15, 23), (27, 35)),
    lector_corriente=ps.obtener_corriente_plasma,
    etiquetas=None,
):
    """Grafica amplitudes FFT y espectrogramas con SNR descriptivo.

    Argumentos y unidades
    --------------------
    shot_id: descarga; p: B_t_inicio/final (ms), B_mostrar_ip; bandas/límites: kHz;
    limites_corriente_ka: kA; nperseg_espectrograma: muestras.

    Resultados y efectos
    -------------------
    None; figura 4x2 y SNR=(pico-media)/std del fondo. No es significancia en sigmas ni
    valor p.

    Dependencias
    ------------
    corregir_offset_corriente_plasma.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    Lectores predeterminados: procesamiento_senales y su ruta global histórica.
    Para otra fuente, inyectar un callable con el mismo contrato de retorno.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    time_ip, data_ip, data_ip_max = corregir_offset_corriente_plasma(shot_id, lector_corriente=lector_corriente)

    time_mp1, data_mp1 = lector_mirnov(shot_id, 0)
    time_mp4, data_mp4 = lector_mirnov(shot_id, 1)
    time_mp6, data_mp6 = lector_mirnov(shot_id, 2)
    time_mp8, data_mp8 = lector_mirnov(shot_id, 3)

    dt1 = np.mean(np.diff(time_mp1))
    dt4 = np.mean(np.diff(time_mp4))
    dt6 = np.mean(np.diff(time_mp6))
    dt8 = np.mean(np.diff(time_mp8))

    t_inicio = p['B_t_inicio']
    t_final = p['B_t_final']
    mostrar_ip = p['B_mostrar_ip']

    mask_1 = (time_mp1 >= t_inicio) & (time_mp1 <= t_final)
    mask_4 = (time_mp4 >= t_inicio) & (time_mp4 <= t_final)
    mask_6 = (time_mp6 >= t_inicio) & (time_mp6 <= t_final)
    mask_8 = (time_mp8 >= t_inicio) & (time_mp8 <= t_final)

    t1_c, d1_c = time_mp1[mask_1], data_mp1[mask_1]
    t4_c, d4_c = time_mp4[mask_4], data_mp4[mask_4]
    t6_c, d6_c = time_mp6[mask_6], data_mp6[mask_6]
    t8_c, d8_c = time_mp8[mask_8], data_mp8[mask_8]

    if mostrar_ip:
        mask_ip = (time_ip >= t_inicio) & (time_ip <= t_final)
        t_ip_c, ip_c = time_ip[mask_ip], data_ip[mask_ip]

    freq_m1, a_m1 = ps.calcular_espectro(d1_c, 1.0 / dt1)
    freq_m4, a_m4 = ps.calcular_espectro(d4_c, 1.0 / dt4)
    freq_m6, a_m6 = ps.calcular_espectro(d6_c, 1.0 / dt6)
    freq_m8, a_m8 = ps.calcular_espectro(d8_c, 1.0 / dt8)

    freqs_espectros = [freq_m1, freq_m4, freq_m6, freq_m8]

    amps_espectros = []
    for amp in [a_m1, a_m4, a_m6, a_m8]:
        amp_esc = amp / (len(amp) / 2)
        amps_espectros.append(amp_esc)

    t_esp_1, f_esp_1, Sxx_esp_1, v_max_1, _, _ = ps.hacer_espectrograma_mejorado(t1_c, d1_c, nperseg_espectrograma)
    t_esp_4, f_esp_4, Sxx_esp_4, v_max_4, _, _ = ps.hacer_espectrograma_mejorado(t4_c, d4_c, nperseg_espectrograma)
    t_esp_6, f_esp_6, Sxx_esp_6, v_max_6, _, _ = ps.hacer_espectrograma_mejorado(t6_c, d6_c, nperseg_espectrograma)
    t_esp_8, f_esp_8, Sxx_esp_8, v_max_8, _, _ = ps.hacer_espectrograma_mejorado(t8_c, d8_c, nperseg_espectrograma)

    t_esps = [t_esp_1, t_esp_4, t_esp_6, t_esp_8]
    f_esps = [f_esp_1, f_esp_4, f_esp_6, f_esp_8]
    Sxx_esps = [Sxx_esp_1, Sxx_esp_4, Sxx_esp_6, Sxx_esp_8]
    v_maxs = [v_max_1, v_max_4, v_max_6, v_max_8]

    nombres_bobinas = ['MP1', 'MP4', 'MP6', 'MP8']

    fig, axs = plt.subplots(nrows=4, ncols=2, figsize=(8, 8), sharex='col', constrained_layout=True)

    for i in range(4):
        ax_spec = axs[i, 0]

        if len(freqs_espectros[i]) > 0 and len(amps_espectros[i]) > 0:
            ax_spec.plot(freqs_espectros[i], amps_espectros[i], color='red', linewidth=1.2)

        ax_spec.set_ylabel(etiquetas.get("senal", f'{nombres_bobinas[i]}\nU (V)'), fontsize=9)
        ax_spec.set_xlim(*limites_frecuencia_khz)  # Zoom centrado en la banda de frecuencia MHD (0-50 kHz)
        ax_spec.grid(True, linestyle=':', alpha=0.6)

        ax_specgram = axs[i, 1]
        im = ax_specgram.pcolormesh(t_esps[i], f_esps[i], Sxx_esps[i],
                                     shading="gouraud", cmap="viridis_r",
                                     vmin=0, vmax=v_maxs[i])

        umbral = fraccion_contorno * v_maxs[i]
        ax_specgram.contour(t_esps[i], f_esps[i], Sxx_esps[i],
                             levels=[umbral], colors='red', linewidths=1.5, linestyles='-')

        if mostrar_ip:
            ax_specgram.set_xlim(t_esps[i][0], t_esps[i][-1])
            ax_specgram.set_ylim(*limites_frecuencia_khz)

            ax_ip = ax_specgram.twinx()
            ax_ip.plot(t_ip_c, ip_c, color='black', linestyle='--', linewidth=1.2, alpha=0.8)

            ax_ip.set_ylabel(etiquetas.get("corriente", '$I_p$ (kA)'), color='black', fontsize=8)
            ax_ip.tick_params(axis='y', labelsize=7, colors='black')
            ax_ip.set_ylim(*limites_corriente_ka)
            ax_ip.grid(False)

        ax_specgram.set_ylabel(etiquetas.get("frecuencia_espectrograma", 'f (kHz)'), fontsize=9)

        cbar = fig.colorbar(im, ax=ax_specgram, pad=0.02)
        cbar.set_label(etiquetas.get("amplitud_espectrograma", '$U_r$ (V)'), fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        if len(freqs_espectros[i]) > 0 and len(amps_espectros[i]) > 0:
            mask_peak = (freqs_espectros[i] >= banda_pico_khz[0]) & (freqs_espectros[i] <= banda_pico_khz[1])

            if np.any(mask_peak):  # Prevención extra contra arrays vacíos
                freqs_banda = freqs_espectros[i][mask_peak]
                amps_banda = amps_espectros[i][mask_peak]

                idx_max = np.argmax(amps_banda)

                A_peak = amps_banda[idx_max]
                f_peak = freqs_banda[idx_max]

                mask_ruido_local = ((freqs_espectros[i] >= bandas_ruido_khz[0][0]) & (freqs_espectros[i] <= bandas_ruido_khz[0][1])) | \
                                    ((freqs_espectros[i] >= bandas_ruido_khz[1][0]) & (freqs_espectros[i] <= bandas_ruido_khz[1][1]))
                mu_ruido = np.mean(amps_espectros[i][mask_ruido_local])
                sigma_ruido = np.std(amps_espectros[i][mask_ruido_local])

                snr_local = (A_peak - mu_ruido) / sigma_ruido

                print(f"--- Análisis del Modo Coherente ({nombres_bobinas[i]}) ---")
                print(f"Frecuencia del pico MHD: {f_peak:.2f} kHz")
                print(f"Amplitud del pico: {A_peak:.4f}")
                print(f"Fondo de ruido local: {mu_ruido:.4f} +/- {sigma_ruido:.4f}")
                print(f"SNR local descriptivo: {snr_local:.1f} (sin calibración como valor p)\n")

    axs[3, 0].set_xlabel(etiquetas.get("frecuencia", 'f (kHz)'))
    axs[3, 1].set_xlabel(etiquetas.get("tiempo", 't (ms)'))

    fig.align_ylabels(axs)
    plt.show()


# ===========================================================================
# Correlación cruzada y ajuste de fase
# ===========================================================================


def analizar_correlacion_cruzada_y_fase_nominal(
    senales,
    fs,
    lowcut,
    highcut,
    *,
    ventana_ms=(7.3, 9.5),
    max_lag_muestras=20,
    frecuencia_modo_hz=F0_HZ,
    angulos_nominales_deg=(0, 90, 180, 270),
    etiquetas=None,
):
    """Grafica Pearson por retardo y ajuste lineal de fase NOMINAL, C.

    Argumentos y unidades
    --------------------
    senales: mp1/mp4/mp6/mp8 -> (tiempo ms, señal);
    fs/lowcut/highcut/frecuencia_modo_hz: Hz; ventana_ms: ms; max_lag_muestras:
    muestras; angulos_nominales_deg: grados en orden MP6/MP8/MP1/MP4.

    Resultados y efectos
    -------------------
    Dict matriz_correlacion, lags (muestras), time_lags (ms), nombres, desfases (grados
    módulo 360), m nominal, d_mp*, time_recorte (ms), fs (Hz). No identifica m físico de
    forma única.

    Dependencias
    ------------
    filtrar_pasabanda_fase_cero_etapa_c.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    time_mp1, data_mp1 = senales['mp1'][0], senales['mp1'][1]
    time_mp4, data_mp4 = senales['mp4'][0], senales['mp4'][1]
    time_mp6, data_mp6 = senales['mp6'][0], senales['mp6'][1]
    time_mp8, data_mp8 = senales['mp8'][0], senales['mp8'][1]

    t_inicio = ventana_ms[0]
    t_final = ventana_ms[1]

    mask_time = (time_mp1 >= t_inicio) & (time_mp1 <= t_final)

    time_recorte = time_mp1[mask_time]
    d_mp1 = data_mp1[mask_time]
    d_mp4 = data_mp4[mask_time]
    d_mp6 = data_mp6[mask_time]
    d_mp8 = data_mp8[mask_time]

    dt = time_recorte[1] - time_recorte[0]
    fs_calculada = 1.0 / (dt * 1e-3)  # fs en Hz

    assert np.isclose(fs, fs_calculada, rtol=1e-4)

    senal_filtrada_1 = filtrar_pasabanda_fase_cero_etapa_c(d_mp1, fs, lowcut, highcut)
    senal_filtrada_4 = filtrar_pasabanda_fase_cero_etapa_c(d_mp4, fs, lowcut, highcut)
    senal_filtrada_6 = filtrar_pasabanda_fase_cero_etapa_c(d_mp6, fs, lowcut, highcut)
    senal_filtrada_8 = filtrar_pasabanda_fase_cero_etapa_c(d_mp8, fs, lowcut, highcut)

    senales_simuladas = [senal_filtrada_6, senal_filtrada_8, senal_filtrada_1, senal_filtrada_4]

    senal_ref = senales_simuladas[0]

    max_lag = max_lag_muestras
    lags = np.arange(-max_lag, max_lag + 1)
    time_lags = lags * dt  # Eje X en milisegundos

    matriz_correlacion = []

    for s_target in senales_simuladas:
        p_xy = []
        for L in lags:
            if L < 0:
                x = senal_ref[:L]
                y = s_target[-L:]
            elif L > 0:
                x = senal_ref[L:]
                y = s_target[:-L]
            else:
                x = senal_ref
                y = s_target

            r, _ = stats.pearsonr(x, y)
            p_xy.append(r)

        matriz_correlacion.append(p_xy)

    matriz_correlacion = np.array(matriz_correlacion)
    bobinas_eje_y = np.arange(1, 5)

    f_base = frecuencia_modo_hz  # Hz
    T_ms = (1.0 / f_base) * 1000  # Periodo en milisegundos

    nombres_ordenados = ['MP6', 'MP8', 'MP1', 'MP4']
    indices_matriz = [0, 1, 2, 3]

    angulos_horarios = np.asarray(angulos_nominales_deg)
    desfases_medidos = []

    error_deg = (dt / T_ms) * 360.0

    print("\n--- EXTRACCIÓN DE PHASE SHIFTS (SENTIDO HORARIO) ---")
    for i, idx_original in enumerate(indices_matriz):
        bobina = nombres_ordenados[i]

        idx_max = np.argmax(matriz_correlacion[idx_original])
        lag_optimo = lags[idx_max]
        delta_t_ms = lag_optimo * dt

        desfase_deg = (delta_t_ms / T_ms) * 360.0
        desfase_deg = desfase_deg % 360
        desfases_medidos.append(desfase_deg)

        print(f"Bobina {bobina}: Lag = {lag_optimo:2d} | Retraso = {delta_t_ms:.5f} ms | "
            f"Phase Shift = {desfase_deg:5.1f}° ± {error_deg:.1f}°")

    desfases_unwrapped = np.unwrap(np.deg2rad(desfases_medidos))
    angulos_rad = np.deg2rad(angulos_horarios)

    parametros, covarianza = np.polyfit(angulos_rad, desfases_unwrapped, 1, cov=True)
    m_calculado = parametros[0]
    intercepto = parametros[1]
    err_m = np.sqrt(covarianza[0, 0])

    print(f"\n>> ESTIMACIÓN NOMINAL DEL NÚMERO DE MODO POLOIDAL: |m| = {abs(m_calculado):.2f} ± {err_m:.2f}")

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))

    X, Y = np.meshgrid(time_lags, bobinas_eje_y)
    niveles = np.linspace(-1, 1, 40)
    grafico_contorno = ax1.contourf(X, Y, matriz_correlacion, levels=niveles, cmap='seismic', extend='both')

    ax1.axvline(x=0.0, color='black', linestyle='--', linewidth=1.5)
    for y_val in bobinas_eje_y:
        ax1.axhline(y=y_val, color='black', linestyle='-', linewidth=1.5, alpha=0.3)

    ax1.set_xlabel(etiquetas.get("retardo", r'$\Delta t$ (ms)'), fontsize=12)
    ax1.set_yticks(bobinas_eje_y)
    ax1.set_yticklabels(['MP6', 'MP8', 'MP1', 'MP4'])
    ax1.grid(True, axis='x', linestyle=":", alpha=0.5)

    cbar = fig.colorbar(grafico_contorno, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(etiquetas.get("correlacion", 'Correlación de Pearson ($P_{xy}$)'), fontsize=12)

    ax2.errorbar(angulos_horarios, np.rad2deg(desfases_unwrapped),
                yerr=error_deg, fmt='ko', markersize=6, capsize=4,
                elinewidth=1.5, label=etiquetas.get("datos", 'Datos Experimentales'))

    ax2.plot(angulos_horarios, np.rad2deg(m_calculado * angulos_rad + intercepto),
            'r-', label=etiquetas.get("ajuste_nominal", f'Ajuste nominal ($|m| = {abs(m_calculado):.2f} \\pm {err_m:.2f}$)'))

    ax2.set_xlabel(etiquetas.get("angulo", r'$\Delta\theta$ (°)'), fontsize=12)
    ax2.set_ylabel(etiquetas.get("fase", r'$\Delta\phi$ (°)'), fontsize=12)

    etiquetas_x = [f"{a}\n{b}" for b, a in zip(nombres_ordenados, angulos_horarios)]
    ax2.set_xticks(angulos_horarios)
    ax2.set_xticklabels(etiquetas_x)
    ax2.grid(alpha=0.4)

    # ---> Inversión del orden en la leyenda
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles[::-1], labels[::-1], fontsize=10)

    plt.tight_layout()
    plt.show()

    # Señales recortadas (sin filtrar) que necesita la Etapa D
    return {
        "matriz_correlacion": matriz_correlacion,
        "lags": lags,
        "time_lags": time_lags,
        "nombres": nombres_ordenados,
        "desfases": np.array(desfases_medidos),
        "m": m_calculado,
        "d_mp1": d_mp1,
        "d_mp4": d_mp4,
        "d_mp6": d_mp6,
        "d_mp8": d_mp8,
        "time_recorte": time_recorte,
        "fs": fs
    }


def envolver_fase_radianes(rad):
    """Envuelve ángulos mediante arg(exp(i*rad)).

    Argumentos y unidades
    --------------------
    rad: escalar o array rad.

    Resultados y efectos
    -------------------
    Escalar/array rad, rama principal de numpy.angle.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    return np.angle(np.exp(1j*np.asarray(rad)))


def estimar_retardo_maxima_correlacion_etapa_c(xref_filtrada, x_filtrada, fs, max_lag=20):
    """Busca máximo Pearson con la convención de retardo C.

    Argumentos y unidades
    --------------------
    xref_filtrada/x_filtrada: vectores; fs: Hz, conservado aunque no interviene;
    max_lag: muestras. L>0 compara ref[L:] con objetivo[:-L].

    Resultados y efectos
    -------------------
    Tupla (lag entero muestras, r máximo, lags muestras, corrs). Primer argmax, sin
    valor absoluto.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    lags = np.arange(-max_lag, max_lag+1)
    corrs = np.empty(len(lags))
    for j, L in enumerate(lags):
        if L < 0:
            a, b = xref_filtrada[:L], x_filtrada[-L:]
        elif L > 0:
            a, b = xref_filtrada[L:], x_filtrada[:-L]
        else:
            a, b = xref_filtrada, x_filtrada
        corrs[j] = np.corrcoef(a, b)[0, 1]
    k = int(np.argmax(corrs))
    lag = int(lags[k])
    return lag, float(corrs[k]), lags, corrs


def calcular_fase_y_dispersion_segmentos(
    xref,
    xtgt,
    fs,
    f0=F0_HZ,
    nperseg=NPERSEG_FASE_INDEPENDIENTE,
):
    """Resume fases de segmentos Hann no solapados en bin próximo.

    Argumentos y unidades
    --------------------
    xref/xtgt: vectores; fs/f0: Hz; nperseg: muestras, original 96.

    Resultados y efectos
    -------------------
    Tupla (fases rad, desviación circular rad, R adimensional, frecuencia bin Hz).
    Dispersión descriptiva, no IC.

    Dependencias
    ------------
    calcular_fft_segmentos_hann.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    Zref = calcular_fft_segmentos_hann(xref, nperseg=nperseg, noverlap=0)
    Ztgt = calcular_fft_segmentos_hann(xtgt, nperseg=nperseg, noverlap=0)
    frecs = np.fft.rfftfreq(nperseg, 1/fs)
    j = int(np.argmin(np.abs(frecs-f0)))
    valores = np.conj(Zref[:, j])*Ztgt[:, j]
    fases = np.angle(valores)
    R = float(np.abs(np.mean(np.exp(1j*fases))))
    std_rad = np.sqrt(max(0.0, -2*np.log(max(R, 1e-12))))
    return fases, std_rad, R, frecs[j]


def tabular_ajuste_modal_nominal(
    fases,
    pesos,
    angulos=ANGULOS_NOMINALES_DEG,
    m_min=-8,
    m_max=8,
    *,
    objetivos=TARGETS,
    referencia=REF,
):
    """Tabula residuos circulares de candidatos m con ángulos nominales.

    Argumentos y unidades
    --------------------
    fases: dict rad; pesos: dict adimensional; angulos: dict grados; m_min/m_max:
    enteros inclusivos.

    Resultados y efectos
    -------------------
    DataFrame m_candidato, clase_mod4, RMS_residuo_circular_deg, max_residuo_abs_deg.
    clase_mod4 es alias sólo en geometría nominal equiespaciada.

    Dependencias
    ------------
    envolver_fase_radianes.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    theta0 = np.deg2rad(angulos[referencia])
    theta = np.deg2rad(np.array([angulos[k] for k in objetivos]))-theta0
    y = np.array([fases[k] for k in objetivos])
    w = np.array([pesos[k] for k in objetivos])
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Pesos de coherencia inválidos")
    rows = []
    for m in range(m_min, m_max+1):
        pred = envolver_fase_radianes(-m*theta)
        residuos = envolver_fase_radianes(y-pred)
        rms = np.rad2deg(np.sqrt(np.sum(w*residuos**2)/w.sum()))
        rows.append({"m_candidato": m, "clase_mod4": m%4,
                     "RMS_residuo_circular_deg": rms,
                     "max_residuo_abs_deg": np.rad2deg(np.max(np.abs(residuos)))})
    return pd.DataFrame(rows)


# ===========================================================================
# Monte Carlo auditado
# ===========================================================================


def generar_subrogado_fourier_validado(senal, rng):
    """Aleatoriza fases Fourier interiores con validación de señal.

    Argumentos y unidades
    --------------------
    senal: vector finito >=3; rng: Generator consumido sin reinicio.

    Resultados y efectos
    -------------------
    Array real; preserva magnitud rFFT, DC con signo y Nyquist para N par.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    senal = np.asarray(senal, dtype=float)
    if senal.ndim != 1 or senal.size < 3 or not np.all(np.isfinite(senal)):
        raise ValueError("senal debe ser un vector finito de >= 3 muestras")

    n = senal.size
    espectro = np.fft.rfft(senal)
    espectro_falso = espectro.copy()

    # k=0 (DC) se conserva; el último k es Nyquist SOLO si n es par.
    ultimo_exclusivo = len(espectro) - 1 if n % 2 == 0 else len(espectro)
    indices = np.arange(1, ultimo_exclusivo)
    fases = rng.uniform(0.0, 2.0 * np.pi, size=indices.size)
    espectro_falso[indices] = np.abs(espectro[indices]) * np.exp(1j * fases)

    return np.fft.irfft(espectro_falso, n=n)


def evaluar_correlacion_monte_carlo_auditado(
    frecuencia_modo,
    lowcut_D,
    highcut_D,
    senales_recortadas,
    N_iteraciones=1000,
    alinear_subrogados=True,
    graficar=False,
    verbose=True,
    rng=None,
    modo_subrogados="antes_filtro",
    *,
    referencia=REF,
    bobinas=BOBINAS,
    objetivos=TARGETS,
    angulos=ANGULOS,
    etiquetas=None,
):
    """Evalúa Pearson alineado con subrogados e idéntico procesamiento.

    Argumentos y unidades
    --------------------
    frecuencia_modo/lowcut_D/highcut_D: Hz; senales_recortadas: d_mp*, time_recorte ms,
    fs Hz; N_iteraciones: B; rng: Generator o None (no determinista). modo_subrogados:
    antes_filtro/despues_filtro; alinear_subrogados afecta observación Y nulo; angulos:
    grados nominales.

    Resultados y efectos
    -------------------
    Dict corr_reales, correlaciones_nulas, p_values, n_iteraciones, frecuencia_modo,
    lowcut, highcut, modo_subrogados. Cola derecha (k+1)/(B+1), sin corrección múltiple.
    Referencia nula compartida por iteración; preservar orden y consumo RNG.

    Dependencias
    ------------
    desplazar_senal_circular_fft, generar_subrogado_fourier_validado.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    if modo_subrogados not in ("antes_filtro", "despues_filtro"):
        raise ValueError("modo_subrogados debe ser 'antes_filtro' o 'despues_filtro'")
    if not isinstance(N_iteraciones, (int, np.integer)) or N_iteraciones < 1:
        raise ValueError("N_iteraciones debe ser entero positivo")
    if rng is None:
        rng = np.random.default_rng()
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng debe ser un objeto np.random.Generator")

    fs = float(senales_recortadas["fs"])
    if not (0 < lowcut_D < highcut_D < fs / 2):
        raise ValueError("Comprobar la banda de paso y la frecuencia de muestreo")
    if frecuencia_modo <= 0:
        raise ValueError("frecuencia_modo debe ser positiva")

    senales = {
        bobina: np.asarray(senales_recortadas[f"d_{bobina.lower()}"], dtype=float)
        for bobina in bobinas
    }
    longitudes = {len(x) for x in senales.values()}
    if len(longitudes) != 1:
        raise ValueError("Las cuatro señales deben tener igual longitud")
    n = next(iter(longitudes))
    if n < 32 or any(x.ndim != 1 or not np.all(np.isfinite(x)) for x in senales.values()):
        raise ValueError("Señales unidimensionales finitas con >= 32 muestras")

    time_recorte = np.asarray(senales_recortadas["time_recorte"], dtype=float)
    if time_recorte.ndim != 1 or len(time_recorte) != n:
        raise ValueError("time_recorte debe tener la misma longitud que las señales")
    # Se mantiene la convención del detector original: tiempo en milisegundos.
    dt_seg = float(np.mean(np.diff(time_recorte))) * 1e-3
    if not (dt_seg > 0 and np.isfinite(dt_seg)):
        raise ValueError("El eje temporal debe ser creciente (en ms)")
    if not np.isclose(dt_seg, 1.0 / fs, rtol=1e-3):
        raise ValueError("El paso de time_recorte (ms) no concuerda con fs")

    periodo = 1.0 / frecuencia_modo
    mapa_lags = {
        bobina: (angulo / 360.0) * periodo
        for bobina, angulo in angulos.items()
    }

    # Coeficientes de filtro exactamente como en la implementación original.
    nyq = 0.5 * fs
    b, a = butter(4, [lowcut_D / nyq, highcut_D / nyq], btype="band")

    def filtrar(x):
        return filtfilt(b, a, x)

    def alinear(x, bobina):
        if not alinear_subrogados:
            return x
        return desplazar_senal_circular_fft(x, -mapa_lags[bobina], dt_seg)

    # Observación: ruido crudo -> filtro -> (opcionalmente) desplazamiento.
    senales_filtradas = {bobina: filtrar(senales[bobina]) for bobina in bobinas}
    senales_observadas = {
        bobina: alinear(senales_filtradas[bobina], bobina)
        for bobina in bobinas
    }
    corr_reales = {
        target: float(stats.pearsonr(senales_observadas[referencia],
                                     senales_observadas[target]).statistic)
        for target in objetivos
    }

    def subrogado_evaluado(bobina):
        if modo_subrogados == "antes_filtro":
            subrogado_crudo = generar_subrogado_fourier_validado(senales[bobina], rng)
            return alinear(filtrar(subrogado_crudo), bobina)

        # Modo de control: mantener fase aleatoria DESPUÉS del filtro.
        subrogado_filtrado = generar_subrogado_fourier_validado(
            senales_filtradas[bobina], rng
        )
        return alinear(subrogado_filtrado, bobina)

    correlaciones_nulas = {
        target: np.empty(N_iteraciones, dtype=float) for target in objetivos
    }
    for j in range(N_iteraciones):
        # Una sola referencia subrogada para los tres pares en esta iteración.
        surr_ref_eval = subrogado_evaluado(referencia)
        for target in objetivos:
            surr_target_eval = subrogado_evaluado(target)
            correlaciones_nulas[target][j] = stats.pearsonr(
                surr_ref_eval, surr_target_eval
            ).statistic

    p_values = {
        target: (int(np.count_nonzero(correlaciones_nulas[target] >= corr_reales[target])) + 1)
                / (N_iteraciones + 1)
        for target in objetivos
    }

    if verbose:
        print(f"Modo: {modo_subrogados}; B={N_iteraciones}; alineadas={alinear_subrogados}")
        for target in objetivos:
            print(f"{referencia}–{target}: r_obs={corr_reales[target]:+.5f}, p={p_values[target]:.6f}")

    if graficar:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, target in zip(axes, objetivos):
            ax.hist(correlaciones_nulas[target], bins=30, alpha=0.7,
                    edgecolor="black", label=etiquetas.get("subrogados", "Subrogados"))
            ax.axvline(corr_reales[target], color="red", ls="--",
                       label=etiquetas.get("observado", f"r_obs={corr_reales[target]:.3f}\np={p_values[target]:.4f}"))
            ax.set(title=etiquetas.get("par", f"{referencia}–{target}"), xlabel=etiquetas.get("correlacion", "Correlación r"))
            ax.legend()
        axes[0].set_ylabel(etiquetas.get("conteo", "Frecuencia"))
        fig.tight_layout()
        plt.show()

    return {
        "corr_reales": corr_reales,
        "correlaciones_nulas": correlaciones_nulas,
        "p_values": p_values,
        "n_iteraciones": N_iteraciones,
        "frecuencia_modo": frecuencia_modo,
        "lowcut": lowcut_D,
        "highcut": highcut_D,
        "modo_subrogados": modo_subrogados,
    }


# ===========================================================================
# Coherencia espectral E1–E4
# ===========================================================================


def calcular_fft_segmentos_hann(x, nperseg=NPERSEG, noverlap=NOVERLAP):
    """Calcula rFFT de segmentos detrendidos con Hann periódica.

    Argumentos y unidades
    --------------------
    x: vector; nperseg/noverlap: muestras; descarta sobrante final.

    Resultados y efectos
    -------------------
    Array complejo [segmento, frecuencia], sin normalización de densidad.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    x = np.asarray(x, dtype=float)
    paso = nperseg - noverlap
    if paso <= 0 or len(x) < nperseg:
        raise ValueError("Segmentación inválida")
    inicios = np.arange(0, len(x)-nperseg+1, paso)
    segmentos = np.stack([x[s:s+nperseg] for s in inicios])
    segmentos -= segmentos.mean(axis=1, keepdims=True)
    segmentos *= get_window("hann", nperseg, fftbins=True)[None, :]
    return np.fft.rfft(segmentos, axis=1)


def calcular_coherencia_y_fase_desde_fft(z_ref, z_target):
    """Calcula coherencia cuadrática y fase de FFT promediadas.

    Argumentos y unidades
    --------------------
    z_ref/z_target: matrices complejas [segmento, frecuencia].

    Resultados y efectos
    -------------------
    Tupla (MSC adimensional en [0,1], fase rad). Sxy=mean(conj(ref)*objetivo).

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    sxy = np.mean(np.conj(z_ref)*z_target, axis=0)
    sxx = np.mean(np.abs(z_ref)**2, axis=0)
    syy = np.mean(np.abs(z_target)**2, axis=0)
    msc = np.clip(np.abs(sxy)**2 / np.maximum(sxx*syy, np.finfo(float).tiny), 0.0, 1.0)
    return msc, np.angle(sxy)


def generar_subrogado_fourier_sin_validacion(x, rng):
    """Aleatoriza fases Fourier interiores sin validación, variante E.

    Argumentos y unidades
    --------------------
    x: vector; rng: Generator consumido sin reinicio.

    Resultados y efectos
    -------------------
    Array real; conserva DC y Nyquist. Variante separada del generador validado.

    Dependencias
    ------------
    NumPy/SciPy y argumentos explícitos.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    x = np.asarray(x, dtype=float)
    X = np.fft.rfft(x)
    Y = X.copy()  # preserva DC con signo y Nyquist real cuando N par
    hasta = len(X)-1 if len(x) % 2 == 0 else len(X)
    fases = rng.uniform(0, 2*np.pi, size=hasta-1)
    Y[1:hasta] = np.abs(X[1:hasta])*np.exp(1j*fases)
    return np.fft.irfft(Y, n=len(x))


def calcular_coherencia_y_fase_pares(
    datos,
    indices=None,
    *,
    referencia=REF,
    nperseg=NPERSEG,
    noverlap=NOVERLAP,
    objetivos=TARGETS,
):
    """Calcula MSC y fase de cada par respecto de referencia.

    Argumentos y unidades
    --------------------
    datos: d_mp*; indices: bins o None; nperseg/noverlap: muestras; objetivos: orden de
    pares.

    Resultados y efectos
    -------------------
    Tupla matrices [par, bin]: coherencia adimensional y fase rad.

    Dependencias
    ------------
    calcular_coherencia_y_fase_desde_fft, calcular_fft_segmentos_hann.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    zref = calcular_fft_segmentos_hann(datos[f"d_{referencia.lower()}"], nperseg=nperseg, noverlap=noverlap)
    filas_msc, filas_fase = [], []
    for target in objetivos:
        z = calcular_fft_segmentos_hann(datos[f"d_{target.lower()}"], nperseg=nperseg, noverlap=noverlap)
        msc, fase = calcular_coherencia_y_fase_desde_fft(zref, z)
        filas_msc.append(msc if indices is None else msc[indices])
        filas_fase.append(fase if indices is None else fase[indices])
    return np.stack(filas_msc), np.stack(filas_fase)


def calcular_coherencia_pares(
    datos,
    indices=None,
    *,
    referencia=REF,
    nperseg=NPERSEG,
    noverlap=NOVERLAP,
    objetivos=TARGETS,
):
    """Obtiene solamente MSC para los pares especificados.

    Argumentos y unidades
    --------------------
    datos/indices y configuración FFT como calcular_coherencia_y_fase_pares.

    Resultados y efectos
    -------------------
    Matriz coherencia adimensional [par, bin].

    Dependencias
    ------------
    calcular_coherencia_y_fase_pares.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    return calcular_coherencia_y_fase_pares(
        datos, indices, referencia=referencia, nperseg=nperseg,
        noverlap=noverlap, objetivos=objetivos,
    )[0]


def generar_distribucion_nula_espectral(
    datos,
    b,
    rng,
    indices,
    *,
    bobinas=BOBINAS,
    objetivos=TARGETS,
    referencia=REF,
    nperseg=NPERSEG,
    noverlap=NOVERLAP,
):
    """Genera distribuciones conjuntas de coherencia y fase, variante E.

    Argumentos y unidades
    --------------------
    datos: d_mp*; b: réplicas; rng: Generator; indices: bins; bobinas: orden consumo
    RNG; objetivos: orden pares.

    Resultados y efectos
    -------------------
    Tupla (MSC, fase rad) [b, par, bin]; una referencia subrogada por réplica.

    Dependencias
    ------------
    calcular_coherencia_y_fase_pares, generar_subrogado_fourier_sin_validacion.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    """
    surr_msc = np.empty((b, len(objetivos), len(indices)), dtype=float)
    surr_fase = np.empty_like(surr_msc)
    for j in range(b):
        datos_surr = {
            f"d_{nombre.lower()}": generar_subrogado_fourier_sin_validacion(
                datos[f"d_{nombre.lower()}"], rng)
            for nombre in bobinas
        }
        surr_msc[j], surr_fase[j] = calcular_coherencia_y_fase_pares(
            datos_surr, indices, referencia=referencia, nperseg=nperseg,
            noverlap=noverlap, objetivos=objetivos,
        )
    return surr_msc, surr_fase


def analizar_coherencia_espectral_e1(
    datos,
    salida=SALIDA,
    *,
    referencia=REF,
    nperseg=NPERSEG,
    noverlap=NOVERLAP,
    shot=SHOT,
    objetivos=TARGETS,
    frecuencia_modo_hz=F0_HZ,
    banda_hz=BANDA_HZ,
    t_inicio_ms=T_INICIO_MS,
    t_fin_ms=T_FIN_MS,
    bobinas=BOBINAS,
    nperseg_fase=NPERSEG_FASE_INDEPENDIENTE,
    limites_frecuencia_khz=(0, 60),
    etiquetas=None,
):
    """Calcula Welch/CSD y coherencia cuadrática E1 sin pasabanda.

    Argumentos y unidades
    --------------------
    datos: señales corregidas; salida: Path existente; frecuencia_modo_hz/banda_hz: Hz;
    nperseg/noverlap: muestras; shot: etiqueta.

    Resultados y efectos
    -------------------
    Dict tabla, pares (Sxx/Syy/Sxy, msc, fase rad, j_pico), f Hz, j_f0, banda_indices,
    fs Hz, n. Guarda E1_coherencia.csv/png; verifica MSC manual.

    Dependencias
    ------------
    calcular_coherencia_y_fase_desde_fft, calcular_fft_segmentos_hann,
    verificar_senales_para_coherencia.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    fs, n = verificar_senales_para_coherencia(
        datos, t_inicio_ms=t_inicio_ms, t_fin_ms=t_fin_ms,
        bobinas=bobinas, banda_hz=banda_hz, nperseg_fase=nperseg_fase,
    )
    opts = dict(fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
                detrend="constant", scaling="density")
    xref = datos[f"d_{referencia.lower()}"]
    f, sxx = welch(xref, **opts)
    j_f0 = int(np.argmin(np.abs(f - frecuencia_modo_hz)))
    banda = np.flatnonzero((f >= banda_hz[0]) & (f <= banda_hz[1]))
    if banda.size == 0:
        raise ValueError("No hay bins de Welch en la banda nominal")
    filas, resultados = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, target in zip(axes, objetivos):
        x = datos[f"d_{target.lower()}"]
        _, syy = welch(x, **opts)
        _, sxy = csd(xref, x, **opts)  # SciPy: conjugado de referencia por objetivo
        _, c2 = coherence(xref, x, fs=fs, window="hann", nperseg=nperseg,
                          noverlap=noverlap, detrend="constant")
        manual, _ = calcular_coherencia_y_fase_desde_fft(
            calcular_fft_segmentos_hann(xref, nperseg=nperseg, noverlap=noverlap),
            calcular_fft_segmentos_hann(x, nperseg=nperseg, noverlap=noverlap),
        )
        if not np.allclose(c2, manual, rtol=1e-9, atol=1e-10):
            raise AssertionError("Incompatibilidad entre MSC Welch y FFT segmentada")
        j_peak = int(banda[np.argmax(c2[banda])])
        fase = np.angle(sxy)
        filas.append({
            "Par": f"{referencia}-{target}", "n": n, "fs_Hz": fs,
            "nperseg": nperseg, "noverlap": noverlap,
            "N_segmentos_solapados": 1 + (n-nperseg)//(nperseg-noverlap),
            "f_bin_fija_Hz": f[j_f0], "MSC_fija": c2[j_f0],
            "fase_fija_deg": np.rad2deg(fase[j_f0]),
            "f_pico_banda_Hz": f[j_peak], "MSC_pico_banda": c2[j_peak],
            "fase_pico_deg": np.rad2deg(fase[j_peak])
        })
        resultados[target] = {"f": f, "Sxx": sxx, "Syy": syy, "Sxy": sxy,
                              "msc": c2, "fase": fase, "j_pico": j_peak}
        ax.plot(f/1000, c2)
        ax.axvspan(*np.array(banda_hz)/1000, color="gray", alpha=.16)
        ax.axvline(f[j_f0]/1000, linestyle="--", linewidth=1)
        ax.set(xlabel=etiquetas.get("frecuencia", "Frecuencia (kHz)"), title=etiquetas.get("par", f"{referencia}–{target}"),
               xlim=limites_frecuencia_khz, ylim=(0, 1.05))
        ax.grid(alpha=.2)
    axes[0].set_ylabel(etiquetas.get("coherencia", "Coherencia cuadrática C²(f)"))
    fig.suptitle(etiquetas.get("titulo", f"E1 | Coherencia espectral, shot {shot} | {nperseg}/{noverlap}"))
    fig.tight_layout()
    fig.savefig(salida/"E1_coherencia.png", dpi=170)
    plt.close(fig)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida/"E1_coherencia.csv", index=False)
    print("\n=== E1: coherencia espectral ===")
    print(tabla[["Par","MSC_fija","MSC_pico_banda","fase_fija_deg"]].round(4).to_string(index=False))
    return {"tabla": tabla, "pares": resultados, "f": f, "j_f0": j_f0,
            "banda_indices": banda, "fs": fs, "n": n}


def evaluar_significancia_coherencia_e2(
    datos,
    e1,
    salida=SALIDA,
    b=B_SURROGADOS,
    seed=SEMILLA_E2,
    *,
    referencia=REF,
    nperseg=NPERSEG,
    noverlap=NOVERLAP,
    objetivos=TARGETS,
    frecuencia_modo_hz=F0_HZ,
    alpha_familiar=ALPHA_FAMILIAR,
    bobinas=BOBINAS,
    etiquetas=None,
):
    """Contrasta MSC con nulo de fases y máximos para FWER, E2.

    Argumentos y unidades
    --------------------
    datos: d_mp*; e1: E1 compatible; salida: Path existente; b: réplicas; seed: semilla
    original 20261114; frecuencia_modo_hz: Hz; alpha_familiar: umbral.

    Resultados y efectos
    -------------------
    Dict tabla, nula, fase_nula rad, j_local_f0, obs, max_nulo, p_omnibus. Guarda
    CSV/NPZ/PNG E2. No es test de isla magnética.

    Dependencias
    ------------
    calcular_coherencia_pares, generar_distribucion_nula_espectral.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    indices = e1["banda_indices"]
    freqs = e1["f"][indices]
    j_local_f0 = int(np.argmin(np.abs(freqs-frecuencia_modo_hz)))
    obs = calcular_coherencia_pares(
        datos, indices, referencia=referencia, nperseg=nperseg,
        noverlap=noverlap, objetivos=objetivos,
    )
    rng = np.random.default_rng(seed)
    nula, fase_nula = generar_distribucion_nula_espectral(
        datos, b, rng, indices, bobinas=bobinas, objetivos=objetivos,
        referencia=referencia, nperseg=nperseg, noverlap=noverlap,
    )
    max_fijo = nula[:, :, j_local_f0].max(axis=1)
    max_total = nula.max(axis=(1, 2))
    filas = []
    for i, target in enumerate(objetivos):
        obs_fijo = float(obs[i, j_local_f0])
        j_peak = int(obs[i].argmax())
        obs_best = float(obs[i, j_peak])
        p_local = (1+np.count_nonzero(nula[:, i, j_local_f0]>=obs_fijo))/(b+1)
        p_corr_fija = (1+np.count_nonzero(max_fijo>=obs_fijo))/(b+1)
        p_corr_banda = (1+np.count_nonzero(max_total>=obs_best))/(b+1)
        filas.append({
            "Par": f"{referencia}-{target}", "f_fija_Hz": freqs[j_local_f0],
            "MSC_fija": obs_fijo, "p_local_fijo": p_local,
            "p_FWER_fijo_3pares": p_corr_fija,
            "rechaza_FWER_fijo": bool(p_corr_fija < alpha_familiar),
            "f_max_banda_Hz": freqs[j_peak], "MSC_max_banda": obs_best,
            "p_FWER_3pares_x_banda": p_corr_banda,
            "rechaza_FWER_banda": bool(p_corr_banda < alpha_familiar),
            "B": b
        })
    tabla = pd.DataFrame(filas)
    p_omnibus = (1+np.count_nonzero(max_total>=obs.max()))/(b+1)
    tabla.to_csv(salida/"E2_significancia.csv", index=False)
    np.savez_compressed(salida/"E2_distribucion_nula.npz",
                        MSC_obs_banda=obs, MSC_surr_banda=nula,
                        fase_surr_banda_rad=fase_nula,
                        frecuencias_banda_Hz=freqs,
                        max_nulo_3pares_banda=max_total)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(max_total, bins=40, alpha=.8)
    ax.axvline(obs.max(), color="darkred", linestyle="--", linewidth=2,
               label=etiquetas.get("observado", f"Máximo observado, p={p_omnibus:.4f}"))
    ax.set(xlabel=etiquetas.get("maximo_coherencia", "Máxima coherencia entre pares y frecuencias"),
           ylabel=etiquetas.get("conteo", "Número de subrogados"),
           title=etiquetas.get("titulo", "E2 | Nulo de fases Fourier independientes"))
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(salida/"E2_maximo_nulo.png", dpi=170)
    plt.close(fig)
    print("\n=== E2: significancia espectral ===")
    print(tabla[["Par","MSC_fija","p_local_fijo","p_FWER_fijo_3pares",
                 "p_FWER_3pares_x_banda"]].round(5).to_string(index=False))
    print(f"p ómnibus (máximo 3 pares x {len(indices)} bins): {p_omnibus:.5f}")
    return {"tabla": tabla, "nula": nula, "fase_nula": fase_nula,
            "j_local_f0": j_local_f0, "obs": obs,
            "max_nulo": max_total, "p_omnibus": p_omnibus}


def comparar_fase_espectral_y_retardo_e3(
    datos,
    e1,
    salida=SALIDA,
    *,
    referencia=REF,
    max_lag=20,
    objetivos=TARGETS,
    frecuencia_modo_hz=F0_HZ,
    banda_hz=BANDA_HZ,
    nperseg_fase=NPERSEG_FASE_INDEPENDIENTE,
    limites_frecuencia_khz=(15, 35),
    etiquetas=None,
):
    """Compara fase CSD con fase del retardo, E3.

    Argumentos y unidades
    --------------------
    datos/e1: compatibles; salida: Path existente; banda_hz/frecuencia_modo_hz: Hz;
    nperseg_fase/max_lag: muestras. Butterworth SOS orden 4, sin media móvil.

    Resultados y efectos
    -------------------
    Dict tabla y fase_rad por objetivo. Guarda E3_fase_y_lag.csv/png.
    phi_lag=+2*pi*f*lag/fs; conserva ambigüedad de período y frecuencias de bin/nominal
    distintas.

    Dependencias
    ------------
    envolver_fase_radianes, calcular_fase_y_dispersion_segmentos,
    estimar_retardo_maxima_correlacion_etapa_c.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    fs = e1["fs"]
    sos = butter(4, banda_hz, btype="bandpass", fs=fs, output="sos")
    xref = datos[f"d_{referencia.lower()}"]
    ref_f = sosfiltfilt(sos, xref)
    j = e1["j_f0"]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, target in zip(axes, objetivos):
        x = datos[f"d_{target.lower()}"]
        estimado = e1["pares"][target]
        phi_cross = float(estimado["fase"][j])
        fases_seg, disp, R, f_nosolape = calcular_fase_y_dispersion_segmentos(
            xref, x, fs, f0=frecuencia_modo_hz, nperseg=nperseg_fase,
        )
        lag, corr, lags, corrs = estimar_retardo_maxima_correlacion_etapa_c(
            ref_f, sosfiltfilt(sos, x), fs, max_lag=max_lag,
        )
        # Etapa C: xref[L:] vs target[:-L], de modo que phi_target-ref=+2π f L/fs.
        phi_lag = float(envolver_fase_radianes(2*np.pi*frecuencia_modo_hz*lag/fs))
        delta = float(envolver_fase_radianes(phi_cross - phi_lag))
        rows.append({
            "Par": f"{referencia}-{target}", "f_CSD_Hz": e1["f"][j],
            "fase_CSD_deg": np.rad2deg(phi_cross),
            "MSC_fija": estimado["msc"][j],
            "f_segmentos_indep_Hz": f_nosolape,
            "N_segmentos_no_solapados": len(fases_seg),
            "R_fases_segmentos": R,
            "dispersion_circular_deg_descriptiva": np.rad2deg(disp),
            "lag_max_muestras": lag, "lag_max_us": 1e6*lag/fs,
            "r_max_lag": corr, "fase_lag_deg": np.rad2deg(phi_lag),
            "diferencia_CSD_lag_deg": np.rad2deg(delta)
        })
        ax.plot(e1["f"]/1000, np.rad2deg(estimado["fase"]), marker=".", linewidth=1)
        ax.axvspan(*np.array(banda_hz)/1000, color="gray", alpha=.2)
        ax.plot(e1["f"][j]/1000, np.rad2deg(phi_cross), "o", label=etiquetas.get("bin_fijo", f"Bin {frecuencia_modo_hz/1000:g} kHz"))
        ax.set(xlabel=etiquetas.get("frecuencia", "Frecuencia (kHz)"), title=etiquetas.get("par", f"{referencia}–{target}"),
               xlim=limites_frecuencia_khz, ylim=(-190, 190))
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_ylabel(etiquetas.get("fase", "arg Sxy (grados)"))
    fig.suptitle(etiquetas.get("titulo", f"E3 | Fase cruzada: referencia {referencia}"))
    fig.tight_layout()
    fig.savefig(salida/"E3_fase_cruzada.png", dpi=170)
    plt.close(fig)
    tabla = pd.DataFrame(rows)
    tabla.to_csv(salida/"E3_fase_y_lag.csv", index=False)
    print("\n=== E3: fase y retardo ===")
    cols = ["Par","fase_CSD_deg","dispersion_circular_deg_descriptiva",
            "fase_lag_deg","diferencia_CSD_lag_deg"]
    print(tabla[cols].round(2).to_string(index=False))
    return {"tabla": tabla, "fase_rad": {
        target: float(e1["pares"][target]["fase"][j]) for target in objetivos}}


def evaluar_compatibilidad_modal_nominal_e4(
    e1,
    e2,
    e3,
    salida=SALIDA,
    angulos=ANGULOS_NOMINALES_DEG,
    n_sim=500,
    sigma_ilustrativo_deg=20.,
    seed=20261115,
    *,
    objetivos=TARGETS,
    referencia=REF,
    etiquetas=None,
):
    """Evalúa compatibilidad modal NOMINAL y confusión de cuatro clases E4.

    Argumentos y unidades
    --------------------
    e1/e2/e3: compatibles; salida: Path existente; angulos: grados nominales MP6=0,
    MP8=90, MP1=180, MP4=270; n_sim: réplicas por clase; sigma_ilustrativo_deg: ruido
    hipotético grados; seed: 20261115.

    Resultados y efectos
    -------------------
    Dict ajustes, alias, confusion, mejor_clase, p_patron_nominal, rms_nulo; guarda
    CSV/PNG. Conserva cuatro clases módulo 4 y cuatro perturbaciones; NO generalizar a
    geometría arbitraria ni identificar m físico. El argumento angulos histórico no
    elimina esta restricción.

    Dependencias
    ------------
    envolver_fase_radianes, tabular_ajuste_modal_nominal.
    Los parámetros keyword-only sustituyen constantes originales y se propagan
    a las funciones dependientes. Rutas relativas respecto del cwd.
    etiquetas: dict opcional de textos por clave; consultar inventario.
    """
    etiquetas = {} if etiquetas is None else etiquetas
    pesos = {k: max(float(e1["pares"][k]["msc"][e1["j_f0"]]), 1e-6)
             for k in objetivos}
    ajustes = tabular_ajuste_modal_nominal(
        e3["fase_rad"], pesos, angulos=angulos,
        objetivos=objetivos, referencia=referencia,
    )
    ajustes.to_csv(salida/"E4_ajuste_m_nominal.csv", index=False)
    mejor = ajustes.loc[ajustes["RMS_residuo_circular_deg"].idxmin()]
    # Prueba DESCRIPTIVA CONDICIONAL del patrón angular a f fija. En cada
    # subrogado volvemos a escoger la mejor de las cuatro clases mod 4;
    # esto corrige la selección de la clase espacial.
    j_fijo = e2["j_local_f0"]
    fases_null = e2["fase_nula"][:, :, j_fijo]
    msc_null = e2["nula"][:, :, j_fijo]
    theta = np.deg2rad(np.array([angulos[k]-angulos[referencia] for k in objetivos]))
    candidatos = np.arange(4)
    prediccion = -candidatos[:, None]*theta[None, :]
    resid = envolver_fase_radianes(fases_null[:, None, :] - prediccion[None, :, :])
    wnull = np.maximum(msc_null, 1e-6)
    rms_surr = np.rad2deg(np.sqrt(
        np.sum(wnull[:, None, :] * resid**2, axis=2) /
        np.sum(wnull, axis=1)[:, None]
    )).min(axis=1)
    rms_obs = float(mejor["RMS_residuo_circular_deg"])
    p_clase = (1+int(np.count_nonzero(rms_surr <= rms_obs)))/(len(rms_surr)+1)
    pd.DataFrame({"RMS_mejor_nulo_deg": rms_surr}).to_csv(
        salida/"E4_nulo_ajuste_modal.csv", index=False)
    # Aliasing exacto en el arreglo nominal: 0, 90, 180, 270 grados.
    modos = np.arange(-8, 9)
    th = np.deg2rad(np.array([angulos[k]-angulos[referencia] for k in objetivos]))
    predicted = np.stack([envolver_fase_radianes(-m*th) for m in modos])
    alias = np.zeros((len(modos), len(modos)), dtype=int)
    for i in range(len(modos)):
        for j in range(len(modos)):
            alias[i,j] = int(np.max(np.abs(envolver_fase_radianes(predicted[i]-predicted[j]))) < 1e-10)
    pd.DataFrame(alias, index=modos, columns=modos).to_csv(
        salida/"E4_matriz_alias_exacto_nominal.csv")
    # Confusión ilustrativa de CLASES, no de m único, con ruido angular hipotético.
    rng = np.random.default_rng(seed)
    matriz = np.zeros((4, 4), dtype=int)
    for clase_real in range(4):
        for _ in range(n_sim):
            # Ruido independiente en 4 canales; referencia también es ruidosa.
            perturbaciones = np.deg2rad(rng.normal(0, sigma_ilustrativo_deg, 4))
            ref_error = perturbaciones[0]
            fases_sim = {k: float(envolver_fase_radianes(-clase_real*np.deg2rad(
                angulos[k]-angulos[referencia]) + perturbaciones[j+1]-ref_error))
                for j,k in enumerate(objetivos)}
            t = tabular_ajuste_modal_nominal(
                fases_sim, pesos, angulos, m_min=0, m_max=3,
                objetivos=objetivos, referencia=referencia,
            )
            elegido = int(t.loc[t["RMS_residuo_circular_deg"].idxmin(), "clase_mod4"])
            matriz[clase_real, elegido] += 1
    df_conf = pd.DataFrame(matriz, index=[f"m≡{k} real" for k in range(4)],
                           columns=[f"m≡{k} estimado" for k in range(4)])
    df_conf.to_csv(salida/"E4_confusion_ilustrativa_clases.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    clases = ajustes[ajustes["m_candidato"].isin(range(4))]
    axes[0].bar(clases["m_candidato"].astype(str), clases["RMS_residuo_circular_deg"])
    axes[0].set(xlabel=etiquetas.get("clase_modal", "Clase modal m mod 4"), ylabel=etiquetas.get("rms", "RMS circular (grados)"),
                title=etiquetas.get("ajuste_nominal", "Ajuste espacial nominal"))
    img = axes[1].imshow(matriz, aspect="equal")
    axes[1].set(xticks=range(4), yticks=range(4),
                xlabel=etiquetas.get("clase_estimada", "Clase estimada"), ylabel=etiquetas.get("clase_inyectada", "Clase inyectada"),
                title=etiquetas.get("confusion", f"Confusión idealizada (ruido {sigma_ilustrativo_deg:.0f}°)"))
    fig.colorbar(img, ax=axes[1], label=etiquetas.get("conteo_simulaciones", "Número de simulaciones"))
    axes[2].hist(rms_surr, bins=35)
    axes[2].axvline(rms_obs, color="darkred", linestyle="--", linewidth=2,
                    label=etiquetas.get("observado", f"Observado p={p_clase:.4f}"))
    axes[2].set(xlabel=etiquetas.get("rms_nulo", "RMS mínimo de 4 clases (grados)"),
                ylabel=etiquetas.get("conteo_subrogados", "Cantidad de subrogados"),
                title=etiquetas.get("prueba_angular", "Prueba angular, f fija"))
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(salida/"E4_ajuste_y_confusion.png", dpi=170)
    plt.close(fig)
    print("\n=== E4: compatibilidad espacial SOLO NOMINAL ===")
    print(ajustes[ajustes["m_candidato"].isin(range(4))].round(2).to_string(index=False))
    print(f"Mejor clase nominal m mod 4: {int(mejor['clase_mod4'])}; "
          f"RMS = {mejor['RMS_residuo_circular_deg']:.2f} grados")
    print(f"p condicional para el MEJOR ajuste de 4 clases: {p_clase:.5f}")
    print("ALIASES EXACTOS: m y m+4k; NO identificación única de m físico.")
    return {"ajustes": ajustes, "alias": alias, "confusion": df_conf,
            "mejor_clase": int(mejor["clase_mod4"]),
            "p_patron_nominal": p_clase, "rms_nulo": rms_surr}


# Control instrumental F1: no incluido ni ejecutado por este módulo.

# Alias de compatibilidad: misma función y mismos argumentos posicionales.
correccion_corriente = corregir_offset_corriente_plasma
integrar_mirnov = integrar_voltaje_mirnov_a_campo
serial_correlation = calcular_correlacion_serial_pearson
autocorr = calcular_autocorrelacion_pearson
zero_phase_bandpass_C = filtrar_pasabanda_fase_cero_etapa_c
zero_phase_bandpass_D = filtrar_pasabanda_fase_cero_etapa_d
desplazar_senal_fft = desplazar_senal_circular_fft
autocorrelacion = analizar_autocorrelacion_y_espectro
espectrograma = analizar_espectros_y_espectrogramas
analisis_correlacion_cruzada = analizar_correlacion_cruzada_y_fase_nominal
generar_subrogado_fase_aleatoria = generar_subrogado_fourier_validado
monte_carlo_auditado = evaluar_correlacion_monte_carlo_auditado
segment_fft = calcular_fft_segmentos_hann
msc_a_partir_fft = calcular_coherencia_y_fase_desde_fft
verificar = verificar_senales_para_coherencia
copiar_senales = copiar_senales_mirnov
cargar_nxs = cargar_mirnov_nxs_plasma_menos_vacio
obtener_senales = obtener_senales_mirnov_experimentales
experimento_e1 = analizar_coherencia_espectral_e1
subrogado_fases_globales = generar_subrogado_fourier_sin_validacion
msc_y_fase_conjunta = calcular_coherencia_y_fase_pares
msc_conjunta = calcular_coherencia_pares
permutaciones_espectrales = generar_distribucion_nula_espectral
experimento_e2 = evaluar_significancia_coherencia_e2
envolver = envolver_fase_radianes
fase_y_dispersion_segmentos = calcular_fase_y_dispersion_segmentos
lag_etapa_c = estimar_retardo_maxima_correlacion_etapa_c
experimento_e3 = comparar_fase_espectral_y_retardo_e3
tabla_ajuste_m = tabular_ajuste_modal_nominal
experimento_e4 = evaluar_compatibilidad_modal_nominal_e4
