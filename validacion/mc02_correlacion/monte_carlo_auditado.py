"""Auditoría MC-02 A: Monte Carlo de coherencia para señales sintéticas.

Diferencia crucial respecto del detector original:
- modo_subrogados='antes_filtro': aleatorización de fases sobre las señales
  crudas, seguida por EXACTAMENTE el mismo filtro y desplazamiento empleados
  para el estadístico observado. Para ruido blanco gaussiano independiente,
  esto permite justificar la intercambiabilidad condicional bajo H0.
- modo_subrogados='despues_filtro': control experimental; aleatorización
  de fases sobre señales ya filtradas, seguida por el desplazamiento.

En ambos modos se usa el generador Fourier corregido (DC y Nyquist fijos).
La función original debe conservarse sin alteraciones para comparaciones.
"""

import numpy as np
from scipy.signal import butter, filtfilt
from scipy import stats


BOBINAS = ("MP6", "MP8", "MP1", "MP4")
TARGETS = ("MP1", "MP4", "MP8")
ANGULOS = {"MP6": 0.0, "MP8": 90.0, "MP1": 180.0, "MP4": 270.0}


def generar_subrogado_fase_aleatoria(senal, rng):
    """Preserva |rfft|, DC y Nyquist; aleatoriza las fases interiores."""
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


def desplazar_senal_fft(senal, lag_segundos, dt_segundos):
    """Mismo desplazamiento circular por FFT que el código original.

    irfft requiere Nyquist real. Para desfases fraccionarios puede descartar
    su parte imaginaria, tal como ocurre en la implementación original.
    Lo mantenemos aquí SIN cambiar para aislar el efecto del filtrado.
    """
    n = len(senal)
    espectro = np.fft.rfft(senal)
    frecuencias = np.fft.rfftfreq(n, d=dt_segundos)
    desfase = np.exp(-1j * 2.0 * np.pi * frecuencias * lag_segundos)
    return np.fft.irfft(espectro * desfase, n=n)


def monte_carlo_auditado(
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
):
    """Evalúa coherencia con subrogados Fourier e idéntico procesamiento.

    Parameters
    ----------
    modo_subrogados : {'antes_filtro', 'despues_filtro'}
        'antes_filtro': subrogar ruido crudo -> filtfilt -> desplazamiento.
        'despues_filtro': filtfilt -> subrogar -> desplazamiento.
    alinear_subrogados : bool
        Por compatibilidad con la firma original. En esta versión controla
        el desplazamiento TANTO de las observaciones como de los subrogados,
        evitando una asimetría. Para comparar con MC-02 previo, usar True.
    rng : numpy.random.Generator, opcional
        Reutilizar un generador sin reiniciar dentro del ciclo de subrogados.

    Returns
    -------
    dict
        Mantiene claves originales: corr_reales, correlaciones_nulas,
        p_values, n_iteraciones, frecuencia_modo, lowcut, highcut.
    """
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
        for bobina in BOBINAS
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
        for bobina, angulo in ANGULOS.items()
    }

    # Coeficientes de filtro exactamente como en la implementación original.
    nyq = 0.5 * fs
    b, a = butter(4, [lowcut_D / nyq, highcut_D / nyq], btype="band")

    def filtrar(x):
        return filtfilt(b, a, x)

    def alinear(x, bobina):
        if not alinear_subrogados:
            return x
        return desplazar_senal_fft(x, -mapa_lags[bobina], dt_seg)

    # Observación: ruido crudo -> filtro -> (opcionalmente) desplazamiento.
    senales_filtradas = {bobina: filtrar(senales[bobina]) for bobina in BOBINAS}
    senales_observadas = {
        bobina: alinear(senales_filtradas[bobina], bobina)
        for bobina in BOBINAS
    }
    corr_reales = {
        target: float(stats.pearsonr(senales_observadas["MP6"],
                                     senales_observadas[target]).statistic)
        for target in TARGETS
    }

    def subrogado_evaluado(bobina):
        if modo_subrogados == "antes_filtro":
            subrogado_crudo = generar_subrogado_fase_aleatoria(senales[bobina], rng)
            return alinear(filtrar(subrogado_crudo), bobina)

        # Modo de control: mantener fase aleatoria DESPUÉS del filtro.
        subrogado_filtrado = generar_subrogado_fase_aleatoria(
            senales_filtradas[bobina], rng
        )
        return alinear(subrogado_filtrado, bobina)

    correlaciones_nulas = {
        target: np.empty(N_iteraciones, dtype=float) for target in TARGETS
    }
    for j in range(N_iteraciones):
        # Una sola referencia subrogada para los tres pares en esta iteración.
        surr_ref_eval = subrogado_evaluado("MP6")
        for target in TARGETS:
            surr_target_eval = subrogado_evaluado(target)
            correlaciones_nulas[target][j] = stats.pearsonr(
                surr_ref_eval, surr_target_eval
            ).statistic

    p_values = {
        target: (int(np.count_nonzero(correlaciones_nulas[target] >= corr_reales[target])) + 1)
                / (N_iteraciones + 1)
        for target in TARGETS
    }

    if verbose:
        print(f"Modo: {modo_subrogados}; B={N_iteraciones}; alineadas={alinear_subrogados}")
        for target in TARGETS:
            print(f"MP6–{target}: r_obs={corr_reales[target]:+.5f}, p={p_values[target]:.6f}")

    if graficar:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, target in zip(axes, TARGETS):
            ax.hist(correlaciones_nulas[target], bins=30, alpha=0.7,
                    edgecolor="black", label="Subrogados")
            ax.axvline(corr_reales[target], color="red", ls="--",
                       label=f"r_obs={corr_reales[target]:.3f}\np={p_values[target]:.4f}")
            ax.set(title=f"MP6–{target}", xlabel="Correlación r")
            ax.legend()
        axes[0].set_ylabel("Frecuencia")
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


if __name__ == "__main__":
    # Prueba de funcionamiento: no sustituye a la validación estadística.
    n = 374
    fs = 169799.57
    rng_senales = np.random.default_rng(2026)
    datos = {
        f"d_mp{k}": rng_senales.normal(size=n)
        for k in (1, 4, 6, 8)
    }
    datos["time_recorte"] = np.arange(n) / fs * 1e3  # milisegundos
    datos["fs"] = fs

    for modo in ("despues_filtro", "antes_filtro"):
        resultado = monte_carlo_auditado(
            25000, 23000, 27000, datos,
            N_iteraciones=99,
            alinear_subrogados=True,
            graficar=False,
            verbose=True,
            rng=np.random.default_rng(3000),
            modo_subrogados=modo,
        )
        assert all(0 < p <= 1 for p in resultado["p_values"].values())

    x = rng_senales.normal(size=n)
    xs = generar_subrogado_fase_aleatoria(x, np.random.default_rng(42))
    error = np.max(np.abs(np.abs(np.fft.rfft(x)) - np.abs(np.fft.rfft(xs))))
    print(f"Error de conservación espectral: {error:.3e}")
    assert np.allclose(np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(xs)))
