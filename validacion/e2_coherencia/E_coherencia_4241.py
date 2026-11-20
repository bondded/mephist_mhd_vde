# %% [markdown]
# # MEPhIST-0 | E1–E4: coherencia espectral, significancia, fase y compatibilidad modal
# Requiere numpy, scipy, matplotlib, pandas, h5py (solo para leer NXS).
# Ejecución independiente: python E_coherencia_4241.py
# Prueba sin datos experimentales: python E_coherencia_4241.py --demo
# En Jupyter, pasar diccionario de etapa C mediante `obtener_senales(globals())`.

# %%
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, csd, coherence, get_window, butter, sosfiltfilt
from scipy.stats import binomtest

SHOT = 4241
SHOT_VACIO = 4261
DESFASE_MS = 1.93
T_INICIO_MS, T_FIN_MS = 7.3, 9.5
RUTA_NXS = _REPO_ROOT / 'datos/shots'
SALIDA = _REPO_ROOT / "resultados/validacion/E_coherencia_4241_resultados"
BOBINAS = ("MP1", "MP4", "MP6", "MP8")
TARGETS = ("MP1", "MP4", "MP8")
REF = "MP6"
F0_HZ = 25_000.0
BANDA_HZ = (23_000.0, 27_000.0)
ALPHA_FAMILIAR = 0.05
NPERSEG = 128
NOVERLAP = 64
NPERSEG_FASE_INDEPENDIENTE = 96
B_SURROGADOS = 1999
SEMILLA_E2 = 20261114
# Solo para la prueba de integridad: no es un control instrumental.
EJECUTAR_CONTROL_SINTETICO = True
M_CONTROL = 60
B_CONTROL = 199
# Ángulos NOMINALES según la etapa C, no posiciones geométricas verificadas.
ANGULOS_NOMINALES_DEG = {"MP6": 0., "MP8": 90., "MP1": 180., "MP4": 270.}


def copiar_senales(dic):
    campos = [f"d_{b.lower()}" for b in BOBINAS] + ["time_recorte", "fs"]
    faltantes = [k for k in campos if k not in dic]
    if faltantes:
        raise KeyError(f"Faltan claves de etapa C: {faltantes}")
    datos = {k: np.asarray(dic[k], dtype=float).copy() for k in campos if k != "fs"}
    datos["fs"] = float(dic["fs"])
    return datos


def cargar_nxs(ruta=RUTA_NXS):
    """Recuperación exacta del paso de etapa C: plasma - vacío, después recorte."""
    import h5py
    ruta = Path(ruta)
    p = ruta / f"{SHOT}MD.nxs"
    v = ruta / f"{SHOT_VACIO}MD.nxs"
    if not p.is_file() or not v.is_file():
        raise FileNotFoundError(f"No aparecen ambos archivos {p} y {v}. Cambia RUTA_NXS.")
    datos, t_comun = {}, None
    with h5py.File(p, "r") as f, h5py.File(v, "r") as g:
        for bobina in BOBINAS:
            tp = np.asarray(f["magnetic_probes"][bobina]["time"][:], dtype=float) + DESFASE_MS
            tv = np.asarray(g["magnetic_probes"][bobina]["time"][:], dtype=float) + DESFASE_MS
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
    mask = (t_comun >= T_INICIO_MS) & (t_comun <= T_FIN_MS)
    t = t_comun[mask]
    resultado = {k: v[mask] for k, v in datos.items()}
    resultado["time_recorte"] = t
    resultado["fs"] = 1000.0 / np.median(np.diff(t))
    return resultado


def obtener_senales(contexto=None, ruta=RUTA_NXS):
    """En notebook: priorizar resultado_corregido. Nunca aceptar sinteticas_B."""
    ctx = {} if contexto is None else contexto
    if "resultado_corregido" in ctx and ctx["resultado_corregido"] is not None:
        return copiar_senales(ctx["resultado_corregido"]), "resultado_corregido (etapa C)"
    if (Path(ruta) / f"{SHOT}MD.nxs").is_file():
        return cargar_nxs(ruta), "NXS 4241 - 4261 (etapa C reproducida)"
    if "datos_4241" in ctx and ctx["datos_4241"] is not None:
        return copiar_senales(ctx["datos_4241"]), "datos_4241 (etapa MC-02)"
    if "senales_recortadas" in ctx and ctx["senales_recortadas"] is not None:
        print("ADVERTENCIA: comprueba que senales_recortadas sean datos experimentales, no sintéticos.")
        return copiar_senales(ctx["senales_recortadas"]), "senales_recortadas (origen por confirmar)"
    raise FileNotFoundError("Ejecuta etapa C o coloca NXS 4241/4261 en RUTA_NXS")


def verificar(datos, exigir_ventana=True):
    t = np.asarray(datos["time_recorte"], dtype=float)
    fs = float(datos["fs"])
    if len(t) < 3 * NPERSEG_FASE_INDEPENDIENTE:
        raise ValueError("Menos de tres segmentos independientes para diagnóstico de fase")
    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0) or fs <= 0:
        raise ValueError("Eje temporal o fs inválidos")
    paso = np.diff(t)
    if not np.allclose(paso, 1000/fs, rtol=1e-3, atol=1e-9):
        raise ValueError("Se requiere muestreo uniforme")
    if exigir_ventana and (t[0] < T_INICIO_MS - 1000/fs or t[-1] > T_FIN_MS + 1000/fs):
        raise ValueError("Las señales no corresponden a 7.3-9.5 ms")
    for bobina in BOBINAS:
        x = np.asarray(datos[f"d_{bobina.lower()}"], dtype=float)
        if x.shape != t.shape or not np.all(np.isfinite(x)) or np.std(x) <= 0:
            raise ValueError(f"Señal inválida: {bobina}")
    if BANDA_HZ[1] >= fs/2:
        raise ValueError("Banda superior por encima de Nyquist")
    return fs, len(t)


# %% [markdown]
# ## E1 — Espectros de coherencia (Welch/CSD)
# Se usan las señales corregidas SIN pasabanda. Una única ventana de Welch
# produciría coherencia 1; aquí usamos segmentos promediados de 128 muestras,
# con solapamiento 64. El número de segmentos no equivale a grados de libertad
# independientes y se documenta como limitación.

# %%
def segment_fft(x, nperseg=NPERSEG, noverlap=NOVERLAP):
    x = np.asarray(x, dtype=float)
    paso = nperseg - noverlap
    if paso <= 0 or len(x) < nperseg:
        raise ValueError("Segmentación inválida")
    inicios = np.arange(0, len(x)-nperseg+1, paso)
    segmentos = np.stack([x[s:s+nperseg] for s in inicios])
    segmentos -= segmentos.mean(axis=1, keepdims=True)
    segmentos *= get_window("hann", nperseg, fftbins=True)[None, :]
    return np.fft.rfft(segmentos, axis=1)


def msc_a_partir_fft(z_ref, z_target):
    sxy = np.mean(np.conj(z_ref)*z_target, axis=0)
    sxx = np.mean(np.abs(z_ref)**2, axis=0)
    syy = np.mean(np.abs(z_target)**2, axis=0)
    msc = np.clip(np.abs(sxy)**2 / np.maximum(sxx*syy, np.finfo(float).tiny), 0.0, 1.0)
    return msc, np.angle(sxy)


def experimento_e1(datos, salida=SALIDA):
    fs, n = verificar(datos)
    opts = dict(fs=fs, window="hann", nperseg=NPERSEG, noverlap=NOVERLAP,
                detrend="constant", scaling="density")
    xref = datos["d_mp6"]
    f, sxx = welch(xref, **opts)
    j_f0 = int(np.argmin(np.abs(f - F0_HZ)))
    banda = np.flatnonzero((f >= BANDA_HZ[0]) & (f <= BANDA_HZ[1]))
    if banda.size == 0:
        raise ValueError("No hay bins de Welch en la banda nominal")
    filas, resultados = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, target in zip(axes, TARGETS):
        x = datos[f"d_{target.lower()}"]
        _, syy = welch(x, **opts)
        _, sxy = csd(xref, x, **opts)  # SciPy: conjugado de referencia por objetivo
        _, c2 = coherence(xref, x, fs=fs, window="hann", nperseg=NPERSEG,
                          noverlap=NOVERLAP, detrend="constant")
        manual, _ = msc_a_partir_fft(segment_fft(xref), segment_fft(x))
        if not np.allclose(c2, manual, rtol=1e-9, atol=1e-10):
            raise AssertionError("Incompatibilidad entre MSC Welch y FFT segmentada")
        j_peak = int(banda[np.argmax(c2[banda])])
        fase = np.angle(sxy)
        filas.append({
            "Par": f"MP6-{target}", "n": n, "fs_Hz": fs,
            "nperseg": NPERSEG, "noverlap": NOVERLAP,
            "N_segmentos_solapados": 1 + (n-NPERSEG)//(NPERSEG-NOVERLAP),
            "f_bin_fija_Hz": f[j_f0], "MSC_fija": c2[j_f0],
            "fase_fija_deg": np.rad2deg(fase[j_f0]),
            "f_pico_banda_Hz": f[j_peak], "MSC_pico_banda": c2[j_peak],
            "fase_pico_deg": np.rad2deg(fase[j_peak])
        })
        resultados[target] = {"f": f, "Sxx": sxx, "Syy": syy, "Sxy": sxy,
                              "msc": c2, "fase": fase, "j_pico": j_peak}
        ax.plot(f/1000, c2)
        ax.axvspan(*np.array(BANDA_HZ)/1000, color="gray", alpha=.16)
        ax.axvline(f[j_f0]/1000, linestyle="--", linewidth=1)
        ax.set(xlabel="Frecuencia (kHz)", title=f"MP6–{target}",
               xlim=(0, 60), ylim=(0, 1.05))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Coherencia cuadrática C²(f)")
    fig.suptitle(f"E1 | Coherencia espectral, shot {SHOT} | {NPERSEG}/{NOVERLAP}")
    fig.tight_layout()
    fig.savefig(salida/"E1_coherencia.png", dpi=170)
    plt.close(fig)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida/"E1_coherencia.csv", index=False)
    print("\n=== E1: coherencia espectral ===")
    print(tabla[["Par","MSC_fija","MSC_pico_banda","fase_fija_deg"]].round(4).to_string(index=False))
    return {"tabla": tabla, "pares": resultados, "f": f, "j_f0": j_f0,
            "banda_indices": banda, "fs": fs, "n": n}


# %% [markdown]
# ## E2 — Significancia de la coherencia y corrección de selección
# Modelo nulo CONDICIONAL: cada canal mantiene su espectro completo de módulo,
# pero las fases Fourier globales internas se randomizan independientemente.
# Estadístico T = coherencia Welch. Se calculan pruebas a frecuencia fija 25 kHz
# y, por separado, un máximo de toda la banda 23–27 kHz en los tres pares.
# Ninguno de estos p reutiliza los p del detector temporal de Pearson.

# %%
def subrogado_fases_globales(x, rng):
    x = np.asarray(x, dtype=float)
    X = np.fft.rfft(x)
    Y = X.copy()  # preserva DC con signo y Nyquist real cuando N par
    hasta = len(X)-1 if len(x) % 2 == 0 else len(X)
    fases = rng.uniform(0, 2*np.pi, size=hasta-1)
    Y[1:hasta] = np.abs(X[1:hasta])*np.exp(1j*fases)
    return np.fft.irfft(Y, n=len(x))


def msc_y_fase_conjunta(datos, indices=None):
    zref = segment_fft(datos["d_mp6"])
    filas_msc, filas_fase = [], []
    for target in TARGETS:
        z = segment_fft(datos[f"d_{target.lower()}"])
        msc, fase = msc_a_partir_fft(zref, z)
        filas_msc.append(msc if indices is None else msc[indices])
        filas_fase.append(fase if indices is None else fase[indices])
    return np.stack(filas_msc), np.stack(filas_fase)


def msc_conjunta(datos, indices=None):
    return msc_y_fase_conjunta(datos, indices)[0]


def permutaciones_espectrales(datos, b, rng, indices):
    surr_msc = np.empty((b, len(TARGETS), len(indices)), dtype=float)
    surr_fase = np.empty_like(surr_msc)
    for j in range(b):
        datos_surr = {
            f"d_{nombre.lower()}": subrogado_fases_globales(
                datos[f"d_{nombre.lower()}"], rng)
            for nombre in BOBINAS
        }
        surr_msc[j], surr_fase[j] = msc_y_fase_conjunta(datos_surr, indices)
    return surr_msc, surr_fase


def experimento_e2(datos, e1, salida=SALIDA, b=B_SURROGADOS, seed=SEMILLA_E2):
    indices = e1["banda_indices"]
    freqs = e1["f"][indices]
    j_local_f0 = int(np.argmin(np.abs(freqs-F0_HZ)))
    obs = msc_conjunta(datos, indices)
    rng = np.random.default_rng(seed)
    nula, fase_nula = permutaciones_espectrales(datos, b, rng, indices)
    max_fijo = nula[:, :, j_local_f0].max(axis=1)
    max_total = nula.max(axis=(1, 2))
    filas = []
    for i, target in enumerate(TARGETS):
        obs_fijo = float(obs[i, j_local_f0])
        j_peak = int(obs[i].argmax())
        obs_best = float(obs[i, j_peak])
        p_local = (1+np.count_nonzero(nula[:, i, j_local_f0]>=obs_fijo))/(b+1)
        p_corr_fija = (1+np.count_nonzero(max_fijo>=obs_fijo))/(b+1)
        p_corr_banda = (1+np.count_nonzero(max_total>=obs_best))/(b+1)
        filas.append({
            "Par": f"MP6-{target}", "f_fija_Hz": freqs[j_local_f0],
            "MSC_fija": obs_fijo, "p_local_fijo": p_local,
            "p_FWER_fijo_3pares": p_corr_fija,
            "rechaza_FWER_fijo": bool(p_corr_fija < ALPHA_FAMILIAR),
            "f_max_banda_Hz": freqs[j_peak], "MSC_max_banda": obs_best,
            "p_FWER_3pares_x_banda": p_corr_banda,
            "rechaza_FWER_banda": bool(p_corr_banda < ALPHA_FAMILIAR),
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
               label=f"Máximo observado, p={p_omnibus:.4f}")
    ax.set(xlabel="Máxima coherencia entre pares y frecuencias",
           ylabel="Número de subrogados",
           title="E2 | Nulo de fases Fourier independientes")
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


def control_sintetico_e2(datos, e1, salida=SALIDA, m=M_CONTROL,
                         b=B_CONTROL, seed=4935):
    """Chequeo limitado del error familiar bajo fases globales independientes.

    Advertencia: simula el MISMO nulo usado por E2; no sustituye un control
    instrumental ni demuestra calibración frente a procesos no estacionarios.
    """
    rng = np.random.default_rng(seed)
    ind = e1["banda_indices"]
    j_fijo = int(np.argmin(np.abs(e1["f"][ind]-F0_HZ)))
    rech_fijo, rech_banda = [], []
    for _ in range(m):
        independiente = {
            f"d_{nombre.lower()}": subrogado_fases_globales(
                datos[f"d_{nombre.lower()}"], rng)
            for nombre in BOBINAS
        }
        observado = msc_conjunta(independiente, ind)
        sur, _ = permutaciones_espectrales(independiente, b, rng, ind)
        T0_fijo = observado[:, j_fijo].max()
        T0_banda = observado.max()
        p_fijo = (1+np.count_nonzero(sur[:, :, j_fijo].max(axis=1)>=T0_fijo))/(b+1)
        p_banda = (1+np.count_nonzero(sur.max(axis=(1,2))>=T0_banda))/(b+1)
        rech_fijo.append(p_fijo < ALPHA_FAMILIAR)
        rech_banda.append(p_banda < ALPHA_FAMILIAR)
    k0 = int(sum(rech_fijo)); k1 = int(sum(rech_banda))
    out = pd.DataFrame([{"Estadistico": "Máximo 3 pares, f fija", "M": m,
                         "B": b, "K": k0, "Tasa": k0/m},
                        {"Estadistico": "Máximo 3 pares x banda", "M": m,
                         "B": b, "K": k1, "Tasa": k1/m}])
    out.to_csv(salida/"E2_control_sintetico.csv", index=False)
    print("\n=== E2 | Control sintético limitado (no certifica el nivel) ===")
    print(out.to_string(index=False))
    return out


# %% [markdown]
# ## E3 — Fase cruzada y correlograma
# La fase reportada es arg(S_MP6,MPi) = fase_i - fase_MP6 (convención SciPy).
# La dispersión circular se calcula sobre 3 segmentos NO SOLAPADOS de 96
# muestras. Es descriptiva, NO un IC del 95 % ni un número exacto de DOF.

# %%
def envolver(rad):
    return np.angle(np.exp(1j*np.asarray(rad)))


def fase_y_dispersion_segmentos(xref, xtgt, fs, f0=F0_HZ,
                                nperseg=NPERSEG_FASE_INDEPENDIENTE):
    Zref = segment_fft(xref, nperseg=nperseg, noverlap=0)
    Ztgt = segment_fft(xtgt, nperseg=nperseg, noverlap=0)
    frecs = np.fft.rfftfreq(nperseg, 1/fs)
    j = int(np.argmin(np.abs(frecs-f0)))
    valores = np.conj(Zref[:, j])*Ztgt[:, j]
    fases = np.angle(valores)
    R = float(np.abs(np.mean(np.exp(1j*fases))))
    std_rad = np.sqrt(max(0.0, -2*np.log(max(R, 1e-12))))
    return fases, std_rad, R, frecs[j]


def lag_etapa_c(xref_filtrada, x_filtrada, fs, max_lag=20):
    """Convención etapa C: para L>0 comparar ref[L:] con objetivo[:-L]."""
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


def experimento_e3(datos, e1, salida=SALIDA):
    fs = e1["fs"]
    sos = butter(4, BANDA_HZ, btype="bandpass", fs=fs, output="sos")
    xref = datos["d_mp6"]
    ref_f = sosfiltfilt(sos, xref)
    j = e1["j_f0"]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, target in zip(axes, TARGETS):
        x = datos[f"d_{target.lower()}"]
        estimado = e1["pares"][target]
        phi_cross = float(estimado["fase"][j])
        fases_seg, disp, R, f_nosolape = fase_y_dispersion_segmentos(xref, x, fs)
        lag, corr, lags, corrs = lag_etapa_c(ref_f, sosfiltfilt(sos, x), fs)
        # Etapa C: xref[L:] vs target[:-L], de modo que phi_target-ref=+2π f L/fs.
        phi_lag = float(envolver(2*np.pi*F0_HZ*lag/fs))
        delta = float(envolver(phi_cross - phi_lag))
        rows.append({
            "Par": f"MP6-{target}", "f_CSD_Hz": e1["f"][j],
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
        ax.axvspan(*np.array(BANDA_HZ)/1000, color="gray", alpha=.2)
        ax.plot(e1["f"][j]/1000, np.rad2deg(phi_cross), "o", label="Bin 25 kHz")
        ax.set(xlabel="Frecuencia (kHz)", title=f"MP6–{target}",
               xlim=(15, 35), ylim=(-190, 190))
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_ylabel("arg Sxy (grados)")
    fig.suptitle("E3 | Fase cruzada: referencia MP6")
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
        target: float(e1["pares"][target]["fase"][j]) for target in TARGETS}}


# %% [markdown]
# ## E4 — Compatibilidad angular y alias espacial
# Los 0°,90°,180°,270° proceden de la tabla angular NOMINAL de etapa C;
# no son coordenadas R/Z certificadas ni ángulos magnéticos. Para equiespaciado
# ideal, m y m+4k son exactamente indistinguibles: NO identificar m=5 único.
# Se ajusta phi_i - phi_MP6 ≡ -m(theta_i-theta_MP6) (mod 2π).

# %%
def tabla_ajuste_m(fases, pesos, angulos=ANGULOS_NOMINALES_DEG, m_min=-8, m_max=8):
    theta0 = np.deg2rad(angulos[REF])
    theta = np.deg2rad(np.array([angulos[k] for k in TARGETS]))-theta0
    y = np.array([fases[k] for k in TARGETS])
    w = np.array([pesos[k] for k in TARGETS])
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Pesos de coherencia inválidos")
    rows = []
    for m in range(m_min, m_max+1):
        pred = envolver(-m*theta)
        residuos = envolver(y-pred)
        rms = np.rad2deg(np.sqrt(np.sum(w*residuos**2)/w.sum()))
        rows.append({"m_candidato": m, "clase_mod4": m%4,
                     "RMS_residuo_circular_deg": rms,
                     "max_residuo_abs_deg": np.rad2deg(np.max(np.abs(residuos)))})
    return pd.DataFrame(rows)


def experimento_e4(e1, e2, e3, salida=SALIDA,
                   angulos=ANGULOS_NOMINALES_DEG, n_sim=500,
                   sigma_ilustrativo_deg=20., seed=20261115):
    pesos = {k: max(float(e1["pares"][k]["msc"][e1["j_f0"]]), 1e-6)
             for k in TARGETS}
    ajustes = tabla_ajuste_m(e3["fase_rad"], pesos, angulos=angulos)
    ajustes.to_csv(salida/"E4_ajuste_m_nominal.csv", index=False)
    mejor = ajustes.loc[ajustes["RMS_residuo_circular_deg"].idxmin()]
    # Prueba DESCRIPTIVA CONDICIONAL del patrón angular a f fija. En cada
    # subrogado volvemos a escoger la mejor de las cuatro clases mod 4;
    # esto corrige la selección de la clase espacial.
    j_fijo = e2["j_local_f0"]
    fases_null = e2["fase_nula"][:, :, j_fijo]
    msc_null = e2["nula"][:, :, j_fijo]
    theta = np.deg2rad(np.array([angulos[k]-angulos[REF] for k in TARGETS]))
    candidatos = np.arange(4)
    prediccion = -candidatos[:, None]*theta[None, :]
    resid = envolver(fases_null[:, None, :] - prediccion[None, :, :])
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
    th = np.deg2rad(np.array([angulos[k]-angulos[REF] for k in TARGETS]))
    predicted = np.stack([envolver(-m*th) for m in modos])
    alias = np.zeros((len(modos), len(modos)), dtype=int)
    for i in range(len(modos)):
        for j in range(len(modos)):
            alias[i,j] = int(np.max(np.abs(envolver(predicted[i]-predicted[j]))) < 1e-10)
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
            fases_sim = {k: float(envolver(-clase_real*np.deg2rad(
                angulos[k]-angulos[REF]) + perturbaciones[j+1]-ref_error))
                for j,k in enumerate(TARGETS)}
            t = tabla_ajuste_m(fases_sim, pesos, angulos, m_min=0, m_max=3)
            elegido = int(t.loc[t["RMS_residuo_circular_deg"].idxmin(), "clase_mod4"])
            matriz[clase_real, elegido] += 1
    df_conf = pd.DataFrame(matriz, index=[f"m≡{k} real" for k in range(4)],
                           columns=[f"m≡{k} estimado" for k in range(4)])
    df_conf.to_csv(salida/"E4_confusion_ilustrativa_clases.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    clases = ajustes[ajustes["m_candidato"].isin(range(4))]
    axes[0].bar(clases["m_candidato"].astype(str), clases["RMS_residuo_circular_deg"])
    axes[0].set(xlabel="Clase modal m mod 4", ylabel="RMS circular (grados)",
                title="Ajuste espacial nominal")
    img = axes[1].imshow(matriz, aspect="equal")
    axes[1].set(xticks=range(4), yticks=range(4),
                xlabel="Clase estimada", ylabel="Clase inyectada",
                title=f"Confusión idealizada (ruido {sigma_ilustrativo_deg:.0f}°)")
    fig.colorbar(img, ax=axes[1], label="Número de simulaciones")
    axes[2].hist(rms_surr, bins=35)
    axes[2].axvline(rms_obs, color="darkred", linestyle="--", linewidth=2,
                    label=f"Observado p={p_clase:.4f}")
    axes[2].set(xlabel="RMS mínimo de 4 clases (grados)",
                ylabel="Cantidad de subrogados",
                title="Prueba angular, f fija")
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


# %% [markdown]
# ## Ejecución integrada y documentación automática
# La documentación METODOLOGIA_E1_E4_4241.md contiene el protocolo previo.
# RESUMEN_E1_E4_4241.md se genera solamente al ejecutar sobre las señales.
# Los resultados experimentales no pueden calcularse sin los NXS o la etapa C.

# %%
def generar_resumen(salida, origen, datos, e1, e2, e3, e4, control):
    sf = e1["tabla"].set_index("Par")
    sp = e2["tabla"].set_index("Par")
    e3t = e3["tabla"].set_index("Par")
    lines = [
        "# Resultados E1–E4 | shot 4241",
        "", f"**Origen de datos:** {origen}.",
        f"**Muestras:** {e1['n']}; **fs:** {e1['fs']:.5f} Hz; "
        f"**ventana:** {T_INICIO_MS}–{T_FIN_MS} ms.",
        f"**Welch:** Hann, nperseg={NPERSEG}, noverlap={NOVERLAP}; "
        f"{int(sf.iloc[0]['N_segmentos_solapados'])} segmentos solapados.",
        f"**Nulo E2:** {len(e2['nula'])} subrogados de fases Fourier "
        "globales independientes por bobina; DC y Nyquist preservados.",
        "", "## Tabla integrada", "",
        "| Par | Coherencia a f fija | p FWER 3 pares f fija | "
        "p FWER 3 pares × banda | Fase CSD | Diferencia fase CSD–lag |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tar in TARGETS:
        par = f"MP6-{tar}"
        x,y,z = sf.loc[par], sp.loc[par], e3t.loc[par]
        lines.append(f"| {par} | {x['MSC_fija']:.4f} | {y['p_FWER_fijo_3pares']:.5f} | "
                     f"{y['p_FWER_3pares_x_banda']:.5f} | "
                     f"{z['fase_CSD_deg']:.2f}° | {z['diferencia_CSD_lag_deg']:.2f}° |")
    lines += ["", f"**E2 prueba ómnibus ajustada:** p={e2['p_omnibus']:.5f}.",
              "", f"**E4 mejor familia nominal:** m ≡ {e4['mejor_clase']} (mod 4), "
        f"p condicional del mejor ajuste entre 4 clases = {e4['p_patron_nominal']:.5f}.",
              "No es una identificación del modo poloidal real: falta verificar "
              "geometría/polaridades y cuantificar incertidumbre angular.", "",
              "## Límites", "",
              "- El número de segmentos es pequeño; los segmentos solapados no "
              "son muestras independientes.",
              "- El nulo de Fourier es condicional a estacionariedad y modelo "
              "de fases independientes; no excluye fuentes instrumentales comunes.",
              "- La fase derivada del correlograma tiene ambigüedad de período; "
              "la dispersión por 3 segmentos no es un IC al 95 %.",
              "- El alineamiento espacial usa ángulos nominales equiespaciados; "
              "m y m+4k son indistinguibles idealmente.",
              "- Los valores p de MSC NO son los valores p de Pearson de MC-02.",
              "- La sustracción 4241−4261 presupone compatibilidad de los disparos, "
              "no garantizada por coincidencia de ejes temporales.",
              "", "## Control sintético (si se ejecutó)", ""]
    if control is None:
        lines.append("No ejecutado.")
    else:
        lines.append(control.to_markdown(index=False))
    lines += ["", "## Archivos", "", "E1_coherencia.csv, E2_significancia.csv, "
              "E3_fase_y_lag.csv, E4_ajuste_m_nominal.csv, figuras PNG y "
              "E4_matriz_alias_exacto_nominal.csv."]
    (salida/"RESUMEN_E1_E4_4241.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def ejecutar_todo(datos, origen="NXS corregidos", salida=SALIDA,
                  b=B_SURROGADOS, ejecutar_control=EJECUTAR_CONTROL_SINTETICO):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    fs,n = verificar(datos)
    print(f"Fuente: {origen}. N={n}, fs={fs:.3f} Hz.")
    e1 = experimento_e1(datos, salida)
    e2 = experimento_e2(datos, e1, salida, b=b)
    control = control_sintetico_e2(datos, e1, salida) if ejecutar_control else None
    e3 = experimento_e3(datos, e1, salida)
    e4 = experimento_e4(e1, e2, e3, salida)
    metadata = {"shot": SHOT, "shot_vacio": SHOT_VACIO,
                "origen": origen, "f0_Hz": F0_HZ, "banda_Hz": BANDA_HZ,
                "ventana_ms": (T_INICIO_MS,T_FIN_MS), "fs_Hz": fs,
                "n": n, "nperseg": NPERSEG, "noverlap": NOVERLAP,
                "nperseg_fase_no_solapada": NPERSEG_FASE_INDEPENDIENTE,
                "B_subrogados": b, "seed_e2": SEMILLA_E2,
                "alpha_familiar": ALPHA_FAMILIAR,
                "geometria": "angulos NOMINALES ideales MP6 0°, MP8 90°, MP1 180°, MP4 270°",
                "mscs": "sin prefiltrado", "nulo": "fases globales Fourier independientes"}
    (salida/"metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    generar_resumen(salida, origen, datos, e1, e2, e3, e4, control)
    print(f"\nArchivos guardados en {salida.resolve()}")
    return {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "control": control}


def datos_demo(seed=42, coherent=True):
    """Datos sintéticos SOLO para comprobar ejecución; NO son datos experimentales."""
    rng = np.random.default_rng(seed)
    n = 374
    fs = 169_800.
    t = np.arange(n)/fs
    f = F0_HZ
    dic = {}
    for bobina in BOBINAS:
        theta = np.deg2rad(ANGULOS_NOMINALES_DEG[bobina])
        sig = rng.normal(size=n)
        if coherent:
            sig = sig + 1.5*np.cos(2*np.pi*f*t - theta + .2)
        dic[f"d_{bobina.lower()}"] = sig
    dic["time_recorte"] = 7.3 + t*1000
    dic["fs"] = fs
    return dic


if __name__ == "__main__":
    if "--demo" in sys.argv:
        print("DEMOSTRACIÓN CON DATOS SINTÉTICOS: resultados NO experimentales")
        ejecutar_todo(datos_demo(), origen="DEMO sintética", salida=_REPO_ROOT / "resultados/validacion/_E_demo",
                      b=99, ejecutar_control=False)
    else:
        datos = cargar_nxs(RUTA_NXS)
        ejecutar_todo(datos, origen="4241MD.nxs - 4261MD.nxs")
