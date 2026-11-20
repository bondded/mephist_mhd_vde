# %%
"""MEPhIST-0 F1: control instrumental original / vacío / corregido.

Reutiliza exactamente los experimentos E1, E2, E3 definidos en
E_coherencia_4241.py (Welch 128/64, CSD, fases Fourier independientes).

Ejecución:
    python F1_control_instrumental_4241.py
    python F1_control_instrumental_4241.py --demo --b 99
    python F1_control_instrumental_4241.py --ruta ./datos/shots --b 1999

No se incluyen archivos NXS; colocar 4241MD.nxs y 4261MD.nxs en --ruta.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch

try:
    from . import E_coherencia_4241 as E
except ImportError:
    import E_coherencia_4241 as E

CONDICIONES = ("original_4241", "vacio_4261", "corregida_4241_menos_4261")
COLORES = ("tab:blue", "tab:orange", "tab:green")
ETIQUETAS = ("4241 original", "4261 vacío", "4241 − 4261")
SEMILLAS = {"original_4241": 14001, "vacio_4261": 14002,
            "corregida_4241_menos_4261": 14003}


def _comprobar_ejes(tplasma, tvacio, nombre, factor_tolerancia=0.25):
    if len(tplasma) != len(tvacio) or len(tplasma) < 5:
        raise ValueError(f"{nombre}: longitudes distintas o insuficientes")
    dtp = float(np.median(np.diff(tplasma)))
    dtv = float(np.median(np.diff(tvacio)))
    if dtp <= 0 or dtv <= 0 or not np.all(np.isfinite(tplasma)):
        raise ValueError(f"{nombre}: eje temporal inválido")
    if not np.allclose(np.diff(tplasma), dtp, rtol=1e-3, atol=1e-9):
        raise ValueError(f"{nombre}: muestreo experimental irregular")
    if not np.allclose(np.diff(tvacio), dtv, rtol=1e-3, atol=1e-9):
        raise ValueError(f"{nombre}: muestreo de vacío irregular")
    max_diferencia = float(np.max(np.abs(tplasma-tvacio)))
    if max_diferencia > factor_tolerancia * dtp:
        raise ValueError(f"{nombre}: plasma y vacío desalineados en tiempo "
                         f"(máx. {max_diferencia:.6g} ms)")
    return dtp, max_diferencia


def construir_tres_desde_nxs(ruta=E.RUTA_NXS):
    """Retorna los TRES conjuntos sin prefiltrado en una malla común.

    Reproduce +1,93 ms y recorte [7,3, 9,5] ms de la etapa C original.
    La comparación temporal es obligatoria; NO interpola ni reajusta datos.
    """
    import h5py
    ruta = Path(ruta)
    p = ruta / f"{E.SHOT}MD.nxs"
    v = ruta / f"{E.SHOT_VACIO}MD.nxs"
    if not p.is_file() or not v.is_file():
        raise FileNotFoundError(f"Se requieren estos archivos locales: {p} y {v}")
    originales, vacios = {}, {}
    t_comun = None
    max_desfase_ms = 0.0
    with h5py.File(p, "r") as fp, h5py.File(v, "r") as fv:
        for b in E.BOBINAS:
            grupo_p = fp["magnetic_probes"][b]
            grupo_v = fv["magnetic_probes"][b]
            tp = np.asarray(grupo_p["time"][:], dtype=float) + E.DESFASE_MS
            tv = np.asarray(grupo_v["time"][:], dtype=float) + E.DESFASE_MS
            xp = np.asarray(grupo_p["data"][:], dtype=float)
            xv = np.asarray(grupo_v["data"][:], dtype=float)
            if not (len(tp) == len(tv) == len(xp) == len(xv)):
                raise ValueError(f"{b}: longitudes incompatibles")
            dt, delta = _comprobar_ejes(tp, tv, b)
            max_desfase_ms = max(max_desfase_ms, delta)
            if t_comun is None:
                t_comun = tp
            elif not np.allclose(tp, t_comun, rtol=0, atol=dt/4):
                raise ValueError(f"{b}: muestras no alineadas entre bobinas")
            if not (np.isfinite(xp).all() and np.isfinite(xv).all()):
                raise ValueError(f"{b}: muestras no finitas")
            originales[b] = xp
            vacios[b] = xv
    mask = (t_comun >= E.T_INICIO_MS) & (t_comun <= E.T_FIN_MS)
    t = t_comun[mask]
    if len(t) < E.NPERSEG:
        raise ValueError("Recorte experimental con pocas muestras")
    fs = float(1000. / np.median(np.diff(t)))
    datos = {}
    for condicion, fuente in ((CONDICIONES[0], originales), (CONDICIONES[1], vacios)):
        d = {f"d_{b.lower()}": fuente[b][mask].copy() for b in E.BOBINAS}
        d["time_recorte"], d["fs"] = t.copy(), fs
        E.verificar(d)
        datos[condicion] = d
    plasma, vac = datos[CONDICIONES[0]], datos[CONDICIONES[1]]
    corregido = {f"d_{b.lower()}": plasma[f"d_{b.lower()}"] - vac[f"d_{b.lower()}"]
                 for b in E.BOBINAS}
    corregido["time_recorte"], corregido["fs"] = t.copy(), fs
    E.verificar(corregido)
    datos[CONDICIONES[2]] = corregido
    meta = {"fuente": "NXS originales", "ruta_shot": str(p), "ruta_vacio": str(v),
            "max_desfase_plasma_vacio_ms": max_desfase_ms,
            "n": len(t), "fs_Hz": fs, "ventana_ms": [E.T_INICIO_MS, E.T_FIN_MS],
            "desfase_aplicado_ms": E.DESFASE_MS}
    return datos, meta


def construir_tres_desde_diccionarios(senales_originales, senales_vacio):
    """Alternativa Jupyter: diccionarios etapa C {'mp1':(tiempo_ms,x),...}.

    Es necesario tener AMBOS diccionarios. resultado_corregido por sí solo
    no permite reconstruir original y vacío.
    """
    fuentes = {}
    tiempos = None
    for nombre, src in ((CONDICIONES[0], senales_originales),
                        (CONDICIONES[1], senales_vacio)):
        d = {}
        for b in E.BOBINAS:
            clave = b.lower()
            if clave not in src:
                raise KeyError(f"Falta {clave} en {nombre}")
            t, x = src[clave]
            t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
            if tiempos is None:
                tiempos = t.copy()
            else:
                _comprobar_ejes(tiempos, t, f"{nombre}:{b}")
            mask = (t >= E.T_INICIO_MS) & (t <= E.T_FIN_MS)
            if not np.array_equal(mask, (tiempos >= E.T_INICIO_MS)&(tiempos <= E.T_FIN_MS)):
                raise ValueError("Máscaras temporales no coinciden")
            d[f"d_{clave}"] = x[mask].copy()
        d["time_recorte"] = tiempos[(tiempos >= E.T_INICIO_MS)&(tiempos <= E.T_FIN_MS)].copy()
        d["fs"] = float(1000/np.median(np.diff(d["time_recorte"])))
        E.verificar(d)
        fuentes[nombre] = d
    corr = {f"d_{b.lower()}": fuentes[CONDICIONES[0]][f"d_{b.lower()}"] -
            fuentes[CONDICIONES[1]][f"d_{b.lower()}"] for b in E.BOBINAS}
    corr["time_recorte"] = fuentes[CONDICIONES[0]]["time_recorte"].copy()
    corr["fs"] = fuentes[CONDICIONES[0]]["fs"]
    E.verificar(corr)
    fuentes[CONDICIONES[2]] = corr
    return fuentes, {"fuente": "diccionarios etapa C", "n": len(corr["time_recorte"]),
                     "fs_Hz": corr["fs"], "ventana_ms": [E.T_INICIO_MS, E.T_FIN_MS]}


def comprobar_con_resultado_corregido(datos, resultado_corregido):
    """Verifica que F1 reproduce la sustracción E con datos existentes."""
    if resultado_corregido is None:
        return None
    real = datos[CONDICIONES[2]]
    referencia = E.copiar_senales(resultado_corregido)
    errores = {}
    if len(real["time_recorte"]) != len(referencia["time_recorte"]):
        raise ValueError("Etapa C existente: número de muestras distinto")
    if not np.allclose(real["time_recorte"], referencia["time_recorte"], rtol=0, atol=1e-8):
        raise ValueError("Etapa C existente: tiempos distintos")
    for b in E.BOBINAS:
        clave = f"d_{b.lower()}"
        delta = float(np.max(np.abs(real[clave] - referencia[clave])))
        escala = float(max(np.std(referencia[clave]), 1e-15))
        if delta/escala > 1e-7:
            raise ValueError(f"{b}: sustracción distinta de etapa C (error/STD={delta/escala:.2g})")
        errores[b] = delta
    return errores


def potencias_por_bobina(datos, salida):
    filas = []
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True)
    for ax, b in zip(axes.flat, E.BOBINAS):
        for condicion, color, etiqueta in zip(CONDICIONES, COLORES, ETIQUETAS):
            d = datos[condicion]
            x = np.asarray(d[f"d_{b.lower()}"], dtype=float)
            f, psd = welch(x, fs=d["fs"], window="hann", nperseg=E.NPERSEG,
                           noverlap=E.NOVERLAP, detrend="constant", scaling="density")
            ind = (f >= E.BANDA_HZ[0])&(f <= E.BANDA_HZ[1])
            if int(ind.sum()) < 2:
                raise ValueError("No hay suficientes bins en 23–27 kHz")
            pot = float(np.trapezoid(psd[ind], f[ind]))
            filas.append({"Condicion": condicion, "Bobina": b, "STD_total": np.std(x),
                          "Potencia_23_27": pot, "PSD_fija": float(psd[np.argmin(abs(f-E.F0_HZ))])})
            ax.semilogy(f/1000, psd, color=color, label=etiqueta)
        ax.set(title=b, xlabel="Frecuencia (kHz)", ylabel="PSD (u²/Hz)", xlim=(0,60))
        ax.axvspan(23, 27, color="grey", alpha=.13)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=9)
    fig.suptitle("F1 | Densidad espectral: original, vacío y corregida")
    fig.tight_layout()
    fig.savefig(salida/"F1_PSD_tres_condiciones.png", dpi=175)
    plt.close(fig)
    df = pd.DataFrame(filas)
    df.to_csv(salida/"F1_PSD_potencia.csv", index=False)
    return df


def graficar_coherencias(e1s, salida):
    fig, axes = plt.subplots(1, 3, figsize=(15,4.6), sharey=True)
    for ax, b in zip(axes, E.TARGETS):
        for cond, color, etiqueta in zip(CONDICIONES, COLORES, ETIQUETAS):
            p = e1s[cond]["pares"][b]
            ax.plot(p["f"]/1000, p["msc"], color=color, label=etiqueta)
        ax.axvspan(23, 27, color="grey", alpha=.13)
        ax.axvline(e1s[CONDICIONES[0]]["f"][e1s[CONDICIONES[0]]["j_f0"]]/1000,
                   lw=1, ls='--', color='black')
        ax.set(title=f"MP6–{b}", xlabel="Frecuencia (kHz)", xlim=(15, 35), ylim=(0,1.05))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Coherencia cuadrática (MSC)")
    axes[0].legend(fontsize=8)
    fig.suptitle("F1 | Coherencia: comparación directa de condiciones")
    fig.tight_layout()
    fig.savefig(salida/"F1_MSC_comparacion.png", dpi=175)
    plt.close(fig)


def graficar_fases(e1s, salida):
    fig, axes = plt.subplots(1, 3, figsize=(15,4.6), sharey=True)
    for ax, b in zip(axes, E.TARGETS):
        for cond, color, etiqueta in zip(CONDICIONES, COLORES, ETIQUETAS):
            p = e1s[cond]["pares"][b]
            ax.plot(p["f"]/1000, np.rad2deg(p["fase"]), color=color, label=etiqueta,
                    marker='.', markersize=3)
        ax.axvspan(23,27,color='grey',alpha=.13)
        ax.set(title=f"MP6–{b}", xlabel="Frecuencia (kHz)", xlim=(15, 35), ylim=(-190,190))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Fase CSD (grados)")
    axes[0].legend(fontsize=8)
    fig.suptitle("F1 | Fase espectral entre condiciones")
    fig.tight_layout()
    fig.savefig(salida/"F1_fases_comparacion.png", dpi=175)
    plt.close(fig)


def compilar_tablas(e1s, e2s, e3s, psds, salida):
    filas = []
    for condicion in CONDICIONES:
        t1 = e1s[condicion]["tabla"].set_index("Par")
        t2 = e2s[condicion]["tabla"].set_index("Par")
        t3 = e3s[condicion]["tabla"].set_index("Par")
        for tar in E.TARGETS:
            par = f"MP6-{tar}"
            a, b, c = t1.loc[par], t2.loc[par], t3.loc[par]
            filas.append({"Condicion": condicion, "Par": par, "MSC_fija": a["MSC_fija"],
                          "p_local_fija": b["p_local_fijo"],
                          "p_FWER_3pares_fija": b["p_FWER_fijo_3pares"],
                          "p_FWER_3pares_x_banda": b["p_FWER_3pares_x_banda"],
                          "Fase_CSD_deg": c["fase_CSD_deg"],
                          "Dispersion_circular_descriptiva_deg": c["dispersion_circular_deg_descriptiva"],
                          "r_max_lag": c["r_max_lag"], "Lag_us": c["lag_max_us"]})
    resumen = pd.DataFrame(filas)
    resumen.to_csv(salida/"F1_resumen_tres_condiciones.csv", index=False)
    s = resumen.set_index(["Condicion", "Par"])
    result = []
    for tar in E.TARGETS:
        par=f"MP6-{tar}"
        x=s.loc[(CONDICIONES[0],par)];v=s.loc[(CONDICIONES[1],par)];c=s.loc[(CONDICIONES[2],par)]
        phase_delta_vac = float(np.rad2deg(E.envolver(
            np.deg2rad(c["Fase_CSD_deg"]-v["Fase_CSD_deg"]))))
        result.append({"Par": par, "MSC_original": x["MSC_fija"], "MSC_vacio": v["MSC_fija"],
                       "MSC_corregida": c["MSC_fija"],
                       "Delta_MSC_corr_menos_vacio": c["MSC_fija"]-v["MSC_fija"],
                       "p_banda_original": x["p_FWER_3pares_x_banda"],
                       "p_banda_vacio": v["p_FWER_3pares_x_banda"],
                       "p_banda_corregida": c["p_FWER_3pares_x_banda"],
                       "Fase_original_deg":x["Fase_CSD_deg"],
                       "Fase_vacio_deg":v["Fase_CSD_deg"],
                       "Fase_corregida_deg":c["Fase_CSD_deg"],
                       "Delta_fase_corr_vacio_deg_descriptiva":phase_delta_vac})
    contraste=pd.DataFrame(result)
    contraste.to_csv(salida/"F1_contraste_por_par.csv", index=False)
    pot=psds.pivot(index="Bobina",columns="Condicion",values="Potencia_23_27")
    tabla_potencia=pd.DataFrame({"Bobina":pot.index,
        "Potencia_original": pot[CONDICIONES[0]].values,
        "Potencia_vacio": pot[CONDICIONES[1]].values,
        "Potencia_corregida":pot[CONDICIONES[2]].values,
        "Ratio_corr_vacio":np.where(pot[CONDICIONES[1]].values>0,
                pot[CONDICIONES[2]].values / pot[CONDICIONES[1]].values,np.nan)})
    tabla_potencia.to_csv(salida/"F1_potencia_comparativa.csv",index=False)
    return resumen,contraste,tabla_potencia


def _markdown_table(df, columnas=None, fmt='.4f'):
    d=df.copy() if columnas is None else df[columnas].copy()
    for c in d.select_dtypes(include='number').columns:
        d[c]=d[c].map(lambda x: f"{x:{fmt}}" if np.isfinite(x) else '—')
    return d.to_markdown(index=False)


def documentar(salida, meta, e2s, resumen, contraste, potencia, b):
    lines=[
        "# F1 — Control instrumental, disparos 4241 y 4261",
        "", "## Objetivo",
        "Comparar **4241 original**, **4261 sin plasma** y **4241−4261** a partir de "
        "los mismos canales, ventana y estimadores E1–E3. Esto es un control "
        "descriptivo y de significancia condicional, no una demostración causal.",
        "", "## Procedimiento reproducible",
        f"- NXS: `{meta.get('ruta_shot','diccionario')}` y `{meta.get('ruta_vacio','diccionario')}`.",
        f"- Fuente: {meta['fuente']}; n={meta['n']}, fs={meta['fs_Hz']:.4f} Hz.",
        f"- Desfase temporal fijo aplicado a ambos disparos: +{E.DESFASE_MS} ms.",
        f"- Ventana: {E.T_INICIO_MS}–{E.T_FIN_MS} ms; canales MP1,MP4,MP6,MP8; referencia MP6.",
        f"- Welch/CSD sin pasabanda: Hann {E.NPERSEG}/{E.NOVERLAP}; bin fijo más cercano a {E.F0_HZ/1000:.1f} kHz.",
        f"- Integración PSD y máximo MSC en {E.BANDA_HZ[0]/1000:.0f}–{E.BANDA_HZ[1]/1000:.0f} kHz.",
        f"- E2: B={b} subrogados de fase global independientes por canal, con corrección "
        "del máximo sobre los tres pares y bins de la banda, por cada condición.",
        "- E3: fase CSD; dispersión de 3 segmentos no solapados y lag temporal, solo descriptivos.",
        "- No se ejecuta E4 ni se vuelve a estimar una clase modal; se mantienen las posiciones ya establecidas.",
        "", "## Potencia espectral de banda por bobina", "",
        _markdown_table(potencia), "", "## Coherencia y significancia por condición", "",
        _markdown_table(resumen,["Condicion","Par","MSC_fija","p_FWER_3pares_x_banda","Fase_CSD_deg"]),
        "", "## Contrastes descriptivos", "", _markdown_table(contraste,["Par","MSC_original","MSC_vacio","MSC_corregida","Delta_MSC_corr_menos_vacio","p_banda_vacio","p_banda_corregida"]),
        "", "## Pruebas ómnibus de coherencia (cada condición)", ""
    ]
    for c in CONDICIONES:
        lines.append(f"- **{c}**: p_ómnibus_3pares×banda = {e2s[c]['p_omnibus']:.5f}")
    lines += [
        "", "## Criterios de lectura", "",
        "1. Si el vacío ya presenta MSC elevada/significativa cerca de 25 kHz, "
        "hay evidencia de un componente coherente presente sin plasma; "
        "no se debe atribuir el mismo patrón exclusivamente al plasma.",
        "2. Si la estructura es más clara en las señales corregidas que en vacío, "
        "eso es compatible con una contribución asociada al plasma, "
        "pero no la demuestra causalmente.",
        "3. Un p no significativo en vacío **no demuestra ausencia de coherencia**, "
        "especialmente con 374 muestras y cuatro segmentos solapados.",
        "4. Diferencias de MSC, cocientes de potencia y cambios de fase "
        "son **descriptivos**: los valores p individuales por condición NO son "
        "una prueba formal de igualdad/diferencia entre condiciones.",
        "5. Las tres condiciones son dependientes (corregida = original − vacío); "
        "las pruebas E2 solo controlan por pares y bins dentro de cada condición, "
        "no una selección adicional sobre las tres condiciones.",
        "6. La igualdad aproximada de ejes temporales no verifica que los "
        "programas PF, campos y cadenas instrumentales sean equivalentes. "
        "Es necesaria esa compatibilidad para atribuir físicamente cambios.",
        "7. La fase cruzada bajo coherencia baja o no significativa no es "
        "físicamente estable; reportarla no prueba un modo.",
        "8. Los subrogados globales presuponen un modelo nulo de fases "
        "independientes; la evaluación sintética previa fue exploratoria.",
        "", "## Salidas", "",
        "- `F1_PSD_potencia.csv`, `F1_potencia_comparativa.csv`",
        "- `F1_resumen_tres_condiciones.csv`, `F1_contraste_por_par.csv`",
        "- `F1_PSD_tres_condiciones.png`, `F1_MSC_comparacion.png`, `F1_fases_comparacion.png`",
        "- Subcarpetas `original_4241`, `vacio_4261`, `corregida_4241_menos_4261` "
        "con `E1_coherencia.csv`, `E2_significancia.csv`, `E3_fase_y_lag.csv` y figuras.",
        "", "## Conclusión", "",
        "Este informe registra el control instrumental F1. La decisión sobre la "
        "atribución física debe sustentarse en la comparación anterior y en "
        "la similitud de operación entre disparos, no únicamente en p-valores.",
        ""
    ]
    (salida/"F1_INFORME_AUTOMATICO.md").write_text("\n".join(lines),encoding='utf-8')


def ejecutar_f1(datos=None, ruta=E.RUTA_NXS, salida=_REPO_ROOT / "resultados/validacion/F1_control_instrumental_4241_resultados",
                b=1999, resultado_corregido=None):
    salida=Path(salida)
    salida.mkdir(parents=True,exist_ok=True)
    if datos is None:
        datos, meta=construir_tres_desde_nxs(ruta)
    else:
        if set(datos)!=set(CONDICIONES):
            raise ValueError("datos debe contener original_4241, vacio_4261 y corregida_4241_menos_4261")
        for v in datos.values():
            E.verificar(v)
        meta={"fuente":"diccionarios provistos", "n":len(datos[CONDICIONES[0]]["time_recorte"]),
              "fs_Hz":float(datos[CONDICIONES[0]]["fs"])}
    err=comprobar_con_resultado_corregido(datos,resultado_corregido)
    if err is not None:
        print("La sustracción coincide con resultado_corregido de etapa C.")
        meta["comprobacion_etapa_C_error_max_abs"]=err
    print(f"F1: {meta['fuente']} | n={meta['n']} | fs={meta['fs_Hz']:.2f} Hz | B={b}")
    e1s,e2s,e3s={},{},{}
    for cond in CONDICIONES:
        subdir=salida/cond
        subdir.mkdir(exist_ok=True)
        print(f"\n===== F1 {cond} =====")
        d=datos[cond]
        e1s[cond]=E.experimento_e1(d,subdir)
        e2s[cond]=E.experimento_e2(d,e1s[cond],subdir,b=b,seed=SEMILLAS[cond])
        e3s[cond]=E.experimento_e3(d,e1s[cond],subdir)
    psds=potencias_por_bobina(datos,salida)
    graficar_coherencias(e1s,salida)
    graficar_fases(e1s,salida)
    resumen,contraste,potencia=compilar_tablas(e1s,e2s,e3s,psds,salida)
    meta.update({"B_subrogados":int(b),"Banda_Hz":list(E.BANDA_HZ),
                 "F0_Hz":E.F0_HZ,"nperseg":E.NPERSEG,"noverlap":E.NOVERLAP,
                 "alpha_familia":E.ALPHA_FAMILIAR,
                 "semillas":SEMILLAS,"criterio_nulo":"fases globales Fourier independientes por canal",
                 "desfase_max_tolerado_muestras":0.25})
    (salida/"F1_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    documentar(salida,meta,e2s,resumen,contraste,potencia,b)
    print("\n===== F1 RESUMEN INTEGRADO =====")
    print(resumen[["Condicion","Par","MSC_fija","p_FWER_3pares_x_banda","Fase_CSD_deg"]].round(4).to_string(index=False))
    print("\n===== F1 COMPARACIÓN =====")
    print(contraste[["Par","MSC_original","MSC_vacio","MSC_corregida","p_banda_vacio","p_banda_corregida"]].round(4).to_string(index=False))
    print(f"\nSalidas: {salida.resolve()}")
    return {"resumen":resumen,"contraste":contraste,"potencia":potencia,
            "E1":e1s,"E2":e2s,"E3":e3s,"metadata":meta}


def datos_demo(seed=1):
    """Generador de PRUEBA, no representa datos experimentales."""
    rng=np.random.default_rng(seed)
    n=374;fs=169796.13
    t=7.3+np.arange(n)*1000/fs
    original={"time_recorte":t.copy(),"fs":fs}
    vacio={"time_recorte":t.copy(),"fs":fs}
    for b in E.BOBINAS:
        th=np.deg2rad(E.ANGULOS_NOMINALES_DEG[b])
        común=.18*np.cos(2*np.pi*25_000*np.arange(n)/fs+0.6)
        iv=rng.normal(0,0.6,n)+común
        ip=rng.normal(0,0.6,n)+común+np.cos(2*np.pi*25_000*np.arange(n)/fs-th)
        vacio[f"d_{b.lower()}"]=iv
        original[f"d_{b.lower()}"]=ip
    corregido={k:original[k]-vacio[k] for k in original if k.startswith("d_")}
    corregido["time_recorte"]=t.copy(); corregido["fs"]=fs
    return dict(zip(CONDICIONES,(original,vacio,corregido)))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description="Control instrumental F1 de MEPhIST-0")
    ap.add_argument("--ruta",default=str(E.RUTA_NXS),help="Carpeta NXS")
    ap.add_argument("--salida",default=str(_REPO_ROOT / "resultados/validacion/F1_control_instrumental_4241_resultados"))
    ap.add_argument("--b",type=int,default=1999,help="Subrogados por condición")
    ap.add_argument("--demo",action="store_true",help="Prueba sintética, NO resultados experimentales")
    args=ap.parse_args()
    if args.b<19: raise ValueError("B debe ser ≥ 19")
    ejecutar_f1(datos_demo() if args.demo else None, ruta=args.ruta,
                salida=args.salida,b=args.b)
