"""Estadística descriptiva y tasa exponencial óptica, separadas de los estimadores Mirnov."""
from pathlib import Path
import base64
import hashlib
import json
import re
import sys
import subprocess
from itertools import permutations
import nbformat
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'resultados/campana'
STAT = OUTPUT/'estadistica'


def fit_terminal_growth(folder):
    folder = Path(folder)
    shot = int(folder.name)
    record = dict(shot=shot, gamma_estado='no_evaluable', gamma_razon='', gamma_ms_inv=np.nan,
                  gamma_r2_log=np.nan)
    path = folder/'vde/shots'/str(shot)/'observables.csv'
    if not path.is_file():
        record['gamma_razon'] = 'No hay curva óptica procesada'
        return record
    df = pd.read_csv(path)
    if not df.terminal_window.any():
        record['gamma_razon'] = 'No existe ventana terminal previamente revisada'
        return record
    terminal = df.loc[df.terminal_window & df.centroid_valid].copy()
    finite = np.isfinite(terminal.z_opt_px) & np.isfinite(terminal.t_exp_ms)
    positive = terminal.z_opt_px > 0
    good = terminal.loc[finite & positive].sort_values('t_exp_ms')
    record.update(gamma_n_terminal_valido=len(terminal), gamma_n_ajuste=len(good),
                  gamma_n_descartado=len(terminal)-len(good))
    if len(good) < 4 or good.t_exp_ms.nunique() < 4:
        record['gamma_razon'] = 'Menos de cuatro puntos terminales válidos y positivos; no se amplía la ventana'
        return record
    t = good.t_exp_ms.to_numpy()
    z = good.z_opt_px.to_numpy()
    fit = linregress(t-t[0], np.log(z))
    record.update(gamma_estado='evaluado', gamma_razon='', gamma_ms_inv=float(fit.slope),
                  gamma_r2_log=float(fit.rvalue**2), gamma_intercepto_log=float(fit.intercept),
                  gamma_t_inicio_ms=float(t[0]), gamma_t_final_ms=float(t[-1]))
    fitted = np.exp(fit.intercept+fit.slope*(t-t[0]))
    good.assign(z_ajuste_px=fitted, log_z=np.log(z)).to_csv(folder/'ajuste_exponencial_vde.csv',index=False)
    fig, ax = plt.subplots(figsize=(9,4))
    valid = df.centroid_valid & np.isfinite(df.z_opt_px)
    ax.plot(df.loc[valid,'t_exp_ms'],df.loc[valid,'z_opt_px'],'o-',ms=3,color='0.6',label='Centroide válido')
    ax.plot(t,z,'o',ms=4,label='Ventana terminal revisada')
    ax.plot(t,fitted,'-',label=f'Exponencial: gamma={fit.slope:.4g} ms$^{{-1}}$; R²(log z)={fit.rvalue**2:.3f}')
    ax.set(xlabel='Tiempo experimental [ms]',ylabel='z óptico [px]',title=f'Descarga {shot}: ajuste óptico terminal')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(folder/'ajuste_exponencial_vde.png',dpi=170)
    plt.close(fig)
    return record


def collect_results():
    source = pd.read_csv(OUTPUT/'frecuencias_actualizadas.csv')
    records = []
    for frequency in source.to_dict('records'):
        shot = int(frequency['shot']); folder = OUTPUT/str(shot)
        state = json.loads((folder/'estado_campana.json').read_text(encoding='utf-8'))
        row = dict(shot=shot, control_vacio=shot in (4260,4261), frecuencia_kHz=frequency['PROM_EST_kHz'],
            STD_candidatos_kHz=frequency['STD_kHz'])
        for stage in ('mirnov','vde'):
            row[f'{stage}_estado'] = state['etapas'][stage]['estado']
            row[f'{stage}_razon'] = state['etapas'][stage]['razon']
        summary = folder/'mirnov'/f'resumen_mirnov_{shot}.csv'
        if summary.is_file():
            row.update(pd.read_csv(summary).iloc[0].to_dict())
        mc = folder/'mirnov/MC02_tabla.csv'
        row['correlacion_significativa'] = np.nan
        row['coherencia_significativa'] = np.nan
        if mc.is_file():
            table = pd.read_csv(mc)
            # Bonferroni ya calculado por el método histórico, tres comparaciones con MP6.
            row['correlacion_significativa'] = bool(table.Significativo.any())
            row['MC02_n_pares_significativos'] = int(table.Significativo.sum())
        if 'E2_p_omnibus' in row and pd.notna(row['E2_p_omnibus']):
            row['coherencia_significativa'] = bool(row['E2_significativo'])
        current = folder/'corriente_plasma.csv'
        if current.is_file():
            ip = pd.read_csv(current)
            idx = ip.Ip_kA.idxmax()
            row.update(Ip_max_kA=float(ip.loc[idx,'Ip_kA']), Ip_t_max_ms=float(ip.loc[idx,'t_ms']))
        else:
            row.update(Ip_max_kA=np.nan, Ip_t_max_ms=np.nan)
        row.update(fit_terminal_growth(folder))
        records.append(row)
    frame = pd.DataFrame(records).sort_values('shot')
    STAT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(STAT/'resultados_descargas.csv',index=False)
    return frame


def significance_counts(df):
    rows = []
    for label,column in [('Correlación MC02 (Bonferroni)','correlacion_significativa'),
                         ('Coherencia E2 (ómnibus)','coherencia_significativa')]:
        valid = df[column].notna()
        n = int(valid.sum()); yes = int(df.loc[valid,column].astype(bool).sum())
        rows.append(dict(prueba=label, evaluables=n, significativas=yes, no_significativas=n-yes,
            no_evaluables=int((~valid).sum()), proporcion_significativa=yes/n if n else np.nan))
    paired = df.correlacion_significativa.notna() & df.coherencia_significativa.notna()
    common = df.loc[paired]
    corr = common.correlacion_significativa.astype(bool)
    coh = common.coherencia_significativa.astype(bool)
    categories = pd.DataFrame(dict(categoria=['Ambas significativas','Solo correlación','Solo coherencia','Ninguna significativa'],
        n=[int((corr&coh).sum()),int((corr&~coh).sum()),int((~corr&coh).sum()),int((~corr&~coh).sum())]))
    categories['denominador_evaluable'] = len(common)
    categories['proporcion'] = categories.n/len(common) if len(common) else np.nan
    return pd.DataFrame(rows), categories


def make_statistics(df):
    STAT.mkdir(parents=True,exist_ok=True)
    results = {}
    plt.rcParams.update({'font.size':10})
    frequencies = df.frecuencia_kHz.dropna()
    descriptive = frequencies.describe().to_frame('frecuencia_kHz')
    descriptive.to_csv(STAT/'distribucion_frecuencias.csv')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    edges = np.arange(2*np.floor(frequencies.min()/2),2*np.ceil(frequencies.max()/2)+2,2)
    axes[0].hist(frequencies,bins=edges,edgecolor='white')
    axes[0].set(xlabel='PROM EST [kHz]',ylabel='Número de descargas',title=f'Frecuencias seleccionadas (n={len(frequencies)})')
    selected = df.loc[df.frecuencia_kHz.notna()]
    axes[1].errorbar(selected.shot,selected.frecuencia_kHz,yerr=selected.STD_candidatos_kHz,fmt='o',capsize=3)
    axes[1].set(xlabel='Descarga',ylabel='Frecuencia [kHz]',title='STD entre candidatos; no error instrumental')
    fig.tight_layout(); fig.savefig(STAT/'frecuencias.png',dpi=180); plt.close(fig)
    plasma = df.loc[~df.control_vacio & df.Ip_max_kA.notna()]
    fig, axes = plt.subplots(2,1,figsize=(11,7))
    for shot in plasma.shot:
        current=pd.read_csv(OUTPUT/str(shot)/'corriente_plasma.csv')
        axes[0].plot(current.t_ms,current.Ip_kA,lw=.7,alpha=.65,label=str(shot))
    axes[0].set(xlabel='Tiempo [ms]',ylabel='Ip [kA]',title='Corrientes con lector y corrección de offset de referencia')
    axes[0].legend(ncol=8,fontsize=6)
    axes[1].bar(plasma.shot.astype(str),plasma.Ip_max_kA)
    axes[1].set(xlabel='Descarga (excluidos vacíos)',ylabel='Ip máxima [kA]')
    axes[1].tick_params(axis='x',rotation=60)
    fig.tight_layout(); fig.savefig(STAT/'corriente_plasma.png',dpi=180); plt.close(fig)
    paired=df.loc[(~df.control_vacio)&(df.gamma_estado=='evaluado')&df.Ip_max_kA.notna()]
    fig,ax=plt.subplots(figsize=(9,5))
    points=ax.scatter(paired.Ip_max_kA,paired.gamma_ms_inv,c=paired.gamma_r2_log,cmap='viridis',vmin=0,vmax=1)
    for row in paired.itertuples():ax.annotate(str(row.shot),(row.Ip_max_kA,row.gamma_ms_inv),xytext=(3,3),textcoords='offset points',fontsize=7)
    ax.axhline(0,color='0.7',lw=.7)
    ax.set(xlabel='Ip máxima [kA]',ylabel='Gamma óptica terminal [ms$^{-1}$]',title=f'Tasa exponencial óptica vs corriente máxima (n={len(paired)})')
    fig.colorbar(points,ax=ax,label='R² del ajuste log-lineal')
    fig.tight_layout();fig.savefig(STAT/'gamma_vs_corriente.png',dpi=180);plt.close(fig)
    if len(paired)>=3 and paired.Ip_max_kA.nunique()>1 and paired.gamma_ms_inv.nunique()>1:
        rho,p=spearmanr(paired.Ip_max_kA,paired.gamma_ms_inv)
        method='Aproximación de scipy; exploratoria'
        if len(paired)<=8:
            statistics=[spearmanr(paired.Ip_max_kA,values).statistic
                        for values in permutations(paired.gamma_ms_inv.to_numpy())]
            p=float(np.mean(np.abs(statistics)>=abs(rho)-1e-12))
            method='Permutación exacta bilateral de las tasas entre descargas'
        results.update(gamma_Ip_n=len(paired),spearman_rho=float(rho),spearman_p_descriptivo=float(p),
                       spearman_metodo=method)
    else:results.update(gamma_Ip_n=len(paired),spearman_rho=None,spearman_p_descriptivo=None)
    counts,categories=significance_counts(df)
    counts.to_csv(STAT/'proporciones_significancia.csv',index=False)
    categories.to_csv(STAT/'significancia_conjunta.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    labels=['MC02','E2']
    axes[0].bar(labels,counts.significativas,label='Significativa')
    axes[0].bar(labels,counts.no_significativas,bottom=counts.significativas,label='No significativa')
    axes[0].bar(labels,counts.no_evaluables,bottom=counts.significativas+counts.no_significativas,label='No evaluable / omitida',color='0.7')
    axes[0].set(ylabel='Número de descargas',title='Evaluaciones separadas (total 26)');axes[0].legend(fontsize=8)
    axes[1].bar(categories.categoria,categories.n)
    axes[1].tick_params(axis='x',rotation=20,labelsize=8)
    axes[1].set(ylabel='Número de descargas',title=f'Cruce sobre evaluables en ambas (n={categories.denominador_evaluable.iloc[0]})')
    fig.tight_layout();fig.savefig(STAT/'significancia.png',dpi=180);plt.close(fig)
    results.update(descargas=len(df),frecuencias_n=len(frequencies),frecuencia_media_kHz=float(frequencies.mean()),
        frecuencia_mediana_kHz=float(frequencies.median()),frecuencia_min_kHz=float(frequencies.min()),
        frecuencia_max_kHz=float(frequencies.max()),gamma_evaluable=int((df.gamma_estado=='evaluado').sum()),
        estados_mirnov=df.mirnov_estado.value_counts().to_dict(),estados_vde=df.vde_estado.value_counts().to_dict())
    if len(plasma):
        maximum=plasma.loc[plasma.Ip_max_kA.idxmax()]
        results.update(Ip_n=len(plasma),Ip_max_global_kA=float(maximum.Ip_max_kA),
            Ip_max_shot=int(maximum.shot),Ip_media_maximos_kA=float(plasma.Ip_max_kA.mean()))
    evaluated=df.loc[df.gamma_estado=='evaluado']
    results.update(gamma_positivas=int((evaluated.gamma_ms_inv>0).sum()),
                   gamma_negativas=int((evaluated.gamma_ms_inv<0).sum()))
    (STAT/'resumen_estadistico.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    return results,counts,categories


def statistics_notebook():
    cells=[nbformat.v4.new_markdown_cell('''# Estadística de la campaña combinada

Frecuencias PROM EST proporcionadas por el investigador. Corriente: lector Rogowski
y corrección de mínimo/offset histórica. Gamma: regresión de ln(z óptico) sobre el
tiempo en la ventana terminal revisada, con al menos cuatro puntos válidos y positivos.
No se transforma a tasa física ni se ajusta otra ventana para forzar crecimiento.
Las omisiones y pruebas no evaluables nunca cuentan como no significativas.
'''),nbformat.v4.new_code_cell(f'''from pathlib import Path
import sys
ROOT=Path({str(ROOT)!r})
sys.path.insert(0,str(ROOT))
from scripts.estadistica_campana import collect_results, make_statistics, STAT
from IPython.display import display, Image
df=collect_results()
results,counts,categories=make_statistics(df)
display(df)
''')]
    for title,filename,source in [
        ('Distribución de frecuencias','frecuencias.png','display(df.frecuencia_kHz.describe())'),
        ('Corriente de plasma y máximos','corriente_plasma.png',"display(df[['shot','control_vacio','Ip_max_kA','Ip_t_max_ms']])"),
        ('Tasa exponencial VDE y corriente máxima','gamma_vs_corriente.png',"display(df[['shot','gamma_estado','gamma_razon','gamma_ms_inv','gamma_r2_log','Ip_max_kA']]); display(results)"),
        ('Significancia MC02 y coherencia E2','significancia.png','display(counts); display(categories)')]:
        cells += [nbformat.v4.new_markdown_cell('## '+title),nbformat.v4.new_code_cell(source+f"\ndisplay(Image(filename=str(STAT/{filename!r})))")]
    cells.append(nbformat.v4.new_markdown_cell('''## Criterios y limitaciones

MC02: al menos uno de los tres pares frente a MP6 significativo tras Bonferroni,
con alpha=0,05. Coherencia: prueba ómnibus E2; se conservan además los valores p
por par corregidos en banda y los resultados de E4 en cada descarga. Los p de las
descargas son condicionales a selección manual de frecuencia y ventana; no se
ha aplicado corrección por elegir candidatos ni por toda la campaña.

Las proporciones usan solo pruebas evaluables y muestran las omisiones aparte.
El ajuste gamma depende de origen de coordenadas, proyección y calibración; R²
solo describe ajuste. Las muestras temporales no son independientes y no se
interpreta un error OLS como incertidumbre física. Un gamma negativo es decaimiento
del observable, no evidencia de crecimiento de una inestabilidad.
'''))
    return nbformat.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))


def tex_escape(value):
    return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#',
        '_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in str(value))


def number(value):
    if value is None or pd.isna(value):return '--'
    return f'{float(value):.5g}'


def report():
    df=pd.read_csv(STAT/'resultados_descargas.csv')
    summary=json.loads((STAT/'resumen_estadistico.json').read_text(encoding='utf-8'))
    proportions=pd.read_csv(STAT/'proporciones_significancia.csv')
    parts=[r'''\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[spanish]{babel}
\usepackage[margin=2cm]{geometry}
\usepackage{graphicx,longtable,booktabs,amsmath,float}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={MEPHIST-0: campaña combinada Mirnov y VDE}}
\makeatletter
\renewcommand*\l@section{\@dottedtocline{1}{0em}{3em}}
\makeatother
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\title{MEPHIST-0: campaña combinada Mirnov y VDE}
\author{Análisis reproducible de las descargas 4241--4266}
\date{19 de noviembre de 2026}
\begin{document}\maketitle\tableofcontents\clearpage
\section{Fuentes y método}
Las frecuencias proceden de la tabla transcrita por el investigador en el chat.
Se conserva PROM EST sin recalcular, con banda de filtro de $\pm2$ kHz.
STD es dispersión descriptiva de candidatos entre bobinas, no incertidumbre instrumental.
Se conservan las ventanas Mirnov registradas, las cuatro señales, los filtros y
las semillas de referencia. Las celdas de cada notebook ejecutan primero Mirnov y
después VDE; una omisión o fallo Mirnov no impide evaluar la disponibilidad óptica.
Se omite Mirnov sin PROM EST; se omite VDE sin vídeo. Vídeo disponible no garantiza
evaluabilidad: se mantienen las revisiones de fondo, emisión visible y fase terminal.
Se reutilizan observables ópticos aprobados en las cuatro descargas históricas,
como hace el ejecutor VDE validado; se verifican entradas y revisiones.

MC02 usa 10000 subrogados, semilla 4241 y corrección Bonferroni para los tres pares
frente a MP6, con $\alpha=0.05$. Se considera validación de correlación si al menos
un par supera ese control. Los p mostrados en los histogramas MC02 son crudos;
la decisión de significancia usa el p Bonferroni de la tabla. E2 usa 1999 subrogados y semilla 20261114; se informa
la prueba ómnibus y los p corregidos por par en banda. La coherencia significativa
por descarga se define mediante la prueba ómnibus. E4 usa 500 simulaciones y semilla
20261115, y conserva la interpretación de clases modales nominales. F1 sigue pendiente.
Menos de tres segmentos independientes deja E1--E4 pendientes, sin ampliar ventanas.
Los p son condicionales a la selección manual; no están corregidos por escoger
frecuencias candidatas ni por múltiples descargas de toda la campaña.

\subsection{Corriente y tasa óptica}
La corriente usa el lector Rogowski existente y la corrección de mínimo del método
de referencia, anulando muestras hasta ese mínimo. Se exportan curva y máximo en kA.
Para VDE se ajusta $\ln z_{\mathrm{opt}}(t)=a+\gamma(t-t_0)$ mediante mínimos cuadrados
en la ventana terminal revisada, con al menos cuatro centroides válidos y positivos.
$\gamma$ tiene unidades ms$^{-1}$. El origen es el de $z_{\mathrm{opt}}$ de la imagen;
no se resta un equilibrio ni se introduce una calibración física. Un valor negativo
indica decaimiento del observable. La tasa depende del origen espacial y de la
proyección; $R^2$ describe ajuste log-lineal, no validez física. No se amplían ventanas
ni se fabrican tasas para casos no evaluables. La correlación de Spearman entre
esta tasa y corriente máxima es exploratoria; no prueba causalidad y no incluye controles vacíos.
''']
    parts.append(r'\section{Resultados globales}')
    parts.append(f"Se analizaron {len(df)} descargas. Hay {summary['frecuencias_n']} frecuencias seleccionadas, "
        f"entre {number(summary['frecuencia_min_kHz'])} y {number(summary['frecuencia_max_kHz'])} kHz; "
        f"media {number(summary['frecuencia_media_kHz'])} kHz y mediana {number(summary['frecuencia_mediana_kHz'])} kHz.")
    for stage in ('mirnov','vde'):
        parts.append(tex_escape(stage.upper()+': '+', '.join(f'{k}: {v}' for k,v in summary[f'estados_{stage}'].items()))+'.')
    for row in proportions.itertuples():
        parts.append(tex_escape(f'{row.prueba}: {row.significativas}/{row.evaluables} evaluables significativas '
            f'({100*row.proporcion_significativa:.1f} %); {row.no_significativas} no significativas; '
            f'{row.no_evaluables} omitidas o no evaluables.') )
    parts.append(r'\subsection{Cruce de significancias}')
    joint=pd.read_csv(STAT/'significancia_conjunta.csv')
    parts.append(joint.rename(columns={'categoria':'Categoría','n':'Número',
        'denominador_evaluable':'Evaluables en ambas','proporcion':'Proporción'}).to_latex(
        index=False,escape=True,float_format=lambda x:f'{x:.4f}'))
    parts.append(r'\subsection{Corriente máxima y tasa óptica}')
    if 'Ip_max_global_kA' in summary:
        parts.append(f"La corriente máxima más alta entre las {summary['Ip_n']} descargas de plasma "
            f"con corriente evaluable es {number(summary['Ip_max_global_kA'])} kA "
            f"en {summary['Ip_max_shot']}. La media de sus máximos es "
            f"{number(summary['Ip_media_maximos_kA'])} kA. Los vacíos 4260 y 4261 no se "
            'incluyen en estos estadísticos de plasma.')
    parts.append(f"Hay {summary['gamma_evaluable']} tasas ópticas evaluables. Cruce con corriente: "
        f"n={summary['gamma_Ip_n']}, Spearman $\\rho={number(summary['spearman_rho'])}$, "
        f"$p={number(summary['spearman_p_descriptivo'])}$ (exploratorio, sin interpretación causal). "
        +tex_escape(summary.get('spearman_metodo',''))+'.')
    parts.append('Solo cuatro descargas disponen de ventana terminal revisada. Este cruce reducido '
        'no proporciona evidencia de una asociación estadística entre tasa óptica y corriente máxima; '
        'tampoco permite descartar una relación física.')
    parts.append(f"De los ajustes evaluables, {summary['gamma_positivas']} tienen gamma positiva y "
        f"{summary['gamma_negativas']} negativa. Estos signos describen aumento o disminución del "
        'centroide en la coordenada óptica elegida, no presencia o ausencia de una inestabilidad física.')
    for file,title in [('frecuencias.png','Distribución de frecuencias y dispersión de candidatos'),
        ('corriente_plasma.png','Corriente de plasma'),('gamma_vs_corriente.png','Tasa óptica y corriente máxima'),
        ('significancia.png','Proporciones de significancia y evaluabilidad')]:
        parts.append(r'\begin{figure}[H]\centering\includegraphics[width=\linewidth,height=.72\textheight,keepaspectratio]{estadistica/'+file+r'}\caption{'+tex_escape(title)+r'}\end{figure}')
    parts.append(r'''\section{Limitaciones y trabajo pendiente}
\begin{enumerate}
\item Se necesita un algoritmo automático de candidatos de frecuencia con MP6 como referencia.
La propuesta del investigador es tomar un máximo en MP6 y calcular su distancia a los
máximos de las demás bobinas; entre los candidatos significativos, elegir el que presente
menor distancia media. Esta regla queda como trabajo futuro: no se implementa ni se
atribuye significancia estadística a un máximo ACF solo por su altura. Antes de usarla
deben fijarse criterio de significancia, emparejamiento, tolerancias y validación.
\item Estos resultados no permiten determinar la presencia de islas magnéticas. Una
clase modal nominal con cuatro bobinas no constituye una reconstrucción topológica.
La coherencia no demuestra causalidad ni actividad física de plasma por sí sola.
\item La detección óptica de VDE no mide su tasa de crecimiento física real: depende
de la ubicación de la cámara, la proyección y la calibración de píxeles. La tasa
exponencial presentada corresponde al observable óptico definido, depende del origen
de coordenadas y no identifica un eje magnético ni una tasa de inestabilidad calibrada.
\end{enumerate}
Otras limitaciones: selección manual posterior a inspección, ventanas cortas, dependencia
temporal entre muestras, fondos y anotaciones revisados, saturación, compresión del vídeo,
respuesta espectral no confirmada y sincronización por forma sin disparo independiente.
Las omisiones no se cuentan como resultados negativos. Las proporciones tienen diferentes
denominadores cuando MC02 y E2 no son ambos evaluables.
\section{Resumen por descarga}
\begin{longtable}{r r r r r r}
\toprule Shot & f [kHz] & Ip máx [kA] & $\gamma$ [ms$^{-1}$] & MC02 & E2\\\midrule\endhead
''')
    def flag(value):
        if pd.isna(value):return '--'
        return 'Sí' if str(value).lower()=='true' else 'No'
    for row in df.to_dict('records'):
        parts.append(' & '.join([str(row['shot']),number(row['frecuencia_kHz']),number(row.get('Ip_max_kA')),
            number(row['gamma_ms_inv']),flag(row['correlacion_significativa']),flag(row['coherencia_significativa'])])+r'\\')
    parts.append(r'\bottomrule\end{longtable}\clearpage\appendix'
                 r'\renewcommand{\thesection}{A\arabic{section}}'
                 r'\renewcommand{\theHsection}{appendix.\arabic{section}}')
    image_count = 0
    for row in df.to_dict('records'):
        shot=int(row['shot']); folder=OUTPUT/str(shot)
        parts.append(r'\section{Descarga '+str(shot)+'}')
        config_path=folder/'configuracion.json'
        if config_path.is_file():
            config=json.loads(config_path.read_text(encoding='utf-8'))
            parts.append(tex_escape(f"Frecuencia central: {config['frecuencia_modo_Hz']/1000:.8g} kHz; "
                f"banda {config['lowcut_Hz']/1000:.8g}–{config['highcut_Hz']/1000:.8g} kHz; "
                f"ventana {config['t_inicio_ms']:g}–{config['t_final_ms']:g} ms; "
                f"{config['n_muestras']} muestras.")+r'\par')
        parts.append(f"Corriente máxima: {number(row.get('Ip_max_kA'))} kA; "
            f"tasa óptica $\\gamma={number(row.get('gamma_ms_inv'))}$ ms$^{{-1}}$; "
            f"$R^2_{{\\log z}}={number(row.get('gamma_r2_log'))}$.")
        state=json.loads((folder/'estado_campana.json').read_text(encoding='utf-8'))
        for name,item in state['etapas'].items():
            parts.append(tex_escape(f'{name}: {item["estado"]}. {item["razon"]}')+r'\par')
        reason=row.get('gamma_razon','')
        parts.append(tex_escape(f'Gamma: {row["gamma_estado"]}. {reason if pd.notna(reason) else ""}')+r'\par')
        mc=folder/'mirnov/MC02_tabla.csv'
        if mc.is_file():
            table=pd.read_csv(mc)
            table['Significativo']=table.Significativo.map({True:'Sí',False:'No'})
            table=table.rename(columns={'Bobina':'Bobina','r_obs':'r observado','p_value':'p crudo',
                                       'p_bonferroni':'p Bonferroni'})
            parts.append(r'\subsection*{Monte Carlo: contrastes por par frente a MP6}')
            parts.append(table.to_latex(index=False,escape=True,float_format=lambda x:f'{x:.5g}'))
        if pd.notna(row.get('E2_p_omnibus')):
            parts.append(f"Coherencia E2: $p_{{\\mathrm{{omnibus}}}}={number(row['E2_p_omnibus'])}$. "
                f"E4 nominal: $p={number(row.get('E4_p_patron'))}$.")
            parts.append(r'\begin{tabular}{lrrr}\toprule Par & MSC en bin & p local & p FWER banda\\\midrule')
            for coil in ('MP1','MP4','MP8'):
                parts.append(' & '.join([coil+'--MP6',number(row.get(f'E1_MSC_{coil}')),
                    number(row.get(f'E2_p_local_{coil}')),number(row.get(f'E2_p_FWER_banda_{coil}'))])+r'\\')
            parts.append(r'\bottomrule\end{tabular}\par')
        notebook=nbformat.read(folder/f'analisis_{shot}.ipynb',4)
        images=folder/'figuras_notebook';images.mkdir(exist_ok=True)
        seen=set(); stage='Análisis'
        for ci,cell in enumerate(notebook.cells):
            if cell.cell_type=='markdown' and cell.source.strip():
                stage=cell.source.splitlines()[0].lstrip('# ').strip()
            for output in cell.get('outputs',[]):
                data=output.get('data',{}).get('image/png')
                if data:
                    raw=base64.b64decode(data); digest=hashlib.sha256(raw).hexdigest()
                    if digest in seen:continue
                    seen.add(digest)
                    dest=images/f'figura_{len(seen):02d}.png';dest.write_bytes(raw)
                    relative=dest.relative_to(OUTPUT).as_posix()
                    parts.append(r'\begin{figure}[H]\centering\includegraphics[width=\linewidth,height=.78\textheight,keepaspectratio]{'+relative+r'}\caption{'+tex_escape(f'Descarga {shot}. {stage}. Celda {ci+1}.')+r'}\end{figure}')
                    image_count+=1
        parts.append(r'\clearpage')
    parts.append(r'\end{document}')
    (OUTPUT/'informe.tex').write_text('\n\n'.join(parts),encoding='utf-8')
    print(f'Informe LaTeX: {image_count} figuras de notebooks más 4 figuras estadísticas',flush=True)
    return image_count


def main():
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    STAT.mkdir(parents=True,exist_ok=True)
    nb=statistics_notebook();path=STAT/'estadistica_descargas.ipynb'
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    try:
        NotebookClient(nb,km=km,timeout=1800,startup_timeout=120,
            resources={'metadata':{'path':str(ROOT)}}).execute()
    finally:
        nbformat.write(nb,path)
        if km.has_kernel:km.shutdown_kernel(now=True)
    report()
    # Limpiar únicamente auxiliares generados por este informe, antes de dos pasadas.
    for suffix in ('.aux','.out','.toc'):
        (OUTPUT/('informe'+suffix)).unlink(missing_ok=True)
    for _ in range(2):
        with (OUTPUT/'compilacion_latex.txt').open('w',encoding='utf-8') as log:
            subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','informe.tex'],cwd=OUTPUT,
                stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    main()
