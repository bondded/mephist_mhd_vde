# MEPHIST-0: análisis Mirnov y VDE

Repositorio Python que consolida el análisis de señales Mirnov y de eyección
vertical (VDE) de MEPHIST-0. Incluye análisis por descarga, campañas,
notebooks de referencia y validaciones estadísticas y ópticas.

## 🚀 Instalación sencilla

Requisitos: Windows con PowerShell y [uv](https://docs.astral.sh/uv/getting-started/installation/).
Desde la raíz del repositorio:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "mephist_mhd_vde"
uv sync --locked
.\mephist_mhd_vde\Scripts\Activate.ps1
python -m ipykernel install --user --name mephist_mhd_vde --display-name "mephist_mhd_vde"
```

El proyecto utiliza Python 3.14 y las versiones de dependencias de uv.lock.
uv prepara el entorno local. Define UV_PROJECT_ENVIRONMENT también en cada
terminal nueva si vas a usar uv run o uv sync.

En VS Code selecciona mephist_mhd_vde/Scripts/python.exe como intérprete
y el kernel mephist_mhd_vde para los notebooks. También puedes iniciar Jupyter:

```powershell
jupyter notebook
```

Los datos experimentales no se descargan con la instalación. Coloca las señales
en datos/shots/<shot>MD.nxs y los vídeos en datos/videos/<shot>.webm.
Los análisis Mirnov requieren además la referencia de vacío 4261.

## 📁 Organización del repositorio

| Carpeta o archivo | Contenido |
|---|---|
| datos/shots/, datos/videos/ | Señales NXS y vídeos locales |
| scripts/ | Lectura de señales, métodos Mirnov, orquestación y verificación |
| vde/ | Vídeo, preprocesamiento, centroide, intensidad, sincronización, sensibilidad e informes |
| notebooks/mirnov/ | Referencia Mirnov, estadística y notebooks de campaña |
| notebooks/vde/ | Referencias ópticas, multishot y notebooks por vídeo |
| validacion/ | Implementaciones y notebooks de correlación MC02, coherencia E2 y control F1 histórico |
| resultados/mirnov/ | Inventario, CSV de parámetros y resultados de campaña |
| resultados/vde/ | Campaña óptica y análisis por vídeo |
| resultados/validacion/ | Resultados históricos de validación |
| out/<shot>/ | Análisis individual combinado, configuración y estado |
| tests/ | Pruebas automatizadas |
| docs/ | Guía de traspaso y evidencias históricas locales; ignoradas por Git |
| pyproject.toml, uv.lock | Dependencias y versiones reproducibles |

Los notebooks encuentran la raíz del proyecto al ejecutarse. Las salidas
históricas pueden mostrar rutas de los repositorios anteriores.
Datos brutos, entornos, cachés, out/ y docs/ están ignorados por Git.

## 🧲 Campaña Mirnov desde CSV

El CSV es la fuente de parámetros. No se requiere el archivo
aprobacion_parametros.json ni una confirmación interactiva.

```powershell
python scripts/ejecutar_campana_mirnov.py --fase definitiva
python scripts/ejecutar_campana_mirnov.py --fase definitiva --parametros mi_campana.csv
python scripts/ejecutar_campana_mirnov.py --fase definitiva --parametros mi_campana.csv --shots 4241 4242
```

Por defecto se usa resultados/mirnov/parametros_campana.csv. Para preparar otro
CSV, copia ese archivo conservando sus columnas y modifica las filas necesarias.
Las rutas de --parametros se interpretan desde el directorio de la terminal.
Se admiten subconjuntos de filas del inventario existente; no se descubren nuevas
descargas automáticamente con este comando.

| Columna | Uso |
|---|---|
| shot | Identificador único de descarga |
| aprobado | True incluye el shot; False lo excluye. Es un selector local, sin aprobación externa |
| frecuencia_modo_Hz | Frecuencia central, en Hz |
| lowcut_Hz, highcut_Hz | Límites del filtro, en Hz |
| t_inicio_ms, t_final_ms | Ventana Mirnov, en ms |
| shot_vacio, desfase_ms | Referencia de vacío y desfase |
| nperseg, noverlap, nperseg_fase | Segmentación de los métodos existentes |

Para 26 kHz con banda ±2 kHz, introduce 26000, 24000 y 28000 en las tres
columnas de frecuencia. Los límites son explícitos: cambiar la frecuencia central
no cambia automáticamente lowcut_Hz y highcut_Hz. Conserva los demás parámetros
científicos salvo que hayas decidido revisarlos.

**Cada ejecución definitiva sobrescribe los notebooks de los shots seleccionados**
en notebooks/mirnov/campana/analisis_<shot>.ipynb y limpia sus derivados en
resultados/mirnov/definitiva/<shot>/ antes de recalcular. No se necesita --forzar;
la opción se conserva por compatibilidad. Guarda una copia si necesitas conservar
una ejecución anterior.

Se recalculan A/B, C, MC02 y E1–E4. Cada notebook generado recuerda la ruta
absoluta del CSV seleccionado y vuelve a leerlo cuando se ejecuta manualmente:
si mueves el CSV o el repositorio, regenera los notebooks. Conserva ese CSV para
poder repetir el análisis. Los manifiestos guardan los parámetros efectivos y hashes;
el registro y el resumen de campaña se actualizan en resultados/mirnov/.

Los pilotos históricos ya no se lanzan como requisito de una campaña. Sus
funciones de auditoría permanecen disponibles para comprobaciones explícitas.
Las fases auxiliares siguen disponibles:

```powershell
python scripts/ejecutar_campana_mirnov.py --help
python scripts/ejecutar_campana_mirnov.py --fase inventario
python scripts/ejecutar_campana_mirnov.py --fase exploratoria --shots 4241
```

Inventario prepara las tablas; no lo uses para importar un CSV ya editado.
La fase exploratoria ejecuta A/B y conserva su política propia de reanudación.
La sobrescritura automática descrita arriba corresponde a la fase definitiva.

## 📓 Campaña combinada Mirnov y VDE

La campaña con las frecuencias actualizadas vive en `resultados/campana/`.
La entrada `frecuencias_actualizadas.csv` conserva la tabla pegada por el
investigador, incluidos PROM EST y STD sin recalcular. Los errores #DIV/0! se
representan como datos ausentes; `FUENTE.md` documenta su procedencia.

```powershell
python scripts/ejecutar_campana_combinada.py
python scripts/estadistica_campana.py
```

El primer comando ejecuta Mirnov y después VDE para cada shot, en kernels
independientes, y guarda ambos en `<shot>/analisis_<shot>.ipynb`. Sin PROM EST
omite Mirnov; sin vídeo omite VDE. Se mantienen las revisiones ópticas y los
bloqueos científicos por datos o ventanas insuficientes. Cada motivo figura en
el notebook y en `estado_campana.json`. La corriente se calcula con el lector
Rogowski y la corrección de offset de referencia, incluso si Mirnov se omite.
Los resultados y notebooks de las campañas históricas no se reemplazan.

Admite `--shots 4241 4242` para limitar la campaña. Las descargas ya finalizadas
con la misma fuente se conservan; `--repetir` solicita recalcular. Si cambias la
configuración o el código, usa un destino limpio o revisa los derivados antes
de repetir; no mezcles productos de versiones diferentes.

El segundo comando ejecuta `estadistica/estadistica_descargas.ipynb`, exporta
CSV y gráficos y genera `informe.tex` e `informe.pdf` con todas las figuras
incrustadas en los notebooks (sin duplicar imágenes idénticas de un mismo shot).
La compilación requiere `pdflatex` (por ejemplo TeX Live), que no es dependencia
Python. Jupyter requiere permisos para arrancar un kernel local.

La tasa óptica exponencial se estima por regresión de `ln(z_opt_px)` frente al
tiempo en la ventana terminal revisada, con al menos cuatro puntos válidos y
positivos. Se expresa en ms⁻¹ y depende del origen de píxeles, la proyección y
la calibración; no es una tasa física real de VDE. Las pruebas MC02 conservan
Bonferroni entre tres pares con MP6 y E2 conserva su prueba ómnibus. Las
proporciones excluyen de sus denominadores las pruebas no evaluables y muestran
las omisiones aparte. La selección manual no añade una corrección estadística
por candidatos ni por las múltiples descargas.

## 🔎 Exploración de frecuencias: solo parte A

```powershell
python scripts/explorar_parte_a.py
```

Lee las ventanas `t_inicio_A_ms` y `t_final_A_ms` del CSV de campaña y ejecuta
únicamente la parte A para las descargas evaluables, aunque estén excluidas de
la fase definitiva. Admite `--parametros otro.csv` y `--salida carpeta`.
Guarda `exploración/A_<shot>.png`, exportaciones por shot, `ventanas_A.csv` y
`estado_ejecucion.json`. La carpeta `exploración/` está ignorada por Git.
No modifica los notebooks ni los resultados de campaña y no ejecuta B, C,
MC02, E1–E4 ni VDE. Los casos sin ventana o datos válidos quedan documentados
como no evaluables; las frecuencias candidatas se escogen manualmente.
Los espectros etiquetan todos los máximos locales entre 10 y 50 kHz con
`(frecuencia en kHz, amplitud en u.a.)`, fuente de 3 puntos y líneas guía.
Los PDF por descarga (`exploración/<shot>/A.pdf`) conservan las etiquetas como
texto ampliable. Los pares también se guardan en `A_picos_10_50_kHz.csv` dentro
de cada carpeta. Se usan los bins originales sin umbrales ni interpolación;
las mesetas cuentan como un solo pico central.

## 🔬 Análisis individual Mirnov + VDE

```powershell
python scripts/analizar_shot.py 4241
```

Primero ejecuta A y permite revisar las figuras. Después solicita frecuencia
central en kHz y ventana en ms. Puedes visualizar la selección y confirmar con
Enter. La banda tiene semiancho de 2 kHz.

Para una selección explícita:

```powershell
python scripts/analizar_shot.py 4241 --frecuencia-khz 25.82375 --inicio-ms 7.5 --fin-ms 9.62
```

Genera out/4241/analisis_4241.ipynb y guarda configuración, hashes, estado y
resultados Mirnov/VDE separados. --solo-generar prepara el cuaderno sin ejecutar
las etapas posteriores a la selección. Una carpeta individual existente sigue
requiriendo --sobrescribir: esta política es independiente de la campaña.

La ventana seleccionada afecta a Mirnov. VDE procesa todos los fotogramas y
conserva las revisiones ópticas existentes.

## 🎥 Campaña y notebooks VDE

```powershell
python -m vde.campaign --help
python -m vde.campaign run --data datos --output resultados/vde/campaign --reviews resultados/vde/campaign/reviews_approved.json --legacy-cache resultados/vde/multishot
python scripts/generar_notebooks_vde.py --existentes --ejecutar
```

La campaña admite --shots 4241 para limitar el lote. Los notebooks por vídeo
están en notebooks/vde/campana/ y sus resultados en resultados/vde/por_video/.
Incluyen centroide, intensidad, sincronización y sensibilidad S1/S2/S3.
Las anotaciones y los fondos deben estar revisados; sin vídeo o revisión válida
el caso queda no evaluable. Las revisiones VDE no cambian con el nuevo flujo CSV Mirnov.

## ✅ Pruebas, verificación y criterios científicos

```powershell
python -m unittest discover -s tests -v
python scripts/verificar_ejecucion.py --kernel
```

La segunda orden comprueba entradas, entorno y referencias históricas, y escribe
docs/estado_ejecucion.json. Sus auditorías de traslado y reanudación pueden
necesitar docs/compatibilidad_traslado.json y sus evidencias locales. Estas
auditorías no son un requisito para ejecutar la campaña definitiva desde CSV.

Para ejecutar copias aisladas de los notebooks y comparar resultados:

```powershell
python scripts/ejecutar_verificacion_notebooks.py
python scripts/resumir_verificacion_notebooks.py
```

Este proceso sí ejecuta análisis y puede tardar por las simulaciones Monte Carlo.
Guarda informes y copias en resultados/verificacion_notebooks/; --retry-errors
reintenta fallos técnicos.

Los algoritmos científicos se reutilizan desde scripts/mirnov.py,
scripts/procesamiento_senales.py y vde/. No se cambian semillas ni iteraciones
para completar resultados. Una ventana insuficiente puede dejar C/MC02 completos
y E1–E4 pendientes; una ventana inválida se rechaza. F1 sigue pendiente de
compatibilidad física y la coherencia no constituye por sí sola evidencia causal.
Los datos originales y los resultados históricos de referencia deben conservarse.
