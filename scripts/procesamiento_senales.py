from pathlib import Path
import os

import h5py 
import matplotlib.pyplot as plt
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy import signal
from scipy.signal import savgol_filter
from scipy.integrate import simpson
from scipy.signal import spectrogram
from scipy.signal import coherence
from scipy.stats import pearsonr
from scipy.signal import butter, filtfilt
from scipy.integrate import cumulative_trapezoid

# Abrir archivo HDF5
ruta = str(Path(__file__).resolve().parents[1] / "datos/shots") + os.sep


# Funciones de procesamiento de señales (Adaptadas de mephist)

def set_zero(sig):
    """Provides subtraction of baseline."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            # numpy es rápido, lo hacemos directo
            return sig - np.average(sig[1:180])
    except Exception as e:
        print(f"Failed to subtract baseline: {e}")
        return sig

def integrate(time, sig):
    """Provides signal integration using optimized SciPy cumulative trapezoid."""
    # initial=0 asegura que el array de salida tenga la misma longitud que el de entrada
    return cumulative_trapezoid(sig, time, initial=0)

def derive(time, sig):
    """Provides signal differentiation using NumPy gradient."""
    return np.gradient(sig, time)

def fft_filter(time, sig, fc):
    """Provides smoothing with lowpass Butterworth filter."""
    dt = (time[-1] - time[0]) / (len(time) - 1)
    fs = 1 / dt
    wn = fc / (fs / 2)
    b, a = signal.butter(4, wn, 'low')
    return signal.filtfilt(b, a, sig)  # Usar filtfilt es mejor que lfilter para no desfasar la señal en el tiempo

def preprocess(sig):
    """Removes spikes from raw signal."""
    # Nota: Esta función todavía se podría vectorizar usando np.diff y np.where,
    # pero requiere cuidado si quieres propagar el valor anterior de forma secuencial.
    d2y_max = 1
    sig2 = np.copy(sig) # Importante: np.copy para no mutar el original
    sig2[np.isnan(sig2)] = 0
    for i in range(len(sig2) - 1):
        if abs(sig2[i+1] - sig2[i]) > d2y_max:
            sig2[i+1] = sig2[i]
    return sig2

def RC_transform(time, sig, R, C):
    """Accounts for HF noise on the measurement line (Euler integration)."""
    dt = (time[-1] - time[0]) / (len(time) - 1)
    out_sig = np.zeros_like(sig)

    # Este bucle es difícil de vectorizar debido a la dependencia de out_sig[i] en el paso i+1.
    # SciPy lfilter o herramientas de ODE podrían hacerlo más rápido, pero este bucle en C-Cython/Numba sería ideal.
    for i in range(len(sig) - 1):
        out_sig[i+1] = out_sig[i] + dt * ((sig[i] / R) - (out_sig[i] / (R * C)))
    return out_sig / C

def chamber_delay(time, signal_arr, tau):
    """Provides signal delay for chamber response."""
    time = time - time[0]
    # Usamos nuestra nueva función integrate vectorizada
    integrand = signal_arr * np.exp(time / tau)
    integral = integrate(time, integrand)
    return (1 / tau) * np.exp(-time / tau) * integral

def hacer_espectrograma(tiempo, señal, nperseg=512, hop=64, fmin_contraste=2, fmax_contraste=22, tmin_contraste=6.0, tmax_contraste=14.0):
    """
    Calcula el espectrograma de una señal.
    """
    noverlap = nperseg - hop
    dt = np.mean(np.diff(tiempo))
    fs = 1 / dt
    f, t_rel, Sxx = spectrogram(
        señal, fs, nperseg=nperseg, noverlap=noverlap, window="hann", mode="magnitude"
    )
    t_real = t_rel + tiempo[0]
    f_mask = (f > fmin_contraste)
    t_mask = (t_real >= tmin_contraste) & (t_real <= tmax_contraste)

    if np.any(f_mask) and np.any(t_mask):
        Sxx_estable = Sxx[np.ix_(f_mask, t_mask)]
        vmax = np.percentile(Sxx_estable, 98)
    else:
        vmax = np.percentile(Sxx, 98)
    return t_real, f, Sxx, vmax

def hacer_coherograma_bobinas(shot, bobina_x, bobina_y, interval_len=1024, nperseg=256, noverlap=128, nfft=256):
    """
    Calcula el coherograma temporal convirtiendo los datos a arrays numéricos puros.
    """
    ruta_shot = ruta + str(shot) + "MD.nxs"
    f = h5py.File(ruta_shot, "r")

    tiempo = f['magnetic_probes'][f'MP{bobina_x}']['time'][:]
    senal_x = f['magnetic_probes'][f'MP{bobina_x}']['data'][:]
    senal_y = f['magnetic_probes'][f'MP{bobina_y}']['data'][:]

    hop = nperseg - noverlap
    dt = np.mean(np.diff(tiempo))
    fs = 1.0 / dt

    n_points = len(senal_x)
    t_coh = []
    Cxy_matrix = []

    # Análisis por intervalos
    for i in range(0, n_points - interval_len, hop):
        sA_chunk = senal_x[i : i + interval_len]
        sB_chunk = senal_y[i : i + interval_len]

        # Encuentra el tiempo central del intervalo
        t_chunk = tiempo[i : i + interval_len]
        tiempo_central = t_chunk[len(t_chunk) // 2]

        # Calcula la coherencia entre estas dos señales
        f, Cxy = coherence(sA_chunk, sB_chunk, fs=fs, window='hann',
                           nperseg=nperseg, noverlap=noverlap, nfft=nfft)

        # Guardo la coherencia al cuadrado
        Cxy_matrix.append(Cxy)
        # Guardo el tiempo central
        t_coh.append(tiempo_central)

    # Convertir resultados finales a matrices
    Cxy_matrix = np.array(Cxy_matrix).T
    t_coh = np.array(t_coh)

    return t_coh, f, Cxy_matrix

# Funciones de obtención de datos específicos del shot (Adaptadas de mephist)

def obtener_gas(shot_id) -> str:
    """Obtiene el tipo de gas utilizado."""
    ruta_shot = ruta + str(shot_id) + "MD.nxs"
    try:
        with h5py.File(ruta_shot, "r") as f:
            if shot_id <= 3807:
                return f['Vacuum']['Pressure']['working_gas'][()].decode('utf-8')
            else:
                return f['Vacuum']['Pressure_fastValve']['working_gas'][()].decode('utf-8')
    except Exception:
        return ''

def obtener_presion(shot_id) -> float:
    """Obtiene la presión total del shot."""
    ruta_shot = ruta + str(shot_id) + "MD.nxs"
    try:
        with h5py.File(ruta_shot, "r") as f:
            return f['Vacuum']['Pressure']['total_pressure'][()]
    except Exception:
        return np.nan

def get_U_loop(shot_id) -> tuple[np.ndarray,np.ndarray]:
    """
    Returns the voltage on the pass in V / Возвращает напряжение на обходе в В

    Args:

    Returns:
        tuple[np.ndarray,np.ndarray]: time in ms, voltage on the pass at radius R0 in V / время в мс, Напряжение на обходе на радиусе R0 в В
    """
    ruta_shot = ruta + str(shot_id) + "MD.nxs"
    try:
        with h5py.File(ruta_shot, "r") as f:
          Time = f['rogowski_coils']['rog_TF']['time'][:][0:5000]/1000
          time_Vl2, Vl2 = get_voltage_loop(shot_id ,2)
          time_Vl3, Vl3 = get_voltage_loop(shot_id ,3)
          time_Vl7, Vl7 = get_voltage_loop(shot_id ,7)
          U_loop = 0.5*(Vl7+0.5*(Vl2+Vl3))
          time_loop = time_Vl2
          U_loop=np.interp(Time*1000,time_loop,U_loop)
          return Time*1000, U_loop

    except:
        return np.array([]), np.array([])


def obtener_corriente_plasma(shot_id) -> tuple[np.ndarray,np.ndarray]:
    """
    Obtiene la corriente del plasma en kA y el tiempo en ms.
    """
    Time = np.linspace(0,21e-3,1000)
    Ip = None
    ruta_shot = ruta + str(shot_id) + "MD.nxs"
    try:
      with h5py.File(ruta_shot, "r") as f:
        if shot_id<2658:
            Time_original = f['rogowski_coils']['rog_tor_coils']['time'][:]/1000
            Time_internal_rog = f['rogowski_coils']['rog_internal']['time'][:]/1000

            U_rog_TF = set_zero(f['rogowski_coils']['rog_tor_coils']['data'][:])
            U_rog_CS = set_zero(f['rogowski_coils']['rog_inductor']['data'][:])
            U_rog_PF1 = set_zero(f['rogowski_coils']['rog_pol_coils1']['data'][:])
            U_rog_PF2 = set_zero(f['rogowski_coils']['rog_pol_coils2']['data'][:])
            U_rog_PF2 = preprocess(U_rog_PF2)
            U_rog_PF3 = set_zero(f['rogowski_coils']['rog_pol_coils3']['data'][:])
            U_rog_int =f['rogowski_coils']['rog_internal']['data'][:]

            U_rog_TF = np.interp(Time,Time_original,U_rog_TF)
            U_rog_CS = np.interp(Time,Time_original,U_rog_CS)
            U_rog_PF1 = np.interp(Time,Time_original,U_rog_PF1)
            U_rog_PF2 = np.interp(Time,Time_original,U_rog_PF2)
            U_rog_PF3 = np.interp(Time,Time_original,U_rog_PF3)
            U_rog_int = np.interp(Time,Time_internal_rog,U_rog_int)

            synt_sig = -RC_transform(Time,U_rog_TF,1,1.8e-4)*0.665
            synt_sig = synt_sig - 0.515*(RC_transform(Time,U_rog_CS,1,8.6e-5)*3 - RC_transform(Time,U_rog_CS,1,4.4e-4)*1.67 )
            synt_sig = synt_sig + 0.5*1.1*(RC_transform(Time,U_rog_PF1,1,5.5e-4)*3.8 + RC_transform(Time,U_rog_PF1,1,5e-5)*0.65)
            synt_sig = synt_sig + RC_transform(Time,U_rog_PF2,1,4.5e-4)*3.2 + RC_transform(Time,U_rog_PF2,1,15e-4)*0.45
            synt_sig = synt_sig + 1.05*( RC_transform(Time,U_rog_PF3,1,60e-4)*0.4 + RC_transform(Time,U_rog_PF3,1,6e-4)*2.4)

            # Subtract parasitic from the internal Rogowski coil
            U_rog_int_filt = U_rog_int - synt_sig
            # Calculate plasma current (in Amperes)
            Ip = integrate(Time,U_rog_int_filt)*1.48e7*0.87
            Ip = Ip-Ip[300]
            return Time*1000, Ip/1000

        elif shot_id<2976:
            Time_original = f['rogowski_coils']['rog_TF']['time'][:]/1000
            Time_internal_rog = f['rogowski_coils']['rog_internal']['time'][:]/1000

            U_rog_TF = set_zero(f['rogowski_coils']['rog_TF']['data'][:])
            U_rog_CS = set_zero(f['rogowski_coils']['rog_CS']['data'][:])
            U_rog_PF1 = set_zero(f['rogowski_coils']['rog_PF1']['data'][:])
            U_rog_PF2 = set_zero(f['rogowski_coils']['rog_PF2']['data'][:])
            U_rog_PF2 = preprocess(U_rog_PF2)
            U_rog_PF3 = set_zero(f['rogowski_coils']['rog_PF3']['data'][:])
            U_rog_PF5 = set_zero(f['rogowski_coils']['rog_PF5']['data'][:])
            U_rog_int = set_zero(f['rogowski_coils']['rog_internal']['data'][:])/10

            U_rog_TF = np.interp(Time,Time_original,U_rog_TF)
            U_rog_CS = np.interp(Time,Time_original,U_rog_CS)
            U_rog_PF1 = np.interp(Time,Time_original,U_rog_PF1)
            U_rog_PF2 = np.interp(Time,Time_original,U_rog_PF2)
            U_rog_PF3 = np.interp(Time,Time_original,U_rog_PF3)
            U_rog_int = np.interp(Time,Time_internal_rog,U_rog_int)


            U_rog_PF5 = np.interp(Time,Time_original,U_rog_PF5)

            synt_sig = 0.985*(RC_transform(Time,U_rog_TF,1,5e-5)*0.04 +  RC_transform(Time,U_rog_TF,1,2e-4)*0.395)
            synt_sig = synt_sig + 0.49*(RC_transform(Time,U_rog_CS,1,0.8e-4)*3.15 - RC_transform(Time,U_rog_CS,1,4.8e-4)*1.78)
            synt_sig = synt_sig - 0.27*(RC_transform(Time,U_rog_PF1,1,5.5e-4)*2.7 + RC_transform(Time,U_rog_PF1,1,5e-5)*1.35)
            synt_sig = synt_sig - (RC_transform(Time,U_rog_PF3,1,4.5e-4)*3.2 + RC_transform(Time,U_rog_PF3,1,15e-4)*0.45)*0.066
            synt_sig = synt_sig - 0.06*( RC_transform(Time,U_rog_PF5,1,60e-4)*0.5 + RC_transform(Time,U_rog_PF5,1,6e-4)*2.4)
            # Subtract parasitic from the internal Rogowski coil
            U_rog_int_filt = U_rog_int - synt_sig
            # Calculate plasma current (in Amperes)
            Ip = integrate(Time,U_rog_int_filt)*1.48e7*0.87
            return Time*1000, Ip/1000

        elif shot_id<3355:

            Time_LTR = f['rogowski_coils']['rog_TF']['time'][0:5000]/1000
            U_rog_TF = set_zero(f['rogowski_coils']['rog_TF']['data'][0:5000])/4.89
            U_rog_CS = set_zero(f['rogowski_coils']['rog_CS']['data'][0:5000])/10.48
            U_rog_PF1 = set_zero(f['rogowski_coils']['rog_PF1']['data'][0:5000])/19.05
            U_rog_PF2 = set_zero(f['rogowski_coils']['rog_PF2']['data'][0:5000])/19.05
            U_rog_PF3 = set_zero(f['rogowski_coils']['rog_PF3']['data'][0:5000])/42.86
            U_rog_PF4 = set_zero(f['rogowski_coils']['rog_PF4']['data'][0:5000])/42.86
            U_rog_PF5 = set_zero(f['rogowski_coils']['rog_PF5']['data'][0:5000])/32.14
            U_rog_PF6 = set_zero(f['rogowski_coils']['rog_PF6']['data'][0:5000])/32.14
            U_rog_int = set_zero(f['rogowski_coils']['rog_internal']['data'][0:5000])/10

            U_rog_TF = np.interp(Time,Time_LTR,U_rog_TF)
            U_rog_CS = np.interp(Time,Time_LTR,U_rog_CS)
            U_rog_PF1 = np.interp(Time,Time_LTR,U_rog_PF1)
            U_rog_PF2 = np.interp(Time,Time_LTR,U_rog_PF2)
            U_rog_PF3 = np.interp(Time,Time_LTR,U_rog_PF3)
            U_rog_PF4 = np.interp(Time,Time_LTR,U_rog_PF4)
            U_rog_PF5 = np.interp(Time,Time_LTR,U_rog_PF5)
            U_rog_PF6 = np.interp(Time,Time_LTR,U_rog_PF6)
            U_rog_int = np.interp(Time,Time_LTR,U_rog_int)


            synt_sig = 1.4*(RC_transform(Time,U_rog_TF,1,6e-5)*0.07 +  RC_transform(Time,U_rog_TF,1,1.7e-4)*0.285)
            synt_sig = synt_sig + 0.46*(RC_transform(Time,U_rog_CS,1,0.8e-4)*3.14- RC_transform(Time,U_rog_CS,1,4.8e-4)*2.45
                                    - RC_transform(Time,U_rog_CS,1,4e-3)*0.08)
            synt_sig = synt_sig - 4.3*RC_transform(Time,U_rog_PF1,1,3.5e-4)
            synt_sig = synt_sig + 0.6*RC_transform(Time,U_rog_PF2,1,2.5e-4)
            synt_sig = synt_sig - 1.35*(2.8*RC_transform(Time,U_rog_PF3,1,3.1e-4) + 1.2*RC_transform(Time,U_rog_PF3,1,1e-3))
            synt_sig = synt_sig + 0.8*RC_transform(Time,U_rog_PF4,1,2.1e-4) - 0.22*RC_transform(Time,U_rog_PF4,1,8e-4)
            synt_sig = synt_sig - 1.44*(RC_transform(Time,U_rog_PF5,1,3.2e-4)+0.9*RC_transform(Time,U_rog_PF5,1,9e-4))
            synt_sig = synt_sig + 1.3*(0.37*RC_transform(Time,U_rog_PF6,1,1.5e-4) - 0.4*RC_transform(Time,U_rog_PF6,1,7e-4))

            U_rog_int_filt = U_rog_int - synt_sig

            Ip = integrate(Time,U_rog_int_filt)*1.48e7*0.91
            Ip = Ip-Ip[300]
            return Time*1000, Ip/1000

        else:
            Time_LTR = f['rogowski_coils']['rog_TF']['time'][0:5000]/1000
            U_rog_int = -set_zero(f['rogowski_coils']['rog_internal']['data'][0:5000])
            U_rog_int = np.interp(Time,Time_LTR,U_rog_int)
            Ip=integrate(Time, U_rog_int)*2.8e3
            return Time*1000, Ip

    except Exception as e:
        print(e)
        return np.array([]), np.array([])

def obtener_corriente_maxima(shot_id):
    tiempo, corriente_plasma = obtener_corriente_plasma(shot_id)
    try:
        return np.max(corriente_plasma)
    except:
        return 0

def obtener_tiempos_plasma(shot_id) -> tuple[np.float64,np.float64]:
    """
    Entrega el tiempo de inicio del plasma y el final basado en la
    emisión Ha
    """
    ruta_shot = ruta + str(shot_id) + 'MD.nxs'
    with h5py.File(ruta_shot, "r") as f:
        t = f['spectroscopy']['visible_emission']['time'][0:200000]*1e-3
        Ha = f['spectroscopy']['visible_emission']['data'][0:200000]

        Ha = set_zero(Ha)
        Ha = -signal.medfilt(Ha,501)

        i = 0
        while (i < len(t)):

            if (Ha[i] > 0.04):
                t_pl_start = t[i] - 3e-4
                break
            i+=1
        j =  len(t) -1
        while (j > i):
            if (Ha[j] > 0.04):
                t_pl_end = t[j] + 2e-4
                break
            j-=1
        return t_pl_start*1000, t_pl_end*1000

def obtener_duracion_plasma(shot_id, level_percent: float = 3.0, start_time: float = 4.0, stop_time: float = 18.0) -> np.float64:
    """
    Returns the discharge duration in ms based on Ha emission data / Возвращает длительность разряда в мс на основе данных Ha эмиссии

    Algorithm:
    1. Read time (s) and signal.
    2. Time cropping from 5 to 16 ms.
    3. Absolute signal value (abs).
    4. Subtract the linear oscillation along the boundaries of the cropped interval.
    5. Smoothing (Savitsky-Golay filter: window 300, polyorder 3).
    6. Find the intersection of levels (level_percent) from the maximum.

    Args:
        level_percent: float, level for duration determination
        start_time, stop_time: times to cut halpha array, in ms
    Returns:
        np.float64: plasma duration in ms
    """
    with h5py.File(f"{shot_id}MD.nxs", "r") as f:
      t = f['spectroscopy']['visible_emission']['time'][0:200000] * 1e-3  # секунды
      Ha = f['spectroscopy']['visible_emission']['data'][0:200000].astype(float)

      # to ms
      t_ms = t * 1000

      # cut signal
      mask = (t_ms >= start_time) & (t_ms <= stop_time)
      t_cut = t[mask]
      Ha_cut = Ha[mask]
      Ha_abs = np.abs(Ha_cut)
      if len(Ha_cut) == 0:
          return 0.0

      # remove background linearly
      val_start = Ha_abs[0]
      val_end   = Ha_abs[-1]
      t_start_sec = t_cut[0]
      t_end_sec   = t_cut[-1]

      a = (val_end - val_start) / (t_end_sec - t_start_sec)
      b = val_start - a * t_start_sec
      Ha_detrend = Ha_abs - (a * t_cut + b)

      # smooth
      window = min(200, len(Ha_detrend) - 1)
      if window % 2 == 0:
          window -= 1   # окно должно быть нечётным
      if window >= 5:
          Ha_smooth = savgol_filter(Ha_detrend, window_length=window, polyorder=3)

      # max
      peak = np.max(Ha_smooth)
      if peak <= 0:
          return 0.0

      threshold = (level_percent / 100.0) * peak

      # start
      start_idx = None
      for i in range(len(t_cut)-1):
          if Ha_smooth[i] <= threshold and Ha_smooth[i+1] > threshold:
              t_start = t_cut[i] + (threshold - Ha_smooth[i]) / (Ha_smooth[i+1] - Ha_smooth[i]) * (t_cut[i+1] - t_cut[i])
              start_idx = i
              break
      if start_idx is None:
          return 0.0

      # stop
      end_idx = None
      for i in range(len(t_cut)-1, start_idx, -1):
          if Ha_smooth[i-1] > threshold and Ha_smooth[i] <= threshold:
              t_end = t_cut[i-1] + (threshold - Ha_smooth[i-1]) / (Ha_smooth[i] - Ha_smooth[i-1]) * (t_cut[i] - t_cut[i-1])
              end_idx = i
              break
      if end_idx is None:
          t_end = t_cut[-1]
      return (t_end - t_start) * 1000.0

def get_emission(shot_id) -> tuple[np.ndarray,np.ndarray]:
    """
    Returns the plasma emission dynamics over time, measured by a fast photodiode
    (primarily visible range) / Возвращает динамику излучения плазмы во времени, измеренную быстрым фотодиодом
    (преимущественно видимый диапазон)

    Args:

    Returns:
        tuple[np.ndarray,np.ndarray]: time in ms, signal in arbitrary units / время в мс, сигнал в условных единицах
    """
    ruta_shot = ruta + str(shot_id) + "MD.nxs"
    with h5py.File(ruta_shot, "r") as f:
        try:
            time = f['spectroscopy']['visible_emission']['time'][:]
            inten = f['spectroscopy']['visible_emission']['data'][:]
            return time, abs(inten)

        except:
            return np.array([]), np.array([])

def get_emission_spectrum(shot_id) -> tuple[np.ndarray,np.ndarray]:
    """
    Returns the time-integrated overview spectrum from the OceanFX spectrometer / Возвращает интегрированный по времени обзорный спектр с спектрометра OceanFX

    Args:

    Returns:
        tuple[np.ndarray,np.ndarray]: wavelength in nm, number of samples per spectrometer channel / длина волны в нм, количество отсчётов на канале спектрометра
    """
    f = h5py.File(f"{shot_id}MD.nxs", "r")
    try:
        wavelengths_OceanFX = f['spectroscopy']['Oceanfx']['Wavelength'][:]
        intensities_OceanFX = f['spectroscopy']['Oceanfx']['CleanI'][:]
        return wavelengths_OceanFX, intensities_OceanFX

    except:
        return np.array([]), np.array([])

def get_torfield(shot_id) -> tuple[np.ndarray,np.ndarray]:
    """
    Returns the toroidal field in mT / Возвращает тороидальное поле в мТл

    Args:

    Returns:
        tuple[np.ndarray,np.ndarray]: time in ms, toroidal field at radius ??? in mT / время в мс, тороидальное поле на радиусе ??? в мТл
    """
    ruta_shot = ruta + str(shot_id) + 'MD.nxs'
    with h5py.File(ruta_shot, "r") as f:
        try:
            Time = f['rogowski_coils']['rog_TF']['time'][:][0:5000]/1000
            U_rog_TF = set_zero(f['rogowski_coils']['rog_TF']['data'][:][0:5000])/4.89
            B_phi = 9.6e-3*integrate(Time,U_rog_TF)*3.92e6
            return Time*1000, B_phi

        except:
            return np.array([]), np.array([])

def obtener_campo_toroidal_maximo(shot_id):
    tiempo, campo_toroidal = get_torfield(shot_id)
    try:
        return np.max(campo_toroidal)
    except:
        return 0

def get_pol_coils_current(shot_id, coil_num : int = 1):
    """
    FUNCIONA SOLO PARA SHOTS NUEVOS, HAY QUE HACER UNA NUEVA FUNCIÓN PARA SHOTS VIEJOS
    Returns the current in the poloidal coil / Возвращает ток в полоидальной катушке

    Args:

    Returns:
        tuple[np.ndarray,np.ndarray]: time in ms, current in kA / время в мс, ток в кА
    """
    ruta_shot = ruta + str(shot_id) + 'MD.nxs'
    with h5py.File(ruta_shot, "r") as f:
        try:

            if not isinstance(coil_num, int) or coil_num<1 or coil_num>6:
                return np.array([]), np.array([])

            amplifier_coeffs = [19.05, 19.05, 42.86, 42.86, 32.14, 32.14]

            Time = f['rogowski_coils'][f'rog_PF{coil_num}']['time'][:][0:5000]/1000
            U_rog_PF = set_zero(f['rogowski_coils'][f'rog_PF{coil_num}']['data'][:][0:5000])/(amplifier_coeffs[coil_num-1])
            I_PF = integrate(Time,U_rog_PF)*6.23e6

            return Time*1000, I_PF/1000

        except:
            return np.array([]), np.array([])

def get_inductor_current(shot_id):
    """Returns the current in the central solenoid"""
    ruta_shot = ruta + str(shot_id) + 'MD.nxs'
    try:
        with h5py.File(ruta_shot, "r") as f: # BUG ARREGLADO
            Time = f['rogowski_coils']['rog_CS']['time'][:][0:5000]/1000
            U_rog_CS = set_zero(f['rogowski_coils']['rog_CS']['data'][:][0:5000])/10.48
            I_CS = 6.3e6 * integrate(Time, U_rog_CS)
            return Time * 1000, I_CS / 1000
    except Exception:
        return np.array([]), np.array([])

def get_voltage_loop(shot_id, loop_num: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Returns the signal from the voltage loop on the pass."""
    if not isinstance(loop_num, int) or loop_num < 1 or loop_num > 15:
        return np.array([]), np.array([])
    
    ruta_shot = ruta + str(shot_id) + "MD.nxs"
    try:
        with h5py.File(ruta_shot, "r") as f:
            Time_LTR = f['voltage_loops'][f'VL{loop_num}']['time'][:]
            VL = set_zero(f['voltage_loops'][f'VL{loop_num}']['data'][:])
            return Time_LTR, VL
    except Exception:
        return np.array([]), np.array([])

def get_comment(shot_id):
    try:
        with h5py.File(f"{shot_id}MD.nxs", "r") as f:
            return f['META']['Main']['Description'][()].decode('utf-8')
    except Exception:
        return ''

def f_1(kappa, delta):
    return ( 1 + kappa**2 * (1 + 2*delta**2 - 1.2*delta**3) ) / 2

def f_2(R, a):
    A = R / a
    return (1.17 - 0.65 / A) / (1 - A**(-2))**2

def calcular_qa(shot_id):

    a = 0.10 # calculamos con el radio menor efectivo del plasma
    R = 0.25
    kappa = 1.7
    delta = 0

    # 1. Obtener las señales originales
    time_Ip, data_Ip = obtener_corriente_plasma(shot_id)
    time_Bt, data_Bt = get_torfield(shot_id)

    # 2. Sincronización temporal (Interpolación)
    # Evaluamos los datos de Bt en los instantes de tiempo exactos de Ip
    Bt_teslas_sincronizado = np.interp(time_Ip, time_Bt, data_Bt) / 1000

    # 3. Conversión de unidades (data_Ip a MegaAmperes)
    Ip_Ma = data_Ip / 1000

    # 4. Preparar el arreglo y la máscara (Ahora todo tiene tamaño 1000)
    q_a_array = np.full_like(time_Ip, np.nan)
    mascara_plasma = Ip_Ma > 0.0001

    # 5. Cálculo vectorizado
    q_a_array[mascara_plasma] = (5 * a**2 * Bt_teslas_sincronizado[mascara_plasma] * f_1(kappa, delta) * f_2(R, a)) / (R * Ip_Ma[mascara_plasma])

    return time_Ip, q_a_array

def obtener_capacitor_CS(shot_id):
  try:
      with h5py.File(f"{shot_id}MD.nxs", "r") as f:
          return f["PowSync"]["HV"]["HV:ch1"][()]
  except Exception:
        return ''

def fast_valve_duration(shot_id):
  try:
      with h5py.File(f"{shot_id}MD.nxs", "r") as f:
          return f["Vacuum"]["Pressure_fastValve"]['duration1'][()].decode('utf-8')
  except Exception:
        return ''
  
def filter_mirnov(shot_id, mirnov_num):
  mirnov = [1, 4, 6, 8]
  desfase_ms = 1.93 # Inicialmente 2
  shot_vacuum = 4261
  ruta_shot = ruta + str(shot_id) + 'MD.nxs'
  ruta_shot_vac = ruta + str(shot_vacuum) + 'MD.nxs'

  with h5py.File(ruta_shot, 'r') as f:
      with h5py.File(ruta_shot_vac, 'r') as g:
        tiempo = f["magnetic_probes"][f"MP{mirnov[mirnov_num]}"]["time"][:] + desfase_ms
        data = f["magnetic_probes"][f"MP{mirnov[mirnov_num]}"]["data"][:]
        data_vacuum = g["magnetic_probes"][f"MP{mirnov[mirnov_num]}"]["data"][:]
        data_filtered = data - data_vacuum

        return tiempo, data_filtered
      
def calcular_correlacion_mirnov(shot_id, bobina_ref, bobina_tar, t_inicio, t_fin, ventana_suavizado=10, max_lag=50, polaridad_tar=1):
    """
    Calcula la correlación cruzada de Pearson con retraso temporal entre dos bobinas de Mirnov.

    Parámetros físicos clave:
    - ventana_suavizado: Número de puntos para la media móvil (10 es el estándar referenciado en la tesis).
    - polaridad_tar: Ingresar -1 si la bobina objetivo tiene la fase invertida (ej. la bobina roja).
    """

    # 1. Cargar datos
    tiempo_mpref, senal_mpref = filter_mirnov(shot_id, bobina_ref)
    tiempo_mptar, senal_mptar = filter_mirnov(shot_id, bobina_tar)

    dt = np.mean(np.diff(tiempo_mpref))

    # 2. Corrección Física: Remover Offset DC (usando los primeros 1000 puntos de ruido de fondo)
    offset_ref = np.mean(senal_mpref[:1000])
    offset_tar = np.mean(senal_mptar[:1000])

    senal_mpref = senal_mpref - offset_ref
    senal_mptar = senal_mptar - offset_tar

    # 3. Corrección Física: Polaridad
    # Invierte matemáticamente la señal si se detectó un error geométrico en el hardware
    senal_mptar = senal_mptar * polaridad_tar

    # Crear DataFrames para manipular fácilmente las series de tiempo
    df_ref = pd.DataFrame({"tiempo": tiempo_mpref, "senal": senal_mpref})
    df_tar = pd.DataFrame({"tiempo": tiempo_mptar, "senal": senal_mptar})

    # 4. Recortar al intervalo de interés (Asegurando unidades consistentes para ambas)
    mask_ref = (df_ref["tiempo"] >= t_inicio) & (df_ref["tiempo"] <= t_fin)
    mask_tar = (df_tar["tiempo"] >= t_inicio) & (df_tar["tiempo"] <= t_fin)

    df_ref_cut = df_ref[mask_ref].copy()
    df_tar_cut = df_tar[mask_tar].copy()

    # 5. Aplicar media móvil (Filtra la turbulencia > 5kHz para dejar expuesto el modo MHD)
    df_ref_cut["senal_smooth"] = df_ref_cut["senal"].rolling(window=ventana_suavizado, center=True).mean()
    df_tar_cut["senal_smooth"] = df_tar_cut["senal"].rolling(window=ventana_suavizado, center=True).mean()

    # Limpiar NaN generados en los bordes por la función rolling
    df_clean = pd.DataFrame({
        "ref": df_ref_cut["senal_smooth"].values,
        "tar": df_tar_cut["senal_smooth"].values
    }).dropna()

    ref_arr = df_clean["ref"].to_numpy()
    tar_arr = df_clean["tar"].to_numpy()

    # 🚨 CONTROL DE SEGURIDAD 1: Verificar si tenemos suficientes datos iniciales
    n_puntos = len(ref_arr)
    if n_puntos < 2:
        raise ValueError(f"No hay suficientes datos en el intervalo ({t_inicio}, {t_fin}). "
                         f"El filtro dejó solo {n_puntos} puntos. Revisa las unidades de tiempo.")

    # 🚨 CONTROL DE SEGURIDAD 2: Limitar el max_lag dinámicamente si es muy grande
    if max_lag >= n_puntos - 2:
        max_lag = n_puntos - 5
        print(f"⚠️ Alerta: max_lag era muy grande para este intervalo. Ajustado automáticamente a {max_lag}")

    # 6. Cálculo de desfases (Extracción de la fase del modo de rotación)
    lags = np.arange(-max_lag, max_lag + 1)
    p_xy = []
    time_lags = lags * dt

    for L in lags:
        if L < 0:
            x = ref_arr[:L]
            y = tar_arr[-L:]
        elif L > 0:
            x = ref_arr[L:]
            y = tar_arr[:-L]
        else:
            x = ref_arr
            y = tar_arr

        # Ejecutar pearsonr de forma segura
        r, _ = pearsonr(x, y)
        p_xy.append(r)

    return time_lags, np.array(p_xy)

# Falta el procesamiento del beta.

def get_diamagnetism(shot_id, t_inicio, t_final) -> tuple:
    """
    Extrae y calcula la beta poloidal, la beta toroidal y el límite de Troyon
    para el flat-top del MEPhIST-0, incluyendo la gráfica termodinámica.
    """
    mu0 = 4 * np.pi * 1e-7  # Permeabilidad del vacío [H/m]
    a = 0.13                # Radio menor de la cámara de vacío [m]
    a_plasma = 0.1          # Radio menor efectivo del plasma (limiter) [m]
    R_0 = 0.25              # Radio mayor del toroide [m]
    ruta_shot = ruta + str(shot_id) + 'MD.nxs'
    try:
        with h5py.File(ruta_shot, "r") as f:

            Time_full = np.linspace(0, 21e-3, 3000)
            mask_flattop = (Time_full >= t_inicio * 10**-3) & (Time_full <= t_final*10**-3)
            Time_cut = Time_full[mask_flattop]

            time_Ip, data_ip_raw = obtener_corriente_plasma(shot_id)
            data_ip_min = np.nanmin(data_ip_raw)
            idx_min = np.argmin(data_ip_raw)
            data_ip = data_ip_raw - data_ip_min
            data_ip[:idx_min] = 0
            current_Ip_raw = data_ip

            time_U, U_loop_raw = get_U_loop(shot_id) 
            Time_tor, B_t_raw = get_torfield(shot_id)

            # Interpolación
            I_p = np.interp(Time_cut * 1000, time_Ip, current_Ip_raw) * 1000  # de kA a Amperes
            U_loop = np.interp(Time_cut * 1000, time_U, U_loop_raw)           # Voltios
            B_t = np.interp(Time_cut * 1000, Time_tor, B_t_raw) / 1000        # de mT a Teslas
            time_DL = f['diamagnetic_loops']['DL2']['time'][:][0:5000] + 0.03
            DL2_raw = f['diamagnetic_loops']['DL2']['data'][:][0:5000]
            DL2_interp = np.interp(Time_cut * 1000, time_DL, DL2_raw)

            time_tor_rog = f['rogowski_coils']['rog_TF']['time'][:][0:5000]
            tor_rog_raw = f['rogowski_coils']['rog_TF']['data'][:][0:5000]
            tor_rog_interp = np.interp(Time_cut * 1000, time_tor_rog, tor_rog_raw)

            # Compensación
            tau = 200e-6
            tor_delay = chamber_delay(Time_cut, tor_rog_interp, tau)
            diff_signal = (DL2_interp * 0.91) - tor_delay

            factor_flujo = 184 * np.pi * (a**2) * 1e-3
            dPhi_dt = diff_signal * factor_flujo
            delta_phi = cumulative_trapezoid(dPhi_dt, Time_cut, initial=0)
            W_th = (4 * np.pi * R_0 / mu0) * delta_phi * B_t
            V_p = 2 * (np.pi**2) * R_0 * (a_plasma**2)
            p_aver = W_th / (1.5 * V_p)
            B_pa = (mu0 * I_p) / (2 * np.pi * a_plasma)
            beta_pol = (2 * mu0 * p_aver) / (B_pa**2)
            beta_tor = beta_pol * (B_pa / B_t)**2
            beta_N = 3.5
            I_p_MA = I_p / 1e6  # Conversión a Mega-Amperios
            beta_max = (beta_N/100)* (I_p_MA) / (a_plasma * B_t)
            tiempo_ms = Time_cut * 1000
            P_OH = I_p * U_loop
            tau_E = np.divide(W_th, P_OH, out=np.zeros_like(W_th), where=P_OH!=0)

            return tiempo_ms, I_p, B_t, beta_pol, beta_tor, beta_max, tau_E, W_th, P_OH

    except Exception as e:
        print(f"Error al procesar {shot_id}: {e}")
        return [np.array([]) for _ in range(9)]
    
def hacer_espectrograma_mejorado(tiempo, señal, nperseg=512, fmin_contraste=1, fmax_contraste=50, tmin_contraste=6.0, tmax_contraste=12.0):
    """
    Calcula el espectrograma de una señal.
    """
    noverlap = (3 * nperseg) // 4
    dt = np.mean(np.diff(tiempo))
    fs = 1 / dt
    tseg = nperseg/fs
    frel = 1 / tseg
    f, t_rel, Sxx = spectrogram(
        señal, fs, nperseg=nperseg, noverlap=noverlap, window="hann", mode="magnitude", scaling="spectrum", nfft = 2 * nperseg
    )
    t_real = t_rel + tiempo[0]
    f_mask = (f > fmin_contraste)
    t_mask = (t_real >= tmin_contraste) & (t_real <= tmax_contraste)
    if np.any(f_mask) and np.any(t_mask):
        Sxx_estable = Sxx[np.ix_(f_mask, t_mask)]
        vmax = np.percentile(Sxx_estable, 98)
    else:
        vmax = np.percentile(Sxx, 98)

    return t_real, f, Sxx, vmax ,tseg, frel

def calcular_espectro(ys, framerate, power=False):
    n = len(ys)
    d = 1 / framerate
    h_complex = np.fft.rfft(ys)
    freqs = np.fft.rfftfreq(n, d)
    amplitudes = np.abs(h_complex)
    if power:
        amplitudes = np.abs(h_complex) ** 2

    return freqs, amplitudes

def integrar_potencias(ys, framerate):
    frecuencias, potencia = calcular_espectro(ys, framerate, power=True)
    cs = np.cumsum(potencia)
    cs /= cs[-1]
    return frecuencias, cs





