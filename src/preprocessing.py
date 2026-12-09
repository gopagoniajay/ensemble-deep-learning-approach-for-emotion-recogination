import numpy as np
from scipy import signal


def _bandpass_filter(x, lowcut, highcut, fs, order=4):
    sos = signal.butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _lowpass_filter(x, cutoff, fs, order=4):
    sos = signal.butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _extract_hr_series(ecg_700, target_len, target_fs=32):
    """
    Extract instantaneous heart rate (BPM) strictly from chest ECG (700 Hz)
    using QRS-bandpass peak detection and linear interpolation to 32 Hz.
    """
    qrs = _bandpass_filter(ecg_700, lowcut=5.0, highcut=15.0, fs=700.0, order=3)
    prom = max(1e-4, float(np.percentile(np.abs(qrs), 95)) * 0.45)
    peaks, _ = signal.find_peaks(qrs, distance=int(0.32 * 700), prominence=prom)

    t_target = np.arange(target_len, dtype=np.float64) / float(target_fs)
    if len(peaks) < 3:
        return np.full(target_len, 75.0, dtype=np.float32)

    rr = np.diff(peaks) / 700.0
    hr_pts = np.clip(60.0 / np.maximum(rr, 0.25), 40.0, 180.0)
    t_hr = (peaks[:-1] + peaks[1:]) / 2.0 / 700.0
    hr_interp = np.interp(t_target, t_hr, hr_pts)
    # Light 1.5s smoothing to suppress single-beat jitter
    hr_smooth = _lowpass_filter(hr_interp, cutoff=0.5, fs=float(target_fs), order=2)
    return np.clip(hr_smooth, 40.0, 180.0).astype(np.float32)


def preprocess_signals(data, target_fs=32):
    """
    Extract, filter, and synchronize 4 physiological channels strictly from
    chest ECG (700 Hz) and wrist EDA (4 Hz) at `target_fs` (32 Hz):
      ch0: Bandpass ECG (0.5-15 Hz)
      ch1: Instantaneous Heart Rate (BPM, derived from ECG R-peaks)
      ch2: Low-pass Wrist EDA (<1.5 Hz, tonic + phasic)
      ch3: Phasic Wrist EDA (0.05-1.5 Hz bandpass, DC-offset invariant)
    Scaling is deferred to training folds to prevent any data leakage.
    """
    ecg_raw = data["signal"]["chest"]["ECG"].flatten().astype(np.float64)
    eda_raw = data["signal"]["wrist"]["EDA"].flatten().astype(np.float64)
    labels_700 = data["label"].flatten().astype(np.int64)

    ecg_filt = _bandpass_filter(ecg_raw, lowcut=0.5, highcut=15.0, fs=700.0, order=4)
    eda_lp = _lowpass_filter(eda_raw, cutoff=1.5, fs=4.0, order=4)
    eda_phasic_4 = _bandpass_filter(eda_raw, lowcut=0.05, highcut=1.5, fs=4.0, order=3)

    if target_fs == 32:
        ecg_32 = signal.resample_poly(ecg_filt, up=8, down=175)
        eda_32 = signal.resample_poly(eda_lp, up=8, down=1)
        eda_ph_32 = signal.resample_poly(eda_phasic_4, up=8, down=1)
    else:
        n_target = int(round(len(labels_700) * target_fs / 700.0))
        ecg_32 = signal.resample(ecg_filt, n_target)
        eda_32 = signal.resample(eda_lp, n_target)
        eda_ph_32 = signal.resample(eda_phasic_4, n_target)

    min_len = min(len(ecg_32), len(eda_32), len(eda_ph_32))
    ecg_32 = ecg_32[:min_len]
    eda_32 = eda_32[:min_len]
    eda_ph_32 = eda_ph_32[:min_len]
    hr_32 = _extract_hr_series(ecg_raw, target_len=min_len, target_fs=target_fs)

    label_indices = np.round(np.arange(min_len) * (700.0 / target_fs)).astype(np.int64)
    label_indices = np.clip(label_indices, 0, len(labels_700) - 1)
    labels_32 = labels_700[label_indices]

    features = np.stack([ecg_32, hr_32, eda_32, eda_ph_32], axis=1).astype(np.float32)
    return features, labels_32


def create_gpu_tensors(features, labels, subject_id=None, window_size=320, step_size=160):
    """
    Slice synchronized 32 Hz signals into 10-second (320-sample) pure single-class windows.
    """
    X, y, subjects, starts = [], [], [], []
    n_samples = len(features)

    for i in range(0, n_samples - window_size + 1, step_size):
        window_labels = labels[i : i + window_size]
        first_label = int(window_labels[0])
        if first_label in (1, 2, 3) and np.all(window_labels == first_label):
            X.append(features[i : i + window_size])
            y.append(first_label - 1)
            starts.append(i)
            if subject_id is not None:
                subjects.append(subject_id)

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.int64)
    starts_arr = np.array(starts, dtype=np.int64)

    if subject_id is not None:
        return X_arr, y_arr, np.array(subjects), starts_arr
    return X_arr, y_arr, starts_arr
