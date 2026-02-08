import numpy as np
import neurokit2 as nk

def compute_wesad_features(ecg_signal, eda_signal, sampling_rate=700):
    """
    Extracts PURE PHYSIOLOGY from WESAD with Research-Grade Robustness.
    """
    features = {}
    
    # --- SAFETY CHECK: Signal Length ---
    # If window is too short (less than 10 seconds), return NaNs.
    if len(ecg_signal) < (sampling_rate * 10):
        return {
            'HR_Mean': np.nan, 'HRV_RMSSD': np.nan,
            'EDA_Mean': np.nan, 'EDA_Std': np.nan
        }

    # --- ECG Pipeline ---
    try:
        # 1. Clean & Peak Detection
        ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=sampling_rate)
        _, rpeaks = nk.ecg_peaks(ecg_cleaned, sampling_rate=sampling_rate)
        
        # 2. Compute HRV (Time Domain)
        hrv = nk.hrv_time(rpeaks, sampling_rate=sampling_rate)
        
        # 3. CORRECTED HR CALCULATION (MeanNN -> BPM)
        mean_nn = hrv['HRV_MeanNN'].values[0]
        
        if np.isnan(mean_nn) or mean_nn <= 0:
             features['HR_Mean'] = np.nan
        else:
             features['HR_Mean'] = 60000 / mean_nn
             
        features['HRV_RMSSD'] = hrv['HRV_RMSSD'].values[0]
        
    except Exception:
        # If signal is too noisy or peaks cannot be found
        features['HR_Mean'] = np.nan
        features['HRV_RMSSD'] = np.nan

    # --- EDA Pipeline ---
    try:
        features['EDA_Mean'] = np.mean(eda_signal)
        features['EDA_Std'] = np.std(eda_signal)
    except Exception:
        features['EDA_Mean'] = np.nan
        features['EDA_Std'] = np.nan
        
    return features