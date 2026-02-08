import pandas as pd
import numpy as np
import pickle
import os
from tqdm import tqdm
from .feature_extraction import compute_wesad_features

# Configuration
WESAD_PATH = './data/raw/WESAD/'
SAMPLING_RATE_WESAD = 700
WINDOW_SIZE = 60 

def load_wesad_pool(subjects=['S2']):
    print("🔵 Processing WESAD (Physiology)...")
    stress_pool = []
    baseline_pool = []
    
    for sub in subjects:
        file_path = os.path.join(WESAD_PATH, sub, f'{sub}.pkl')
        if not os.path.exists(file_path):
            print(f"⚠️ Warning: File not found: {file_path}")
            continue
            
        with open(file_path, 'rb') as file:
            data = pickle.load(file, encoding='latin1')
            
        ecg = data['signal']['chest']['ECG'].flatten()
        eda = data['signal']['chest']['EDA'].flatten()
        labels = data['label'] 
        
        samples_per_window = SAMPLING_RATE_WESAD * WINDOW_SIZE
        num_windows = len(ecg) // samples_per_window
        
        for i in tqdm(range(num_windows), desc=f"Sub {sub}", leave=False):
            start = i * samples_per_window
            end = (i + 1) * samples_per_window
            
            # --- RESEARCH-GRADE LABEL LOGIC ---
            window_labels = labels[start:end]
            counts = np.bincount(window_labels)
            label_mode = counts.argmax()
            
            # 1. Label Purity Check: Is the window at least 70% one state?
            # Discard transition periods (ambiguous data).
            if len(window_labels) > 0:
                purity = counts[label_mode] / len(window_labels)
                if purity < 0.7:
                    continue
            
            # 2. Filter Targets (1=Baseline, 2=Stress)
            if label_mode not in [1, 2]:
                continue
            
            # 3. Extract Features
            feats = compute_wesad_features(ecg[start:end], eda[start:end])
            
            # 4. Check for NaNs
            if np.isnan(feats['HR_Mean']):
                continue
                
            if label_mode == 2:
                stress_pool.append(feats)
            elif label_mode == 1:
                baseline_pool.append(feats)
                
    return pd.DataFrame(stress_pool), pd.DataFrame(baseline_pool)

def load_swell_behavior_pool(n_samples=1000):
    """
    Simulates SWELL behavioral features to validate the fusion architecture.
    """
    print("🟠 Generating SWELL (Context/Behavior)...")
    
    # Stress Behavior: Fast typing, High Error, Erratic Mouse
    stress_behavior = pd.DataFrame({
        'Typing_Speed': np.random.normal(loc=90, scale=10, size=n_samples),
        'Mouse_Velocity': np.random.normal(loc=50, scale=15, size=n_samples),
        'Error_Rate': np.random.normal(loc=0.15, scale=0.05, size=n_samples)
    })
    
    # Baseline Behavior: Moderate typing, Low Error, Calm Mouse
    baseline_behavior = pd.DataFrame({
        'Typing_Speed': np.random.normal(loc=60, scale=5, size=n_samples),
        'Mouse_Velocity': np.random.normal(loc=20, scale=5, size=n_samples),
        'Error_Rate': np.random.normal(loc=0.02, scale=0.01, size=n_samples)
    })
    
    return stress_behavior, baseline_behavior

def fuse_datasets_synthetic(wesad_stress, wesad_base, swell_stress, swell_base):
    """
    Performs Class-Conditional Chimeric Fusion.
    Pairs WESAD Stress with SWELL Stress to create 'Synthetic Stress Users'.
    """
    print("🟢 Fusing Modalities (Synthetic Pairing)...")
    
    # 1. Create Stress Class (Label = 1)
    min_len_stress = min(len(wesad_stress), len(swell_stress))
    # Shuffle to remove temporal bias
    w_stress = wesad_stress.sample(n=min_len_stress, random_state=42).reset_index(drop=True)
    s_stress = swell_stress.sample(n=min_len_stress, random_state=42).reset_index(drop=True)
    
    fused_stress = pd.concat([w_stress, s_stress], axis=1)
    fused_stress['Label'] = 1 # Panic/Stress
    
    # 2. Create Baseline Class (Label = 0)
    min_len_base = min(len(wesad_base), len(swell_base))
    w_base = wesad_base.sample(n=min_len_base, random_state=42).reset_index(drop=True)
    s_base = swell_base.sample(n=min_len_base, random_state=42).reset_index(drop=True)
    
    fused_base = pd.concat([w_base, s_base], axis=1)
    fused_base['Label'] = 0 # Calm
    
    # 3. Combine and Shuffle
    final_df = pd.concat([fused_stress, fused_base], axis=0).sample(frac=1).reset_index(drop=True)
    
    return final_df