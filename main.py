import pandas as pd
import os
from src.preprocessing import load_wesad_pool, load_swell_behavior_pool, fuse_datasets_synthetic
from src.evaluation import run_comparative_evaluation

def main():
    # 1. Setup
    os.makedirs('./data/processed', exist_ok=True)
    print("🚀 Silent Guardian Pipeline Started")
    
    # 2. Load Physiology (WESAD)
    # Note: Use ['S2'] for testing. Use ['S2', 'S3', 'S4'...] for full run.
    try:  
        # physio_stress, physio_base = load_wesad_pool(subjects=['S2'])
        subjects = [
        'S2','S3','S4','S5','S6','S7','S8',
        'S9','S10','S11','S13','S14','S15','S16','S17']
        physio_stress, physio_base = load_wesad_pool(subjects=subjects)

        if physio_stress.empty or physio_base.empty:
            print("❌ Error: WESAD pool is empty. Check your .pkl files.")
            return
    except Exception as e:
        print(f"❌ Critical WESAD Error: {e}")
        return

    # 3. Load Behavior (SWELL)
    # Using 'len(physio_stress)' to ensure we generate enough samples to match
    n_samples_needed = max(len(physio_stress), len(physio_base)) + 100
    behave_stress, behave_base = load_swell_behavior_pool(n_samples=n_samples_needed)

    # 4. Execute Fusion
    df_final = fuse_datasets_synthetic(physio_stress, physio_base, behave_stress, behave_base)
    
    # 5. Save Artifacts
    output_path = './data/processed/silent_guardian_fused.csv'
    df_final.to_csv(output_path, index=False)
    print(f"✅ Data Fused & Saved: {len(df_final)} rows.")
    
    # 6. Run Automatic Evaluation
    run_comparative_evaluation(output_path)

if __name__ == "__main__":
    main()