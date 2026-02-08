import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

def run_comparative_evaluation(data_path='./data/processed/silent_guardian_fused.csv'):
    print("\n🔎 STARTING EVALUATION...")
    
    if not pd.io.common.file_exists(data_path):
        print(f"❌ Error: processed data not found at {data_path}")
        return

    # 1. Load Data
    df = pd.read_csv(data_path)
    
    # 2. Define Feature Sets (The Ablation Logic)
    feats_physio = ['HR_Mean', 'HRV_RMSSD', 'EDA_Mean', 'EDA_Std']
    feats_behav = ['Typing_Speed', 'Mouse_Velocity', 'Error_Rate']
    feats_fusion = feats_physio + feats_behav
    
    y = df['Label']
    
    # 3. Split
    # We use a single split for all models to ensure fair comparison
    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=0.3, stratify=y, random_state=42
    )
    
    results = {}
    
    # 4. Train & Evaluate Loop
    for name, features in [
        ('Physio-Only (Baseline)', feats_physio),
        ('Behavior-Only (Baseline)', feats_behav),
        ('Silent Guardian (Fusion)', feats_fusion)
    ]:
        print(f"   -> Training {name}...")
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Train on specific subset
        clf.fit(df_train[features], y_train)
        y_pred = clf.predict(df_test[features])
        
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'Precision': classification_report(y_test, y_pred, output_dict=True)['1']['precision']
        }

    # 5. Print Results Table
    print("\n" + "="*60)
    print(f"{'Model Architecture':<30} | {'Acc':<8} | {'F1':<8} | {'Prec':<8}")
    print("-" * 60)
    for name, m in results.items():
        print(f"{name:<30} | {m['Accuracy']:.4f}   | {m['F1-Score']:.4f}   | {m['Precision']:.4f}")
    print("="*60)
    print("Interpretation: Higher Precision in Fusion means fewer false alarms.")

if __name__ == "__main__":
    run_comparative_evaluation()