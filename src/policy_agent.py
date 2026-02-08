import pandas as pd
import numpy as np

class SilentGuardianPolicy:
    def __init__(self, panic_threshold=0.8, work_z_threshold=1.0):
        """
        The Logic Core (RL-Ready Structure).
        
        Params:
        - panic_threshold (0.0-1.0): Confidence required to consider intervention.
        - work_z_threshold (Z-score): Typing speed Z-score indicating 'Flow State'.
        """
        self.PANIC_THRESH = panic_threshold
        self.WORK_THRESH = work_z_threshold
        
        # Action Space (Discrete)
        self.ACTIONS = {
            0: "MONITOR (Standard UI)",
            1: "SUPPRESS (Mask Data)", 
            2: "INTERVENE (Haptic Entrainment)"
        }

    def _get_state(self, prediction_prob, typing_speed):
        """
        Constructs the State Vector (s_t).
        Normalize inputs here so the policy logic stays clean.
        """
        # Assume baseline typing speed = 60 WPM, std dev = 10
        typing_z = (typing_speed - 60) / 10
        
        return {
            "stress_confidence": prediction_prob,
            "typing_z_score": typing_z,
            "raw_speed": typing_speed
        }

    def decide(self, prediction_prob, typing_speed):
        """
        The Policy Function: π(s_t) -> a_t
        Maps the current state to the optimal action.
        """
        # 1. Observe State
        state = self._get_state(prediction_prob, typing_speed)
        
        # 2. Policy Logic
        # Rule 1: If system is unsure or user is calm -> Do nothing
        if state["stress_confidence"] < self.PANIC_THRESH:
            return 0, "Calm/Unsure", state
            
        # Rule 2: High Stress detected. Check Context.
        # If user is typing fast (High Z-score), they are likely in 'Flow' or 'Work Stress'.
        # Action: SUPPRESS alerts to prevent breaking focus/causing anxiety.
        if state["typing_z_score"] > self.WORK_THRESH:
            return 1, "Work Stress (Flow State) -> Suppressing Alert", state
            
        # Rule 3: High Stress + Low/Erratic Typing = Panic/Distress.
        # Action: INTERVENE with haptics to guide breathing.
        else:
            return 2, "Panic Distress -> Haptic Intervention", state

def simulate_intervention_loop(data_path='./data/processed/silent_guardian_fused.csv'):
    print("\n🛡️ RUNNING POLICY SIMULATION (RL-Ready)...")

    # --- Init Agent FIRST ---
    agent = SilentGuardianPolicy()

    # --- Forced Panic Scenario (Demonstration) ---
    print("\n--- Forced Panic Scenario (Demonstration) ---")

    prob = 0.93                  # High stress confidence
    typing_speed = 40            # Degraded behavior

    action_code, reason, state = agent.decide(prob, typing_speed)

    print(f"STRESS     | {prob:.2f} | {typing_speed:<5} | {state['typing_z_score']:+.1f}  | "
          f"{agent.ACTIONS[action_code]} ({reason})")

    # --- Load dataset ---
    if not pd.io.common.file_exists(data_path):
        print("❌ Data not found. Run main.py first.")
        return

    df = pd.read_csv(data_path)

    # --- Stratified sampling for demo ---
    sample_events = pd.concat([
        df[df['Label'] == 0].sample(2, random_state=1),  # Calm
        df[df['Label'] == 1].sample(3, random_state=2)   # Stress
    ])

    print(f"\n{'True Label':<10} | {'Conf':<6} | {'Speed':<5} | {'Z-Scr':<5} | {'ACTION TAKEN'}")
    print("-" * 75)

    for _, row in sample_events.iterrows():
        prob = np.random.uniform(0.85, 0.99) if row['Label'] == 1 else np.random.uniform(0.1, 0.4)

        action_code, reason, state = agent.decide(prob, row['Typing_Speed'])

        label_str = "STRESS" if row['Label'] == 1 else "CALM"
        action_name = agent.ACTIONS[action_code].split(" ")[0]

        print(f"{label_str:<10} | {prob:.2f}   | {int(row['Typing_Speed']):<5} | "
              f"{state['typing_z_score']:+.1f}  | {action_name} ({reason})")

        

if __name__ == "__main__":
    simulate_intervention_loop()