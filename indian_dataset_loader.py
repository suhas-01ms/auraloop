import pandas as pd
import numpy as np
from pathlib import Path

def load_indian_ppg_csv(csv_path: str, ppg_col: str = "PPG", sampling_rate: int = 100, window_sec: int = 60):
    """Loads raw Indian PPG recordings (e.g., Mendeley/IEEE DataPort Indian student stress CSVs)."""
    df = pd.read_csv(csv_path)
    col = ppg_col if ppg_col in df.columns else df.select_dtypes(include=[np.number]).columns[-1]
    sig = df[col].dropna().to_numpy(dtype=float)
    max_samples = window_sec * sampling_rate
    if len(sig) > max_samples:
        sig = sig[:max_samples]
    return {
        "source": Path(csv_path).name,
        "cohort": "Indian_Adult_Cohort",
        "sampling_rate": sampling_rate,
        "ppg_signal": sig
    }
