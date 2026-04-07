import pandas as pd
import numpy as np

def enhance_data():
    file_path = 'synthetic_ev_charging_sessions_final.csv'
    output_path = 'synthetic_ev_charging_sessions_final.csv'
    
    print(f"Reading {file_path}...")
    df = pd.read_csv(file_path)
    
    stations = df['StationId'].unique()
    print(f"Found {len(stations)} stations. Injecting variance...")
    
    # Create station-specific multipliers
    # Some stations will be high load (multipliers > 1), others low load (< 1)
    np.random.seed(42) # For reproducibility
    multipliers = {stn: np.random.uniform(0.5, 2.0) for stn in stations}
    
    # Apply multipliers to kWhTotal
    df['kWhTotal'] = df.apply(lambda row: row['kWhTotal'] * multipliers[row['StationId']], axis=1)
    
    # Add a bit of noise to further differentiate
    noise = np.random.normal(0, 2, len(df))
    df['kWhTotal'] = (df['kWhTotal'] + noise).clip(lower=1.0) # Ensure no negative/zero values
    
    print(f"Saving enhanced data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    enhance_data()
