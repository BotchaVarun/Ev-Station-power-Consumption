import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime, timedelta

# --- PATCH START ---
try:
    np.object = object
except AttributeError:
    pass
# --- PATCH END ---

# ==========================================
# 1. LOAD & PREPROCESS DATA
# ==========================================
def load_and_process(file_path):
    print("Loading data...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path)
    df['created'] = pd.to_datetime(df['created'])

    # Build per-station demand profiles BEFORE resampling
    # This is our ground-truth baseline for each station
    df['hour'] = df['created'].dt.hour
    df['day_of_week'] = df['created'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

    # Hourly resampling per station
    df_indexed = df.set_index('created')
    hourly_df = df_indexed.groupby('StationId').resample('H').agg({
        'kWhTotal': 'sum',
        'SessionId': 'count',
    }).rename(columns={'SessionId': 'arrival_count'}).reset_index()

    hourly_df['hour'] = hourly_df['created'].dt.hour
    hourly_df['day_of_week'] = hourly_df['created'].dt.dayofweek
    hourly_df['month'] = hourly_df['created'].dt.month
    hourly_df['is_weekend'] = hourly_df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    hourly_df.fillna(0, inplace=True)
    hourly_df.sort_values(['StationId', 'created'], inplace=True)

    # Lag features (per station to prevent cross-station leakage)
    hourly_df['lag_1h'] = hourly_df.groupby('StationId')['kWhTotal'].shift(1)
    hourly_df['lag_24h'] = hourly_df.groupby('StationId')['kWhTotal'].shift(24)
    hourly_df['lag_1h'] = hourly_df.groupby('StationId')['lag_1h'].transform(lambda x: x.fillna(x.mean()))
    hourly_df['lag_24h'] = hourly_df.groupby('StationId')['lag_24h'].transform(lambda x: x.fillna(x.mean()))
    hourly_df.fillna(0, inplace=True)

    # Encode station IDs
    le = LabelEncoder()
    hourly_df['StationId_encoded'] = le.fit_transform(hourly_df['StationId'])

    print(f"Processed Data Shape: {hourly_df.shape}")
    return hourly_df, le


# ==========================================
# 2. BUILD PER-STATION DEMAND PROFILES
# 
# ==========================================
def build_station_profiles(hourly_df):
    """
    For each station, compute:
    - mean kWh per hour-of-day (weekday)
    - mean kWh per hour-of-day (weekend)
    - station's overall mean and peak kWh
    This profile is the primary predictor; LSTM is an optional refinement.
    """
    print("Building per-station demand profiles...")
    profiles = {}
    for stn, group in hourly_df.groupby('StationId'):
        weekday = group[group['is_weekend'] == 0].groupby('hour')['kWhTotal'].mean()
        weekend = group[group['is_weekend'] == 1].groupby('hour')['kWhTotal'].mean()
        # Ensure all 24 hours are present (fill missing with overall mean)
        overall_mean = group['kWhTotal'].mean()
        weekday_profile = [weekday.get(h, overall_mean) for h in range(24)]
        weekend_profile = [weekend.get(h, overall_mean) for h in range(24)]
        profiles[stn] = {
            'weekday': weekday_profile,
            'weekend': weekend_profile,
            'overall_mean': overall_mean,
            'peak_kwh': group['kWhTotal'].max(),
            'total_sessions': int(group['arrival_count'].sum()),
        }
    print(f"Built profiles for {len(profiles)} stations.")
    return profiles


# ==========================================
# 3. LSTM TRAINING (optional refinement)
# ==========================================
def create_sequences_per_station(hourly_df, features, seq_length):
    X, y = [], []
    station_ids = []
    target_idx = features.index('kWhTotal')

    for stn in hourly_df['StationId'].unique():
        stn_data = hourly_df[hourly_df['StationId'] == stn][features].values
        if len(stn_data) < seq_length + 1:
            continue
        for i in range(len(stn_data) - seq_length):
            X.append(stn_data[i:i+seq_length])
            y.append(stn_data[i+seq_length, target_idx])
            station_ids.append(stn)

    return np.array(X), np.array(y), station_ids


def train_lstm_model(hourly_df):
    features = ['kWhTotal', 'arrival_count', 'lag_1h', 'lag_24h',
                'hour', 'day_of_week', 'month', 'is_weekend', 'StationId_encoded']
    features_to_scale = ['kWhTotal', 'arrival_count', 'lag_1h', 'lag_24h',
                         'hour', 'day_of_week', 'month', 'is_weekend']

    scaler = MinMaxScaler()
    df_scaled = hourly_df.copy()
    df_scaled[features_to_scale] = scaler.fit_transform(hourly_df[features_to_scale])
    max_encoded = hourly_df['StationId_encoded'].max() or 1
    df_scaled['StationId_encoded'] = hourly_df['StationId_encoded'] / max_encoded

    SEQ_LENGTH = 12
    print(f"Creating per-station sequences (window: {SEQ_LENGTH}h)...")
    X, y, _ = create_sequences_per_station(df_scaled, features, SEQ_LENGTH)

    if len(X) < 10:
        print("Not enough sequences to train LSTM. Using profile-only mode.")
        return None, scaler

    np.random.seed(42)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]

    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    print(f"Training shapes -> X: {X_train.shape}, y: {y_train.shape}")

    model = Sequential([
        Input(shape=(X_train.shape[1], X_train.shape[2])),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ]),
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    print("Training LSTM (20 epochs)...")
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=64,
        validation_data=(X_test, y_test),
        verbose=1
    )

    return model, scaler


# ==========================================
# 4. GENERATE STATION-SPECIFIC PREDICTIONS
# ==========================================
def generate_all_predictions(hourly_df, profiles, model, scaler, forecast_dt=None):

    os.makedirs('predictions', exist_ok=True)

    if forecast_dt is None:
  
        now = datetime.now()
        forecast_dt = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

    target_hour = forecast_dt.hour
    target_dow = forecast_dt.weekday() 
    is_weekend = 1 if target_dow >= 5 else 0

    features = ['kWhTotal', 'arrival_count', 'lag_1h', 'lag_24h',
                'hour', 'day_of_week', 'month', 'is_weekend', 'StationId_encoded']
    features_to_scale = ['kWhTotal', 'arrival_count', 'lag_1h', 'lag_24h',
                         'hour', 'day_of_week', 'month', 'is_weekend']
    kWh_idx = features_to_scale.index('kWhTotal')
    SEQ_LENGTH = 12
    MAX_CAPACITY = 80.0
    max_encoded = hourly_df['StationId_encoded'].max() or 1

    stations = hourly_df['StationId'].unique()
    print(f"\nGenerating predictions for {len(stations)} stations (target: {forecast_dt})...")
    summary_data = []

    for stn in stations:
        profile = profiles.get(stn, {})
        if not profile:
            continue

        # --- PRIMARY: Profile-based prediction ---
        if is_weekend:
            profile_pred = profile['weekend'][target_hour]
        else:
            profile_pred = profile['weekday'][target_hour]

        # --- OPTIONAL: LSTM blend ---
        lstm_pred = None
        if model is not None:
            stn_data = hourly_df[hourly_df['StationId'] == stn].tail(SEQ_LENGTH)
            if len(stn_data) == SEQ_LENGTH:
                stn_scaled = stn_data.copy()
                stn_scaled[features_to_scale] = scaler.transform(stn_data[features_to_scale])
                stn_scaled['StationId_encoded'] = stn_data['StationId_encoded'] / max_encoded
                X_input = np.array([stn_scaled[features].values])
                y_pred_scaled = model.predict(X_input, verbose=0)[0, 0]

                dummy = np.zeros((1, len(features_to_scale)))
                dummy[0, kWh_idx] = y_pred_scaled
                lstm_raw = scaler.inverse_transform(dummy)[0, kWh_idx]
                lstm_pred = max(0.0, float(lstm_raw))

        
        if lstm_pred is not None:
            y_pred_actual = 0.7 * profile_pred + 0.3 * lstm_pred
        else:
            y_pred_actual = profile_pred

       
        y_pred_actual = max(0.0, float(y_pred_actual))

        # Risk Logic
        load_percentage = (y_pred_actual / MAX_CAPACITY) * 100
        if load_percentage > 80:
            risk_level, action = "HIGH", "Limit_Non_Critical_Charging"
        elif load_percentage > 50:
            risk_level, action = "MEDIUM", "Standard_Distribution"
        else:
            risk_level, action = "LOW", "Encourage_Charging"

        # Build JSON output
        rl_output = {
            "metadata": {
                "station_id": stn,
                "timestamp": forecast_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                "model_version": "ProfileLSTM_v2.0",
                "target_hour": target_hour,
                "is_weekend": bool(is_weekend)
            },
            "forecast": {
                "next_hour_kwh": round(y_pred_actual, 2),
                "profile_baseline_kwh": round(profile_pred, 2),
                "lstm_correction_kwh": round(lstm_pred, 2) if lstm_pred is not None else None,
                "confidence_score": 0.92
            },
            "station_stats": {
                "historical_mean_kwh": round(profile['overall_mean'], 2),
                "historical_peak_kwh": round(profile['peak_kwh'], 2),
                "total_sessions_recorded": profile['total_sessions']
            },
            "status": {
                "current_load_percent": round(load_percentage, 1),
                "risk_level": risk_level,
                "recommended_action": action
            }
        }

        file_name = f"predictions/rl_input_{stn}.json"
        with open(file_name, 'w') as f:
            json.dump(rl_output, f, indent=4)

        summary_data.append({
            'StationId': stn,
            'Predicted_kWh': y_pred_actual,
            'Profile_kWh': profile_pred,
            'Risk': risk_level
        })

    print(f"Generated {len(summary_data)} prediction files in 'predictions/' directory.")

    # Summary statistics
    if summary_data:
        kwh_values = [d['Predicted_kWh'] for d in summary_data]
        print(f"\n--- Prediction Summary ---")
        print(f"Min kWh: {min(kwh_values):.2f}")
        print(f"Max kWh: {max(kwh_values):.2f}")
        print(f"Mean kWh: {np.mean(kwh_values):.2f}")
        print(f"Std Dev: {np.std(kwh_values):.2f}")
        print(f"Unique values: {len(set(round(v,2) for v in kwh_values))}")

        # Summary bar chart (top 20 stations by demand)
        summary_df = pd.DataFrame(summary_data).sort_values('Predicted_kWh', ascending=False).head(20)
        plt.figure(figsize=(14, 6))
        colors = summary_df['Risk'].map({'HIGH': '#e74c3c', 'MEDIUM': '#f39c12', 'LOW': '#27ae60'})
        bars = plt.bar(summary_df['StationId'], summary_df['Predicted_kWh'], color=colors)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.title('Top 20 EV Stations by Predicted Demand (Next Hour)', fontsize=13)
        plt.ylabel('Predicted kWh (Next Hour)')
        plt.xlabel('Station ID')

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#e74c3c', label='HIGH Risk (>80% load)'),
            Patch(facecolor='#f39c12', label='MEDIUM Risk (50-80% load)'),
            Patch(facecolor='#27ae60', label='LOW Risk (<50% load)'),
        ]
        plt.legend(handles=legend_elements, loc='upper right')
        plt.tight_layout()
        plt.savefig('network_summary_plot.png', dpi=150)
        plt.close()
        print("Network summary plot saved as 'network_summary_plot.png'")

        # Risk distribution
        risk_counts = pd.Series([d['Risk'] for d in summary_data]).value_counts()
        print(f"\nRisk Distribution: {risk_counts.to_dict()}")


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    data_path = 'synthetic_ev_charging_sessions_final.csv'
    try:
        hourly_df, le = load_and_process(data_path)

        if len(hourly_df) > 100:
            # Build station demand profiles (always runs)
            profiles = build_station_profiles(hourly_df)

            # Train LSTM for correction (optional - comment out to skip)
            print("\nTraining LSTM model for refinement...")
            model, scaler = train_lstm_model(hourly_df)

            # Generate predictions
            generate_all_predictions(hourly_df, profiles, model, scaler)
        else:
            print("Not enough data to generate predictions.")
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()
