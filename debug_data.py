import pandas as pd
import numpy as np
import os

def check_data():
    file_path = 'synthetic_ev_charging_sessions_final.csv'
    df = pd.read_csv(file_path)
    df['created'] = pd.to_datetime(df['created'])
    df_indexed = df.set_index('created')
    
    hourly_df = df_indexed.groupby('StationId').resample('H').agg({
        'kWhTotal': 'sum',
        'SessionId': 'count'
    }).rename(columns={'SessionId': 'arrival_count'}).fillna(0).reset_index()
    
    hourly_df.sort_values(['StationId', 'created'], inplace=True)
    hourly_df['lag_1h'] = hourly_df.groupby('StationId')['kWhTotal'].shift(1)
    hourly_df['lag_24h'] = hourly_df.groupby('StationId')['kWhTotal'].shift(24)
    hourly_df.dropna(inplace=True)
    
    stations = hourly_df['StationId'].unique()
    print(f"Total stations found: {len(stations)}")
    
    for stn in stations[:3]:
        stn_data = hourly_df[hourly_df['StationId'] == stn].tail(5)
        print(f"\n--- Station: {stn} ---")
        print(stn_data[['created', 'kWhTotal', 'arrival_count', 'lag_1h', 'lag_24h']])

if __name__ == "__main__":
    check_data()
