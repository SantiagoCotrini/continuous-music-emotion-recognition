import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

def train_baseline():
    print("Loading feature dataset...")
    df = pd.read_csv('data/processed/baseline_features.csv')
    
    # 1. Separate predictors (X) and targets (y)
    # X: The 40 MFCC columns (ignoring song_id, valence, and arousal)
    feature_cols = [col for col in df.columns if 'mfcc' in col]
    X = df[feature_cols]
    
    y_valence = df['valence_mean']
    y_arousal = df['arousal_mean']
    
    # 2. Data partitioning (80% train, 20% test)
    # Using random_state for reproducible results in the paper
    X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(X, y_valence, test_size=0.2, random_state=42)
    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(X, y_arousal, test_size=0.2, random_state=42)
    
    # 3. Data normalization (Crucial for acoustic features)
    scaler_v = StandardScaler()
    X_train_v_scaled = scaler_v.fit_transform(X_train_v)
    X_test_v_scaled = scaler_v.transform(X_test_v)
    
    scaler_a = StandardScaler()
    X_train_a_scaled = scaler_a.fit_transform(X_train_a)
    X_test_a_scaled = scaler_a.transform(X_test_a)
    
    # 4. Define and train the models
    print("Training model for Valence...")
    model_valence = RandomForestRegressor(n_estimators=100, random_state=42)
    model_valence.fit(X_train_v_scaled, y_train_v)
    
    print("Training model for Arousal...")
    model_arousal = RandomForestRegressor(n_estimators=100, random_state=42)
    model_arousal.fit(X_train_a_scaled, y_train_a)
    
    # 5. Evaluate the models
    pred_v = model_valence.predict(X_test_v_scaled)
    pred_a = model_arousal.predict(X_test_a_scaled)
    
    mse_v = mean_squared_error(y_test_v, pred_v)
    r2_v = r2_score(y_test_v, pred_v)
    
    mse_a = mean_squared_error(y_test_a, pred_a)
    r2_a = r2_score(y_test_a, pred_a)
    
    print("\n--- Baseline Results (Random Forest) ---")
    print(f"Valence -> MSE: {mse_v:.4f} | R2 Score: {r2_v:.4f}")
    print(f"Arousal -> MSE: {mse_a:.4f} | R2 Score: {r2_a:.4f}")
    
    # Optional: Save the trained models for future use
    os.makedirs('models', exist_ok=True)
    joblib.dump(model_valence, 'models/baseline_valence.pkl')
    joblib.dump(model_arousal, 'models/baseline_arousal.pkl')
    print("\nModels saved to 'models/' directory")

if __name__ == "__main__":
    train_baseline()