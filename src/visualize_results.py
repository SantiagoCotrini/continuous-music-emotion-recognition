import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Academic style configuration for plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

def generate_plots():
    print("Loading data and models...")
    df = pd.read_csv('data/processed/baseline_features.csv')
    
    feature_cols = [col for col in df.columns if 'mfcc' in col]
    X = df[feature_cols]
    y_valence = df['valence_mean']
    y_arousal = df['arousal_mean']
    
    # Recreate the exact partition used during training
    X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(X, y_valence, test_size=0.2, random_state=42)
    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(X, y_arousal, test_size=0.2, random_state=42)
    
    scaler_v, scaler_a = StandardScaler(), StandardScaler()
    X_test_v_scaled = scaler_v.fit(X_train_v).transform(X_test_v)
    X_test_a_scaled = scaler_a.fit(X_train_a).transform(X_test_a)
    
    # Load previously trained models
    model_valence = joblib.load('models/baseline_valence.pkl')
    model_arousal = joblib.load('models/baseline_arousal.pkl')
    
    # Generate predictions
    pred_v = model_valence.predict(X_test_v_scaled)
    pred_a = model_arousal.predict(X_test_a_scaled)
    
    # Create directory to save paper figures
    os.makedirs('results/figures', exist_ok=True)
    
    # ==========================================
    # FIGURE 1: True vs Predicted Values
    # ==========================================
    print("Generating Figure 1: True vs Predicted Values...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Valence Plot
    axes[0].scatter(y_test_v, pred_v, alpha=0.5, color='#1f77b4', edgecolor='k')
    axes[0].plot([1, 9], [1, 9], 'r--', lw=2) # Perfect ideal line
    axes[0].set_title('Valence Prediction', fontweight='bold')
    axes[0].set_xlabel('Ground Truth')
    axes[0].set_ylabel('Predicted Value')
    axes[0].set_xlim(1, 9); axes[0].set_ylim(1, 9)
    
    # Arousal Plot
    axes[1].scatter(y_test_a, pred_a, alpha=0.5, color='#ff7f0e', edgecolor='k')
    axes[1].plot([1, 9], [1, 9], 'r--', lw=2)
    axes[1].set_title('Arousal Prediction', fontweight='bold')
    axes[1].set_xlabel('Ground Truth')
    # Omit ylabel in the second plot to avoid redundancy
    axes[1].set_xlim(1, 9); axes[1].set_ylim(1, 9)
    
    plt.tight_layout()
    # Save in PDF format for high quality in papers
    plt.savefig('results/figures/real_vs_pred.pdf', bbox_inches='tight')
    plt.savefig('results/figures/real_vs_pred.png', bbox_inches='tight') 
    plt.close()
    
    # ==========================================
    # FIGURE 2: Feature Importance
    # ==========================================
    print("Generating Figure 2: Feature Importance...")
    importances_v = model_valence.feature_importances_
    
    # Create a DataFrame for easier sorting
    feat_imp_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importances_v
    }).sort_values(by='Importance', ascending=False).head(10) # Top 10 only
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_imp_df, x='Importance', y='Feature', palette='viridis')
    plt.title('Top 10 Most Important Acoustic Features (Valence Model)', fontweight='bold')
    plt.xlabel('Relative Importance (Random Forest)')
    plt.ylabel('MFCC Coefficient')
    
    plt.tight_layout()
    plt.savefig('results/figures/feature_importance.pdf', bbox_inches='tight')
    plt.savefig('results/figures/feature_importance.png', bbox_inches='tight')
    plt.close()
    
    print("\nPlots successfully generated in the 'results/figures/' directory!")

if __name__ == "__main__":
    generate_plots()