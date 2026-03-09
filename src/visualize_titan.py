import os
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from deep_model_titan import TitanCRNN, DEAMDataset

# Configuración estricta para papers IEEE
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12, 
    'font.family': 'serif', 
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 12
})

def generate_titan_plots():
    print("Cargando el TITAN CRNN para generar gráficas de nivel publicación...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    csv_path = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    img_dir = 'data/processed/spectrograms/'
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['exists'] = df['song_id'].apply(lambda x: os.path.exists(os.path.join(img_dir, f"{int(x)}.npy")))
    df = df[df['exists'] == True]
    
    # Usamos la misma partición original
    _, test_df = train_test_split(df, test_size=0.2, random_state=42)
    test_dataset = DEAMDataset(test_df, img_dir, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    model = TitanCRNN().to(device)
    
    # Cargamos el mejor modelo estático que obtuvimos antes del CV (el del récord 0.55 R2)
    # Si por alguna razón lo borraste, puedes cambiar la ruta a 'models/cv_weights/titan_fold_1.pth'
    model_path = 'models/titan_crnn_best.pth'
    if not os.path.exists(model_path):
        model_path = 'models/cv_weights/titan_fold_1.pth'
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    y_true_v, y_true_a = [], []
    y_pred_v, y_pred_a = [], []
    
    print("Extrayendo predicciones del Test Set...")
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs).cpu().numpy()
            targets = targets.numpy()
            
            y_pred_v.extend(outputs[:, 0])
            y_pred_a.extend(outputs[:, 1])
            y_true_v.extend(targets[:, 0])
            y_true_a.extend(targets[:, 1])
            
    y_true_v, y_pred_v = np.array(y_true_v), np.array(y_pred_v)
    y_true_a, y_pred_a = np.array(y_true_a), np.array(y_pred_a)
    
    os.makedirs('results/figures', exist_ok=True)
    
    # ==========================================
    # FIGURA 1: Scatter Plot (Real vs Predicted)
    # ==========================================
    print("Generando Figura 1: Scatter Plot...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot Valencia
    axes[0].scatter(y_true_v, y_pred_v, alpha=0.6, color='#2ca02c', edgecolor='k', s=40)
    axes[0].plot([1, 9], [1, 9], 'r--', lw=2, label='Ideal Prediction') 
    axes[0].set_title('ResNet34-BiLSTM: Valence Prediction', fontweight='bold')
    axes[0].set_xlabel('Ground Truth')
    axes[0].set_ylabel('Predicted Value')
    axes[0].set_xlim(1, 9); axes[0].set_ylim(1, 9)
    axes[0].legend()
    
    # Plot Activación (Arousal)
    axes[1].scatter(y_true_a, y_pred_a, alpha=0.6, color='#9467bd', edgecolor='k', s=40)
    axes[1].plot([1, 9], [1, 9], 'r--', lw=2, label='Ideal Prediction')
    axes[1].set_title('ResNet34-BiLSTM: Arousal Prediction', fontweight='bold')
    axes[1].set_xlabel('Ground Truth')
    axes[1].set_xlim(1, 9); axes[1].set_ylim(1, 9)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('results/figures/titan_real_vs_pred.pdf', bbox_inches='tight')
    plt.savefig('results/figures/titan_real_vs_pred.png', bbox_inches='tight', dpi=300)
    plt.close()
    
    # ==========================================
    # FIGURA 2: Distribución de Residuos (Errores)
    # ==========================================
    print("Generando Figura 2: Residuals Distribution...")
    residuals_v = y_true_v - y_pred_v
    residuals_a = y_true_a - y_pred_a
    
    plt.figure(figsize=(10, 6))
    sns.kdeplot(residuals_v, fill=True, color='#2ca02c', label='Valence Error', alpha=0.5, linewidth=2)
    sns.kdeplot(residuals_a, fill=True, color='#9467bd', label='Arousal Error', alpha=0.5, linewidth=2)
    
    # Línea ideal de cero error
    plt.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    
    plt.title('Prediction Error Distribution (Residuals)', fontweight='bold')
    plt.xlabel('Error (Ground Truth - Predicted)')
    plt.ylabel('Density')
    plt.xlim(-4, 4)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('results/figures/titan_residuals.pdf', bbox_inches='tight')
    plt.savefig('results/figures/titan_residuals.png', bbox_inches='tight', dpi=300)
    plt.close()
    
    print("\n¡Gráficas TITAN generadas en 'results/figures/' con calidad de revista científica!")

if __name__ == "__main__":
    generate_titan_plots()