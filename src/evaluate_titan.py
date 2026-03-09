import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
from deep_model_titan import TitanCRNN, DEAMDataset

def evaluate_titan():
    print("Awakening the TITAN (ResNet34 + BiLSTM) for final evaluation...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating with hardware acceleration: {device}")
    
    csv_path = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    img_dir = 'data/processed/spectrograms/'
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['exists'] = df['song_id'].apply(lambda x: os.path.exists(os.path.join(img_dir, f"{int(x)}.npy")))
    df = df[df['exists'] == True]
    
    # Same partition to ensure a 100% fair comparison
    _, test_df = train_test_split(df, test_size=0.2, random_state=42)
    test_dataset = DEAMDataset(test_df, img_dir, augment=False) # No augmentation in test set
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Instantiate the Titan model
    model = TitanCRNN().to(device)
    # Load the best historic weights
    model.load_state_dict(torch.load('models/titan_crnn_best.pth', map_location=device))
    model.eval()
    
    y_true_v, y_true_a = [], []
    y_pred_v, y_pred_a = [], []
    
    print("Generating predictions on the Test Set (Unseen Data)...")
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs).cpu().numpy()
            targets = targets.numpy()
            
            y_pred_v.extend(outputs[:, 0])
            y_pred_a.extend(outputs[:, 1])
            y_true_v.extend(targets[:, 0])
            y_true_a.extend(targets[:, 1])
            
    # Calculate Classic Metrics
    mse_v = mean_squared_error(y_true_v, y_pred_v)
    r2_v = r2_score(y_true_v, y_pred_v)
    mse_a = mean_squared_error(y_true_a, y_pred_a)
    r2_a = r2_score(y_true_a, y_pred_a)
    
    # Calculate Correlations
    pearson_v, _ = pearsonr(y_true_v, y_pred_v)
    spearman_v, _ = spearmanr(y_true_v, y_pred_v)
    pearson_a, _ = pearsonr(y_true_a, y_pred_a)
    spearman_a, _ = spearmanr(y_true_a, y_pred_a)
    
    print("\n" + "★"*60)
    print(" FINAL RESULTS: TITAN CRNN (ResNet34 + BiLSTM)")
    print("★"*60)
    print(f"[VALENCE]")
    print(f"MSE: {mse_v:.4f} | R2: {r2_v:.4f} | Pearson: {pearson_v:.4f} | Spearman: {spearman_v:.4f}")
    print("-" * 60)
    print(f"[AROUSAL]")
    print(f"MSE: {mse_a:.4f} | R2: {r2_a:.4f} | Pearson: {pearson_a:.4f} | Spearman: {spearman_a:.4f}")
    print("★"*60)

if __name__ == "__main__":
    evaluate_titan()