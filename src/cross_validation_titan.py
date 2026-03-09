import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm # Import progress bar
from deep_model_titan import TitanCRNN, DEAMDataset

def run_cross_validation():
    print("Starting Rigorous 5-Fold Cross Validation for TITAN CRNN...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Detected hardware: {device}")
    
    csv_path = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    img_dir = 'data/processed/spectrograms/'
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['exists'] = df['song_id'].apply(lambda x: os.path.exists(os.path.join(img_dir, f"{int(x)}.npy")))
    df = df[df['exists'] == True]
    
    # Configure 5-Fold Cross Validation
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    metrics = {
        'val_r2': [], 'val_pearson': [], 'val_spearman': [],
        'aro_r2': [], 'aro_pearson': [], 'aro_spearman': []
    }
    
    os.makedirs('models/cv_weights', exist_ok=True)
    
    for fold, (train_val_idx, test_idx) in enumerate(kf.split(df)):
        print("\n" + "="*60)
        print(f"🚀 STARTING FOLD {fold + 1}/{k_folds}")
        print("="*60)
        
        train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        
        train_df, val_df = train_test_split(train_val_df, test_size=0.15, random_state=42)
        
        train_dataset = DEAMDataset(train_df, img_dir, augment=True)
        val_dataset = DEAMDataset(val_df, img_dir, augment=False)
        test_dataset = DEAMDataset(test_df, img_dir, augment=False)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        model = TitanCRNN().to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        epochs = 60 # 60 epochs per Fold
        best_val_loss = float('inf')
        fold_model_path = f'models/cv_weights/titan_fold_{fold+1}.pth'
        
        # --- TRAINING LOOP ---
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            
            # Progress bar for this epoch's training
            # leave=False hides the bar after the epoch finishes to keep the console clean
            for inputs, targets in tqdm(train_loader, desc=f"Fold {fold+1} | Epoch {epoch+1}/{epochs}", leave=False):
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                
            train_loss = running_loss / len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
                    
            val_loss /= len(val_loader)
            scheduler.step(val_loss)
            
            # Print clean summary to console
            print(f"Fold {fold+1} - Epoch {epoch+1:02d}/{epochs} -> Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']}")
            
            # Checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), fold_model_path)
                print(f"   [!] New best model saved for Fold {fold+1}")
                
        print(f"\n✅ Fold {fold+1} training completed. Best historic Val Loss: {best_val_loss:.4f}")
        
        # --- EVALUATION LOOP (UNSEEN TEST SET) ---
        print(f"Generating predictions on Fold {fold+1} Test Set...")
        model.load_state_dict(torch.load(fold_model_path, map_location=device))
        model.eval()
        
        y_true_v, y_true_a, y_pred_v, y_pred_a = [], [], [], []
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(device) 
                outputs = model(inputs).cpu().numpy()
                targets = targets.numpy()
                
                y_pred_v.extend(outputs[:, 0]); y_pred_a.extend(outputs[:, 1])
                y_true_v.extend(targets[:, 0]); y_true_a.extend(targets[:, 1])
                
        # Save Fold metrics
        metrics['val_r2'].append(r2_score(y_true_v, y_pred_v))
        metrics['val_pearson'].append(pearsonr(y_true_v, y_pred_v)[0])
        metrics['val_spearman'].append(spearmanr(y_true_v, y_pred_v)[0])
        metrics['aro_r2'].append(r2_score(y_true_a, y_pred_a))
        metrics['aro_pearson'].append(pearsonr(y_true_a, y_pred_a)[0])
        metrics['aro_spearman'].append(spearmanr(y_true_a, y_pred_a)[0])
        
        print(f"📊 Fold {fold+1} Test Results:")
        print(f"   Valence   -> R2: {metrics['val_r2'][-1]:.4f} | Pearson: {metrics['val_pearson'][-1]:.4f}")
        print(f"   Arousal   -> R2: {metrics['aro_r2'][-1]:.4f} | Pearson: {metrics['aro_pearson'][-1]:.4f}")

    # ==========================================
    # FINAL AVERAGED RESULTS
    # ==========================================
    print("\n" + "★"*60)
    print(" FINAL CROSS-VALIDATION RESULTS (5-FOLDS)")
    print("★"*60)
    print(f"[VALENCE]")
    print(f"R2:       {np.mean(metrics['val_r2']):.4f} ± {np.std(metrics['val_r2']):.4f}")
    print(f"Pearson:  {np.mean(metrics['val_pearson']):.4f} ± {np.std(metrics['val_pearson']):.4f}")
    print(f"Spearman: {np.mean(metrics['val_spearman']):.4f} ± {np.std(metrics['val_spearman']):.4f}")
    print("-" * 60)
    print(f"[AROUSAL]")
    print(f"R2:       {np.mean(metrics['aro_r2']):.4f} ± {np.std(metrics['aro_r2']):.4f}")
    print(f"Pearson:  {np.mean(metrics['aro_pearson']):.4f} ± {np.std(metrics['aro_pearson']):.4f}")
    print(f"Spearman: {np.mean(metrics['aro_spearman']):.4f} ± {np.std(metrics['aro_spearman']):.4f}")
    print("★"*60)

if __name__ == "__main__":
    run_cross_validation()