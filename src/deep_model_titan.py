import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ==========================================
# 1. Custom Dataset with SpecAugment
# ==========================================
class DEAMDataset(Dataset):
    def __init__(self, dataframe, img_dir, augment=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.augment = augment
        
        # SpecAugment: Frequency and Time Masking
        self.freq_masking = T.FrequencyMasking(freq_mask_param=15)
        self.time_masking = T.TimeMasking(time_mask_param=35)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        song_id = int(self.dataframe.loc[idx, 'song_id'])
        valence = self.dataframe.loc[idx, 'valence_mean']
        arousal = self.dataframe.loc[idx, 'arousal_mean']
        
        img_path = os.path.join(self.img_dir, f"{song_id}.npy")
        spectrogram = np.load(img_path)
        spectrogram = np.expand_dims(spectrogram, axis=0) 
        
        x_tensor = torch.tensor(spectrogram, dtype=torch.float32)
        
        # Apply Data Augmentation only during training
        if self.augment:
            x_tensor = self.freq_masking(x_tensor)
            x_tensor = self.time_masking(x_tensor)
            
        y_tensor = torch.tensor([valence, arousal], dtype=torch.float32)
        return x_tensor, y_tensor

# ==========================================
# 2. TITAN CRNN Architecture (ResNet34 + BiLSTM)
# ==========================================
class TitanCRNN(nn.Module):
    def __init__(self):
        super(TitanCRNN, self).__init__()
        
        # 1. Load the ResNet34 engine
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        
        # Modify the first layer to accept 1 channel (grayscale) instead of 3 (RGB)
        self.resnet_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Extract the ResNet "core" (remove final classifier as we will use BiLSTM)
        self.resnet_core = nn.Sequential(
            resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )
        
        # Global Average Pooling to collapse frequencies
        self.pool_freq = nn.AdaptiveAvgPool2d((1, None)) 
        
        # 2. Robust BiLSTM (128 units)
        # ResNet34 outputs 512-channel tensors
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=2, 
                            batch_first=True, bidirectional=True, dropout=0.3)
        
        # 3. Regression Head
        self.fc1 = nn.Linear(128 * 2, 64) 
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, 2) 

    def forward(self, x):
        # Spatial Phase (ResNet)
        x = self.resnet_conv1(x)
        x = self.resnet_core(x)
        
        # Time Preparation
        x = self.pool_freq(x)             # [Batch, 512, 1, Time]
        x = x.squeeze(2).permute(0, 2, 1) # [Batch, Time, 512]
        
        # Temporal Phase (BiLSTM)
        lstm_out, (h_n, c_n) = self.lstm(x)
        x = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        
        # Predictive Phase
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ==========================================
# 3. Long-Term Training with Scheduler
# ==========================================
def train_model():
    print("Initiating TITAN CRNN Training (ResNet34 + BiLSTM)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware acceleration active: {device}")
    
    csv_path = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    img_dir = 'data/processed/spectrograms/'
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['exists'] = df['song_id'].apply(lambda x: os.path.exists(os.path.join(img_dir, f"{int(x)}.npy")))
    df = df[df['exists'] == True]
    
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    train_dataset = DEAMDataset(train_df, img_dir, augment=True) 
    val_dataset = DEAMDataset(val_df, img_dir, augment=False)
    
    # Maintaining Batch Size of 32 to saturate the RTX 4060
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    model = TitanCRNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    # MAGIC 2: The Scheduler. 
    # If Val Loss doesn't decrease for 5 epochs (patience=5), halve the learning rate (factor=0.5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    epochs = 100 
    best_val_loss = float('inf')
    
    os.makedirs('models', exist_ok=True)
    model_save_path = 'models/titan_crnn_best.pth'
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        train_loss = running_loss / len(train_loader)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
        val_loss = val_loss / len(val_loader)
        
        # Pass the Val Loss to the Scheduler so it can decide whether to brake
        scheduler.step(val_loss)
        
        print(f"-> Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"   [!] TITAN Checkpoint Saved (Val: {best_val_loss:.4f})")
            
    print("\nMassive Training Completed!")

if __name__ == "__main__":
    train_model()