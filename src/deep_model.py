import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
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
# 2. CRNN Architecture (CNN + BiLSTM)
# ==========================================
class EmotionCRNN(nn.Module):
    def __init__(self):
        super(EmotionCRNN, self).__init__()
        
        # Convolutional Encoder with BatchNorm
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 4), stride=(2, 4)) # Reduce time dimension further
        )
        
        # BiLSTM for sequential temporal analysis
        # After convs, the matrix shape is [Batch, 128 (channels), Freq, Time]
        # Pooling to collapse the frequency dimension (Partial Global Average Pooling)
        self.pool_freq = nn.AdaptiveAvgPool2d((1, None)) 
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(input_size=128, hidden_size=64, num_layers=2, 
                            batch_first=True, bidirectional=True, dropout=0.3)
        
        # Regression Head
        self.fc1 = nn.Linear(64 * 2, 64) # * 2 due to bidirectional
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, 2) # Valence and Arousal

    def forward(self, x):
        # Pass through CNN
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        
        # Global Average Pooling over the frequency axis
        x = self.pool_freq(x)  # Shape becomes: [Batch, 128, 1, Time]
        x = x.squeeze(2)       # Shape becomes: [Batch, 128, Time]
        
        # Prepare for LSTM: PyTorch expects [Batch, Time, Features]
        x = x.permute(0, 2, 1) 
        
        # Pass through BiLSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take the last hidden state from both directions
        x = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        
        # Regression Head
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ==========================================
# 3. Training with Augmentation
# ==========================================
def train_model():
    print("Initiating CRNN Training Environment...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Detected hardware: {device}")
    
    csv_path = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    img_dir = 'data/processed/spectrograms/'
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['exists'] = df['song_id'].apply(lambda x: os.path.exists(os.path.join(img_dir, f"{int(x)}.npy")))
    df = df[df['exists'] == True]
    
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Activate Data Augmentation only for the Training set
    train_dataset = DEAMDataset(train_df, img_dir, augment=True) 
    val_dataset = DEAMDataset(val_df, img_dir, augment=False)
    
    # Batch size 32 to utilize RTX GPU memory efficiently
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    model = EmotionCRNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    epochs = 50 
    best_val_loss = float('inf')
    
    os.makedirs('models', exist_ok=True)
    model_save_path = 'models/crnn_emotion_model_best.pth' 
    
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
        print(f"-> Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"   [!] CRNN Checkpoint Saved (Val: {best_val_loss:.4f})")
            
    print("\nTraining Completed!")

if __name__ == "__main__":
    train_model()