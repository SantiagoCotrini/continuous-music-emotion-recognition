import os
import pandas as pd
import numpy as np
import librosa
from tqdm import tqdm

def extract_and_save_spectrograms(csv_path, audio_dir, output_dir):
    print("Starting Mel Spectrogram extraction (2D Matrices)...")
    
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    
    processed = 0
    errors = 0
    
    # 22050 Hz * 30 seconds = 661500 exact audio samples
    TARGET_LENGTH = 661500 
    
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Generating tensors"):
        song_id = int(row['song_id'])
        audio_path = os.path.join(audio_dir, f"{song_id}.mp3")
        out_path = os.path.join(output_dir, f"{song_id}.npy")
        
        # Skip if the .npy file already exists (useful if PC shuts down mid-process)
        if os.path.exists(out_path):
            processed += 1
            continue
            
        if not os.path.exists(audio_path):
            errors += 1
            continue
            
        try:
            # 1. Load audio
            y, sr = librosa.load(audio_path, sr=22050)
            
            # 2. Standardize exact length (Padding / Truncating)
            if len(y) > TARGET_LENGTH:
                y = y[:TARGET_LENGTH] # Trim if too long
            else:
                y = np.pad(y, (0, TARGET_LENGTH - len(y))) # Pad with zeros (silence) if too short
                
            # 3. Generate Mel Spectrogram
            # n_mels=128 is the image height
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            S_dB = librosa.power_to_db(S, ref=np.max)
            
            # 4. Min-Max Normalization [0, 1]
            # Neural Networks learn much faster if values range from 0 to 1
            S_dB_norm = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min() + 1e-8)
            
            # 5. Save tensor to disk
            np.save(out_path, S_dB_norm)
            processed += 1
            
        except Exception as e:
            errors += 1
            
    print(f"\nExtraction finished! Matrices saved to: {output_dir}")
    print(f"Successes: {processed} | Errors: {errors}")

if __name__ == "__main__":
    CSV_IN = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    AUDIO_DIR = 'data/raw/DEAM_audio/MEMD_audio/'
    OUT_DIR = 'data/processed/spectrograms/'
    
    extract_and_save_spectrograms(CSV_IN, AUDIO_DIR, OUT_DIR)