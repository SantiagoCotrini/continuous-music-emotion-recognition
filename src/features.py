import os
import pandas as pd
import numpy as np
import librosa
from tqdm import tqdm # For progress bar

def extract_baseline_features(csv_path, audio_dir, output_path):
    """
    Extracts baseline acoustic features for all songs in the dataset.
    """
    print("Starting feature extraction...")
    
    # 1. Load and clean the original CSV
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    
    features_list = []
    
    # 2. Iterate with a visual progress bar
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Processing audio files"):
        song_id = int(row['song_id'])
        audio_path = os.path.join(audio_dir, f"{song_id}.mp3")
        
        # Validate that the audio exists
        if not os.path.exists(audio_path):
            continue
            
        try:
            # Load audio (limited to 30s to standardize)
            y, sr = librosa.load(audio_path, sr=22050, duration=30)
            
            # Extract MFCCs (20 coefficients is standard)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            
            # Calculate the mean and standard deviation of each coefficient over time
            mfccs_mean = np.mean(mfccs, axis=1)
            mfccs_std = np.std(mfccs, axis=1)
            
            # Build a dictionary with the data
            feature_dict = {
                'song_id': song_id,
                'valence_mean': row['valence_mean'],
                'arousal_mean': row['arousal_mean']
            }
            
            # Add the 20 means and 20 standard deviations to the dictionary
            for i in range(20):
                feature_dict[f'mfcc_{i+1}_mean'] = mfccs_mean[i]
                feature_dict[f'mfcc_{i+1}_std'] = mfccs_std[i]
                
            features_list.append(feature_dict)
            
        except Exception as e:
            print(f"Error processing song {song_id}: {e}")
            
    # 3. Convert to DataFrame and save the processed dataset
    features_df = pd.DataFrame(features_list)
    features_df.to_csv(output_path, index=False)
    print(f"\nExtraction completed! Dataset saved to: {output_path}")
    print(f"Total audio files successfully processed: {len(features_df)}")

# Main execution block
if __name__ == "__main__":
    CSV_IN = 'data/raw/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv'
    AUDIO_DIR = 'data/raw/DEAM_audio/MEMD_audio/'
    CSV_OUT = 'data/processed/baseline_features.csv'
    
    extract_baseline_features(CSV_IN, AUDIO_DIR, CSV_OUT)