import pandas as pd
import librosa
import os
from pathlib import Path
import wave
import soundfile as sf
import numpy as np

def get_audio_duration(file_path):
    """Get the duration of an audio file in seconds"""
    try:
        if os.path.exists(file_path):
            duration = librosa.get_duration(path=file_path)
            return duration
        else:
            return None
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def check_csv_durations(csv_path):
    """Check if the durations in CSV match actual audio file durations"""
    df = pd.read_csv(csv_path)
    
    print(f"Checking {len(df)} entries in {csv_path}")
    print("=" * 80)
    
    mismatched_files = []
    
    for idx, row in df.iterrows():
        mixture_path = row['mixture_path']
        csv_duration = row['duration']
        
        # Get actual duration
        actual_duration = get_audio_duration(mixture_path)
        
        if actual_duration is not None:
            # Check if duration matches (allow small tolerance)
            if abs(actual_duration - csv_duration) > 1.0:  # More than 1 second difference
                mismatched_files.append({
                    'index': idx,
                    'file': mixture_path,
                    'csv_duration': csv_duration,
                    'actual_duration': actual_duration,
                    'difference': actual_duration - csv_duration
                })
                print(f"❌ Mismatch at row {idx}:")
                print(f"   File: {os.path.basename(str(mixture_path))}")
                print(f"   CSV duration: {csv_duration}s")
                print(f"   Actual duration: {actual_duration:.2f}s")
                print(f"   Difference: {actual_duration - csv_duration:.2f}s")
                print()
        else:
            print(f"⚠️  Could not read file: {mixture_path}")
            print()
    
    print("=" * 80)
    print(f"Found {len(mismatched_files)} files with duration mismatches")
    
    if mismatched_files:
        print("\nSummary of mismatched files:")
        for item in mismatched_files:
            print(f"Row {item['index']}: {os.path.basename(item['file'])} - "
                  f"CSV: {item['csv_duration']}s, Actual: {item['actual_duration']:.2f}s")
    
    return mismatched_files

if __name__ == "__main__":
    # Check both train and validation CSV files
    csv_files = [
        "spleeter/data/train.csv",
        "spleeter/data/valid.csv"
    ]
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            print(f"\nChecking {csv_file}...")
            mismatched = check_csv_durations(csv_file)
        else:
            print(f"CSV file not found: {csv_file}")

root = "combined_dataset"
for folder in os.listdir(root):
    folder_path = os.path.join(root, folder)
    if os.path.isdir(folder_path):
        for stem in ["mixture.wav", "vocals.wav", "drums.wav", "bass.wav", "other.wav"]:
            file_path = os.path.join(folder_path, stem)
            if os.path.exists(file_path):
                try:
                    with wave.open(file_path, 'rb') as w:
                        channels = w.getnchannels()
                        if channels != 2:
                            print(f"{file_path} has {channels} channel(s)")
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

root = "combined_dataset"
for folder in os.listdir(root):
    folder_path = os.path.join(root, folder)
    if os.path.isdir(folder_path):
        for stem in ["mixture.wav", "vocals.wav", "drums.wav", "bass.wav", "other.wav"]:
            file_path = os.path.join(folder_path, stem)
            if os.path.exists(file_path):
                data, sr = sf.read(file_path)
                if len(data.shape) == 1:  # mono
                    print(f"Converting {file_path} to stereo")
                    data_stereo = np.stack([data, data], axis=-1)
                    sf.write(file_path, data_stereo, sr) 