import os
import pandas as pd
import librosa
from pathlib import Path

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

def generate_complete_csv():
    """Generate a complete CSV with all files in combined_dataset"""
    dataset_dir = "combined_dataset"
    csv_data = []
    
    print("Scanning combined_dataset directory...")
    
    # Get all subdirectories
    subdirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    print(f"Found {len(subdirs)} subdirectories")
    
    for subdir in subdirs:
        subdir_path = os.path.join(dataset_dir, subdir)
        
        # Check if all required stems exist
        required_stems = ["mixture.wav", "vocals.wav", "drums.wav", "bass.wav", "other.wav"]
        stem_paths = {}
        
        all_stems_exist = True
        for stem in required_stems:
            stem_path = os.path.join(subdir_path, stem)
            if os.path.exists(stem_path):
                stem_paths[stem] = f"{subdir}\\{stem}"
            else:
                all_stems_exist = False
                print(f"Missing {stem} in {subdir}")
                break
        
        if all_stems_exist:
            # Get duration from mixture file
            mixture_path = os.path.join(subdir_path, "mixture.wav")
            duration = get_audio_duration(mixture_path)
            
            if duration is not None:
                csv_data.append({
                    'mixture_path': stem_paths['mixture'],
                    'vocals_path': stem_paths['vocals'],
                    'drums_path': stem_paths['drums'],
                    'bass_path': stem_paths['bass'],
                    'other_path': stem_paths['other'],
                    'duration': int(duration)
                })
            else:
                print(f"Could not get duration for {subdir}")
    
    print(f"Generated {len(csv_data)} valid entries")
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(csv_data)
    
    # Split into train and validation (80/20 split)
    total_files = len(df)
    train_size = int(total_files * 0.8)
    
    train_df = df.iloc[:train_size]
    valid_df = df.iloc[train_size:]
    
    print(f"Train set: {len(train_df)} files")
    print(f"Validation set: {len(valid_df)} files")
    
    # Save to CSV files
    train_df.to_csv("spleeter/data/train_complete.csv", index=False)
    valid_df.to_csv("spleeter/data/valid_complete.csv", index=False)
    
    print("Saved complete CSV files:")
    print("- spleeter/data/train_complete.csv")
    print("- spleeter/data/valid_complete.csv")
    
    return len(csv_data)

if __name__ == "__main__":
    total_files = generate_complete_csv()
    print(f"\nTotal files processed: {total_files}") 