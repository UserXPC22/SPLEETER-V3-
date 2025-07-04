import pandas as pd
import librosa
import os
import random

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

def verify_csv_durations(csv_path, sample_size=20):
    """Verify durations in CSV by checking actual audio files"""
    df = pd.read_csv(csv_path)
    
    print(f"Verifying {csv_path}")
    print(f"Total entries: {len(df)}")
    print(f"Checking {sample_size} random samples...")
    print("=" * 80)
    
    # Take random samples
    sample_indices = random.sample(range(len(df)), min(sample_size, len(df)))
    
    mismatched_files = []
    accurate_files = 0
    
    for idx in sample_indices:
        row = df.iloc[idx]
        mixture_path = row['mixture_path']
        csv_duration = row['duration']
        
        # Construct full path
        full_path = os.path.join("combined_dataset", mixture_path)
        
        # Get actual duration
        actual_duration = get_audio_duration(full_path)
        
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
                accurate_files += 1
                print(f"✅ Accurate: {os.path.basename(str(mixture_path))} - {csv_duration}s")
        else:
            print(f"⚠️  Could not read file: {mixture_path}")
            print()
    
    print("=" * 80)
    print(f"Results:")
    print(f"✅ Accurate files: {accurate_files}")
    print(f"❌ Mismatched files: {len(mismatched_files)}")
    print(f"⚠️  Unreadable files: {sample_size - accurate_files - len(mismatched_files)}")
    
    if mismatched_files:
        print(f"\nMismatched files summary:")
        for item in mismatched_files:
            print(f"Row {item['index']}: {os.path.basename(item['file'])} - "
                  f"CSV: {item['csv_duration']}s, Actual: {item['actual_duration']:.2f}s")
    
    return len(mismatched_files) == 0

if __name__ == "__main__":
    # Check both train and validation CSV files
    csv_files = [
        "spleeter/data/train_complete.csv",
        "spleeter/data/valid_complete.csv"
    ]
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            print(f"\n{'='*80}")
            is_accurate = verify_csv_durations(csv_file, sample_size=30)
            if is_accurate:
                print(f"✅ {csv_file} appears to have accurate durations!")
            else:
                print(f"❌ {csv_file} has some duration mismatches!")
        else:
            print(f"CSV file not found: {csv_file}") 