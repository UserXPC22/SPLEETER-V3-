import os
import shutil
import librosa
import soundfile as sf
from pathlib import Path

def setup_dataset():
    """Set up the dataset structure for Spleeter training"""
    
    # Source and destination paths
    musdb_hq_path = r"C:\Users\tuf\Documents\Coding\MUSDB18 - HQ"
    combined_dataset_path = r"C:\Users\tuf\Documents\Coding\combined_dataset"
    
    # Create combined_dataset directory if it doesn't exist
    os.makedirs(combined_dataset_path, exist_ok=True)
    
    # Process train and test sets
    for subset in ['train', 'test']:
        subset_path = os.path.join(musdb_hq_path, subset)
        output_subset_path = os.path.join(combined_dataset_path, subset)
        
        if not os.path.exists(subset_path):
            print(f"Warning: {subset_path} does not exist, skipping...")
            continue
            
        print(f"Processing {subset} set...")
        
        # Get all track directories
        track_dirs = [d for d in os.listdir(subset_path) if os.path.isdir(os.path.join(subset_path, d))]
        
        for track_dir in track_dirs:
            track_path = os.path.join(subset_path, track_dir)
            output_track_path = os.path.join(output_subset_path, track_dir)
            
            # Create output directory
            os.makedirs(output_track_path, exist_ok=True)
            
            # Load and save individual stems
            stems = ['vocals', 'drums', 'bass', 'other']
            
            # Load mixture (sum of all stems)
            mixture_audio = None
            for stem in stems:
                stem_file = os.path.join(track_path, f"{stem}.wav")
                if os.path.exists(stem_file):
                    audio, sr = librosa.load(stem_file, sr=44100, mono=False)
                    
                    # Save individual stem
                    stem_output_path = os.path.join(output_track_path, f"{stem}.wav")
                    sf.write(stem_output_path, audio.T, sr)
                    
                    # Add to mixture
                    if mixture_audio is None:
                        mixture_audio = audio
                    else:
                        mixture_audio += audio
            
            # Save mixture
            if mixture_audio is not None:
                mixture_output_path = os.path.join(output_track_path, "mixture.wav")
                sf.write(mixture_output_path, mixture_audio.T, sr)
                print(f"  Processed: {track_dir}")
    
    print("Dataset setup complete!")

if __name__ == "__main__":
    setup_dataset() 