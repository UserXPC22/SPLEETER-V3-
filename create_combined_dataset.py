import pandas as pd
import os
import shutil
from pathlib import Path

def get_unique_songs_from_csv(csv_path):
    """Extract unique song names from CSV file"""
    df = pd.read_csv(csv_path)
    songs = set()
    
    for _, row in df.iterrows():
        mixture_path = str(row['mixture_path'])
        
        if 'MUSDB18HQ' in mixture_path:
            # Extract song name from MUSDB18HQ path
            # Path format: .../MUSDB18HQ/train/Song Name/mixture.wav
            song_name = os.path.basename(os.path.dirname(mixture_path))
            songs.add(('MUSDB18HQ', song_name))
        elif 'moisesdb23_labelnoise_v1.0' in mixture_path:
            # Extract song ID from moisesdb path
            # Path format: .../moisesdb23_labelnoise_v1.0/song_id/mixture.wav
            song_id = os.path.basename(os.path.dirname(mixture_path))
            songs.add(('moisesdb23_labelnoise_v1.0', song_id))
    
    return songs

def copy_musdb_song(source_dir, song_name, dest_dir):
    """Move a MUSDB18HQ song to destination"""
    source_song_dir = os.path.join(source_dir, song_name)
    dest_song_dir = os.path.join(dest_dir, song_name)
    
    if os.path.exists(source_song_dir):
        try:
            shutil.move(source_song_dir, dest_song_dir)
            print(f"✓ Moved MUSDB18HQ: {song_name}")
            return True
        except Exception as e:
            print(f"✗ Error moving {song_name}: {e}")
            return False
    else:
        print(f"✗ MUSDB18HQ song not found: {song_name}")
        return False

def copy_moises_song(source_dir, song_id, dest_dir):
    """Move a moisesdb song to destination"""
    source_song_dir = os.path.join(source_dir, song_id)
    dest_song_dir = os.path.join(dest_dir, song_id)
    
    if os.path.exists(source_song_dir):
        try:
            shutil.move(source_song_dir, dest_song_dir)
            print(f"✓ Moved Moises: {song_id}")
            return True
        except Exception as e:
            print(f"✗ Error moving {song_id}: {e}")
            return False
    else:
        print(f"✗ Moises song not found: {song_id}")
        return False

def create_combined_dataset():
    """Create combined dataset with only songs from CSV files"""
    
    # Source directories
    musdb_source = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\MUSDB18HQ\train"
    moises_source = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\combined_dataset\moisesdb23_labelnoise_v1.0"
    
    # Destination directory
    dest_dir = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\combined_dataset"
    
    # Create destination directory if it doesn't exist
    os.makedirs(dest_dir, exist_ok=True)
    
    # Get unique songs from both CSV files
    print("Extracting song lists from CSV files...")
    train_songs = get_unique_songs_from_csv("spleeter/data/train.csv")
    valid_songs = get_unique_songs_from_csv("spleeter/data/valid.csv")
    
    # Combine all unique songs
    all_songs = train_songs.union(valid_songs)
    
    print(f"\nFound {len(all_songs)} unique songs to copy:")
    print(f"- MUSDB18HQ songs: {len([s for s in all_songs if s[0] == 'MUSDB18HQ'])}")
    print(f"- Moises songs: {len([s for s in all_songs if s[0] == 'moisesdb23_labelnoise_v1.0'])}")
    
    # Separate songs by dataset
    musdb_songs = [song[1] for song in all_songs if song[0] == 'MUSDB18HQ']
    moises_songs = [song[1] for song in all_songs if song[0] == 'moisesdb23_labelnoise_v1.0']
    
    print(f"\nMoving songs to {dest_dir}...")
    print("=" * 60)
    
    # Copy MUSDB18HQ songs
    print("\nMoving MUSDB18HQ songs:")
    musdb_success = 0
    for song_name in sorted(musdb_songs):
        if copy_musdb_song(musdb_source, song_name, dest_dir):
            musdb_success += 1
    
    # Copy Moises songs
    print("\nMoving Moises songs:")
    moises_success = 0
    for song_id in sorted(moises_songs):
        if copy_moises_song(moises_source, song_id, dest_dir):
            moises_success += 1
    
    print("\n" + "=" * 60)
    print("MOVING SUMMARY:")
    print(f"MUSDB18HQ: {musdb_success}/{len(musdb_songs)} songs moved")
    print(f"Moises: {moises_success}/{len(moises_songs)} songs moved")
    print(f"Total: {musdb_success + moises_success}/{len(all_songs)} songs moved")
    print(f"Combined dataset created at: {dest_dir}")
    
    return musdb_success, moises_success

if __name__ == "__main__":
    create_combined_dataset() 