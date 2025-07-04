import pandas as pd
import os

def fix_csv_paths_final(csv_file_path):
    """Fix CSV paths to match the actual directory structure"""
    
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Columns that contain file paths
    path_columns = ['mixture_path', 'vocals_path', 'drums_path', 'bass_path', 'other_path']
    
    # Fix paths for each column
    for col in path_columns:
        if col in df.columns:
            # For moisesdb23_labelnoise_v1.0 paths, they should already be correct
            # For MUSDB18HQ paths, we need to check if they exist in combined_dataset
            df[col] = df[col].apply(lambda x: fix_path(x) if pd.notna(x) else x)
    
    # Save the fixed CSV file
    df.to_csv(csv_file_path, index=False)
    print(f"Fixed paths in {csv_file_path}")

def fix_path(path):
    """Fix individual path"""
    # If it's a moisesdb23_labelnoise_v1.0 path, it should already be correct
    if 'moisesdb23_labelnoise_v1.0' in path:
        return path
    
    # If it's a MUSDB18HQ path, check if the file exists in combined_dataset
    if 'MUSDB18HQ' in path:
        # Check if the file exists in combined_dataset
        full_path = os.path.join('combined_dataset', path)
        if os.path.exists(full_path):
            return path  # Keep as is if it exists
        else:
            # If not found, we need to check if MUSDB18HQ is in a different location
            # For now, let's remove these entries or mark them as missing
            return None  # This will remove the entry
    
    return path

if __name__ == "__main__":
    # Fix both CSV files
    fix_csv_paths_final("spleeter/data/train.csv")
    fix_csv_paths_final("spleeter/data/valid.csv")
    
    print("CSV files have been updated!")
    print("\nNote: If MUSDB18HQ files are not in combined_dataset, you may need to:")
    print("1. Copy MUSDB18HQ files to combined_dataset, or")
    print("2. Update the paths to point to the correct MUSDB18HQ location") 