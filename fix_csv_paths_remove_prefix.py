import pandas as pd
import os

def fix_csv_paths_remove_prefix(csv_file_path):
    """Remove combined_dataset prefix from CSV paths to prevent duplication"""
    
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Columns that contain file paths
    path_columns = ['mixture_path', 'vocals_path', 'drums_path', 'bass_path', 'other_path']
    
    # Remove combined_dataset prefix from paths
    for col in path_columns:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: x.replace('combined_dataset\\', '') if pd.notna(x) and x.startswith('combined_dataset\\') else x)
    
    # Save the fixed CSV file
    df.to_csv(csv_file_path, index=False)
    print(f"Removed combined_dataset prefix from {csv_file_path}")

if __name__ == "__main__":
    # Fix both train and validation CSV files
    fix_csv_paths_remove_prefix("spleeter/data/train.csv")
    fix_csv_paths_remove_prefix("spleeter/data/valid.csv")
    print("Done! CSV files have been updated.") 